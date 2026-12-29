"""GPU unit tests for the QuadMass pilot and the real Qwen decoder/cache API."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv

from quadmass import biased_mask, merge_visual
from quadmass_qwen import METHODS, QwenPilot, pilot_attention


class QuadMassTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(80)
        self.device = torch.device("cuda")

    def test_zero_error_attention_and_gqa(self):
        q = torch.randn(1, 6, 4, 16, device=self.device)
        k = torch.randn(1, 2, 4, 16, device=self.device)
        v = torch.randn_like(k)
        mass = torch.tensor([3, 2, 1, 4], device=self.device)
        primitive_k = k.repeat_interleave(mass, dim=2)
        primitive_v = v.repeat_interleave(mass, dim=2)
        k_full = repeat_kv(primitive_k, 3)
        v_full = repeat_kv(primitive_v, 3)
        torch.testing.assert_close(k_full, primitive_k.repeat_interleave(3, dim=1))
        logits = (q @ k_full.transpose(-2, -1)) * 0.25
        exact = logits.softmax(-1) @ v_full
        compressed = F.scaled_dot_product_attention(
            q, repeat_kv(k, 3), repeat_kv(v, 3), attn_mask=biased_mask(mass.float().log(), q.dtype, False))
        error = (exact - compressed).abs().max().item()
        print(f"identical-token theorem max abs error = {error:.3g}", flush=True)
        self.assertLess(error, 1e-5)
        # Check the exact FP32 log-mass path used by the BF16 pilot.
        flex, _ = pilot_attention(None, q[:, :, :1], k, v, None, scaling=0.25,
                                  mass_bias=mass.float().log())
        torch.testing.assert_close(flex.transpose(1, 2), exact[:, :, :1], atol=1e-5, rtol=0)

    def test_greedy_exact_ward_and_singleton_positions(self):
        h, w, d = 4, 5, 32
        x = torch.randn(h * w, d, device=self.device)
        attention = torch.rand(h * w, device=self.device)
        weights = 0.5 / (h * w) + 0.5 * attention / attention.sum()
        ids = torch.arange(h * w, device=self.device)
        positions = torch.stack((ids * 0 + 11, ids // w + 11, ids % w + 11))
        leaves = [(0, h, 0, w)]
        xc = x.double().cpu().reshape(h, w, d)
        wc = weights.double().cpu().reshape(h, w)

        def gain(left, right):
            sums = []
            for a, b, c, d2 in (left, right):
                z = wc[a:b, c:d2]
                sums.append((z.sum(), (xc[a:b, c:d2] * z[..., None]).sum((0, 1)) / z.sum()))
            (wl, hl), (wr, hr) = sums
            return (wl * wr / (wl + wr) * (hl - hr).square().sum()).item()

        for budget in range(2, 13):
            choices = []
            for i, (a, b, c, e) in enumerate(leaves):
                splits = [((a, j, c, e), (j, b, c, e)) for j in range(a + 1, b)]
                splits += [((a, b, c, j), (a, b, j, e)) for j in range(c + 1, e)]
                choices.extend((gain(p, q), i, p, q) for p, q in splits)
            _, i, p, q = max(choices, key=lambda item: item[0])
            leaves[i] = p
            leaves.append(q)
            merged, pos, mass, rects = merge_visual(x, positions, h, w, budget, attention, 0.5)
            self.assertEqual(set(map(tuple, rects.tolist())), set(leaves))
            for j, (a, b, c, e) in enumerate(rects.tolist()):
                z = wc[a:b, c:e]
                center = (xc[a:b, c:e] * z[..., None]).sum((0, 1)) / z.sum()
                torch.testing.assert_close(merged[j], center.to(merged), atol=3e-6, rtol=3e-6)
                if mass[j] == 1:
                    self.assertTrue(torch.equal(pos[:, j], positions[:, a * w + c]))
                    self.assertTrue(torch.equal(merged[j], x[a * w + c]))

    def test_actual_qwen_layers_kv_and_mrope(self):
        config = Qwen2_5_VLConfig(text_config={
            "vocab_size": 128, "hidden_size": 96, "intermediate_size": 128,
            "bos_token_id": 1, "eos_token_id": 2, "num_hidden_layers": 4, "num_attention_heads": 6, "num_key_value_heads": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
            "use_sliding_window": False,
        }, vision_config={
            "depth": 1, "hidden_size": 32, "intermediate_size": 64, "out_hidden_size": 96,
            "num_heads": 4, "fullatt_block_indexes": [0],
        })
        config._attn_implementation = "sdpa"
        model = Qwen2_5_VLForConditionalGeneration(config).eval().to(self.device)
        pilot = QwenPilot(model)
        h, w, start, texts = 3, 5, 2, 7
        n = h * w
        hidden = torch.randn(1, n + texts, 96, device=self.device)
        raw = torch.arange(n + texts, device=self.device)
        positions = raw[None, None].expand(3, 1, -1).clone()
        positions[:, 0, start:start+n] = model.model.get_vision_position_ids(
            start, [torch.tensor(1), torch.tensor(h), torch.tensor(w)], device=self.device)
        observed = []
        handles = [layer.self_attn.register_forward_pre_hook(
            lambda _module, _args, kw: observed.append((kw["hidden_states"].shape[1],
                                                         kw["attention_mask"])), with_kwargs=True)
                   for layer in pilot.lm.layers]
        with torch.inference_mode():
            full = pilot.prefill(hidden, positions, start, h, w, slice(start+n, None), METHODS["Full"])
            native = pilot.lm(inputs_embeds=hidden, position_ids=positions, use_cache=True)
            expected_logits = model.lm_head(native.last_hidden_state[:, -1:])
            torch.testing.assert_close(full.logits, expected_logits, atol=2e-6, rtol=1e-5)
            for method in (METHODS["QuadMass-L0"], METHODS["QuadMass-L2"],
                           replace(METHODS["QuadMass-L2"], match_kv=True)):
                observed.clear()
                out = pilot.prefill(hidden, positions, start, h, w, slice(start+n, None), method)
                k = (n + 4) // 5
                self.assertEqual(out.hidden_lengths, [n+texts]*method.cut+[k+texts]*(4-method.cut))
                self.assertEqual(out.cache_lengths, out.hidden_lengths)
                self.assertEqual([x[0] for x in observed], out.hidden_lengths)
                self.assertTrue(torch.equal(out.positions[:, :, :start], positions[:, :, :start]))
                self.assertTrue(torch.equal(out.positions[:, :, start+k:], positions[:, :, start+n:]))
                for i in range(method.cut, 4):
                    keys = out.cache.layers[i].keys
                    self.assertEqual(tuple(keys.shape), (1, 2, texts+k, 16))
                    torch.testing.assert_close(observed[i][1][0, 0, -1], out.bias)
                observed.clear()
                pilot.decode(out.logits.argmax(-1), out, 0, method)
                for i, length in enumerate(out.cache_lengths):
                    self.assertEqual(out.cache.layers[i].keys.shape[-2], length + 1)
                    if i >= method.cut:
                        torch.testing.assert_close(observed[i][1][0, 0, 0, :-1], out.bias)
                self.assertIsNone(out.cache.moment)
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    unittest.main(verbosity=2)
