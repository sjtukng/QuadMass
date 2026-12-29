"""GPU invariants for masked Ward, FocusAttn, FP32 log mass and Qwen cache."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv

from quadmass_ap import focus_attention, merge_ap
from quadmass_qwen import Method, QwenPilot, pilot_attention


class QuadMassAPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def grid(self, h, w, d):
        ids = torch.arange(h * w, device="cuda")
        x = torch.randn(h * w, d, device="cuda", dtype=torch.bfloat16)
        pos = torch.stack((ids * 0 + 8, ids // w + 8, ids % w + 8))
        return ids, x, pos

    def test_focus(self):
        heads = torch.tensor([[.1, .1, .1, .1], [.4, 0, 0, 0], [0, .2, 0, 0]], device="cuda")
        expected = torch.tensor([.4 * .4 / .6, .2 * .2 / .6, 0, 0], device="cuda")
        torch.testing.assert_close(focus_attention(heads), expected)
        torch.testing.assert_close(focus_attention(heads[:1]), heads[0])

    def test_partitions_and_exact_singletons(self):
        for h, w in ((1, 40), (5, 8), (8, 5), (40, 1)):
            ids, x, pos = self.grid(h, w, 32)
            n = h * w
            k = (n + 4) // 5
            # Consecutive high scores force empty candidate cuts near borders.
            score = (n - ids).float()
            for gamma in (0, .4, .5, .6, .7, .8, 1):
                out = merge_ap(x, pos, h, w, k, score, gamma)
                ka = int(gamma * k)
                self.assertEqual(int(out.anchors.sum()), ka)
                self.assertEqual(len(out.rectangles), k - ka)
                self.assertEqual(len(out.masses), k)
                self.assertEqual(int(out.masses.sum()), n if gamma < 1 else k)
                self.assertGreaterEqual(int(out.masses.min()), 1)
                self.assertEqual(len(out.raster_ids.unique()), k)
                self.assertTrue(torch.equal(out.raster_ids[out.anchors], ids[:ka]))
                singleton = out.masses == 1
                self.assertTrue(torch.equal(out.hidden[singleton], x[out.raster_ids[singleton]]))
                self.assertTrue(torch.equal(out.positions[:, singleton], pos[:, out.raster_ids[singleton]]))
                order = out.positions[1] * w + out.positions[2]
                self.assertTrue(bool((order[1:] >= order[:-1]).all()))
                covered = torch.zeros_like(ids)
                covered[out.raster_ids[out.anchors]] = 1
                for a, b, c, d in out.rectangles.tolist():
                    members = (ids // w >= a) & (ids // w < b) & (ids % w >= c) & (ids % w < d) & (ids >= ka)
                    self.assertTrue(bool(members.any()))
                    covered += members
                if gamma < 1:
                    self.assertTrue(torch.equal(covered, torch.ones_like(ids)))

    def test_decimal_anchor_budget(self):
        h, w = 30, 30
        ids, x, pos = self.grid(h, w, 32)
        out = merge_ap(x, pos, h, w, 180, -ids.float(), .7)
        self.assertEqual(int(out.anchors.sum()), 126)
        self.assertEqual(len(out.rectangles), 54)
        self.assertEqual(int(out.masses.sum()), 900)

    def test_identical_kv_theorem(self):
        h, w = 9, 11
        ids, x, pos = self.grid(h, w, 32)
        out = merge_ap(x, pos, h, w, 20, torch.rand_like(ids, dtype=torch.float32), .5)
        group = torch.full_like(ids, -1)
        for j, (source, anchor) in enumerate(zip(out.raster_ids.tolist(), out.anchors.tolist())):
            if anchor:
                group[source] = j
        for a, b, c, d in out.rectangles.tolist():
            box = (ids // w >= a) & (ids // w < b) & (ids % w >= c) & (ids % w < d)
            j = torch.where(box[out.raster_ids] & ~out.anchors)[0].item()
            group[box & (group < 0)] = j
        torch.testing.assert_close(group.bincount(), out.masses)
        q = torch.randn(1, 6, 1, 16, device="cuda")
        k = torch.randn(1, 2, 20, 16, device="cuda")
        v = torch.randn_like(k)
        text_k = torch.randn_like(k[:, :, :3])
        text_v = torch.randn_like(v[:, :, :3])
        full_k = repeat_kv(torch.cat((text_k, k[:, :, group]), dim=2), 3)
        full_v = repeat_kv(torch.cat((text_v, v[:, :, group]), dim=2), 3)
        exact = (q @ full_k.transpose(-2, -1) * .25).softmax(-1) @ full_v
        bias = torch.cat((q.new_zeros(3), out.masses.float().log()))
        compressed, _ = pilot_attention(None, q, torch.cat((text_k, k), dim=2),
                                         torch.cat((text_v, v), dim=2), None, scaling=.25, mass_bias=bias)
        error = (exact - compressed.transpose(1, 2)).abs().max().item()
        print(f"FP32 FlexAttention identical-K/V max error: {error:.8g}", flush=True)
        self.assertLess(error, 1e-5)

    @torch.inference_mode()
    def test_real_qwen_cache_and_progressive_mass(self):
        config = Qwen2_5_VLConfig(text_config={
            "vocab_size": 128, "hidden_size": 96, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 6, "num_key_value_heads": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
            "use_sliding_window": False,
        }, vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                          "out_hidden_size": 96, "num_heads": 4, "fullatt_block_indexes": [0]})
        config._attn_implementation = "sdpa"
        pilot = QwenPilot(Qwen2_5_VLForConditionalGeneration(config).eval().to("cuda", torch.bfloat16), exact_bias=True)
        h, w, n, start, texts = 5, 8, 40, 2, 7
        _, x, pos = self.grid(h, w, 96)
        hidden = torch.cat((x[:start], x, x[-(texts-start):]))[None]
        positions = torch.arange(n + texts, device="cuda")[None, None].expand(3, 1, -1).clone()
        positions[:, 0, start:start+n] = pos
        queries = torch.tensor([43, 44, 46], device="cuda")
        variants = ((Method(2, "ap", beta=.5, mass=True), [47, 47, 15, 15]),
                    (Method(1, "ap", beta=.5, mass=True, schedule=((1, 50), (3, 20))), [47, 27, 27, 15]))
        for method, expected in variants:
            out = pilot.prefill(hidden, positions, start, h, w, None, method, clean_queries=queries)
            self.assertEqual(out.cache_lengths, expected)
            self.assertEqual(out.hidden_lengths, expected)
            torch.testing.assert_close(out.bias[start:-5].exp().round().sum(), out.bias.new_tensor(n))
            self.assertTrue(torch.equal(out.positions[:, :, -5:], positions[:, :, -5:]))
            for layer, length in zip(out.cache.layers, expected):
                self.assertEqual(layer.keys.shape[-2], length)
                self.assertEqual(layer.values.shape[-2], length)
            pilot.decode(out.logits.argmax(-1), out, 0, method)
            self.assertEqual([layer.keys.shape[-2] for layer in out.cache.layers], [n + 1 for n in expected])

    @torch.inference_mode()
    def test_partition_latency(self):
        h, w = 32, 64
        ids, x, pos = self.grid(h, w, 3584)
        score = torch.rand_like(ids, dtype=torch.float32)
        for gamma in (0, .5):
            for _ in range(8):
                merge_ap(x, pos, h, w, 410, score, gamma)
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(50)]
            for begin, end in events:
                begin.record()
                merge_ap(x, pos, h, w, 410, score, gamma)
                end.record()
            torch.cuda.synchronize()
            p95 = torch.tensor([a.elapsed_time(b) for a, b in events]).quantile(.95).item()
            print(f"2048x3584 BF16 masked partition+merge gamma={gamma:g} p95: {p95:.3f} ms", flush=True)
            self.assertLess(p95, 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
