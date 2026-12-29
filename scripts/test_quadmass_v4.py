"""Phase 4D effective-mass, centroid and physical-cache checks."""

import unittest

import torch
import torch.nn.functional as F
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from quadmass import effective_log_mass, residual_coherence
from quadmass_ap import merge_ap
from quadmass_qwen import Method, QwenPilot, pilot_attention


class Phase4DTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_identical_kv_theorem(self):
        counts = torch.tensor([1, 5, 41], device="cuda")
        group = torch.repeat_interleave(torch.arange(3, device="cuda"), counts)
        representatives = counts.cumsum(0) - counts
        hidden = torch.randn(3, 32, device="cuda")[group]
        coherence = residual_coherence(hidden, group, representatives, counts)
        self.assertTrue(torch.equal(coherence, torch.ones_like(coherence)))
        q = torch.randn(1, 2, 1, 16, device="cuda")
        k = torch.randn(1, 2, 4, 16, device="cuda")
        v = torch.randn_like(k)
        indices = torch.cat((group.new_zeros(1), group + 1))
        expected = F.scaled_dot_product_attention(q, k[:, :, indices], v[:, :, indices])
        for power in (0, 2, 4, 8):
            mass = effective_log_mass(counts, coherence, power)
            self.assertTrue(torch.equal(mass, counts.float().log()))
            bias = torch.cat((mass.new_zeros(1), mass))
            actual, _ = pilot_attention(None, q, k, v, None, scaling=.25, mass_bias=bias)
            error = (expected - actual.transpose(1, 2)).abs().max().item()
            print(f"p={power}: identical K/V max attention error {error:.8g}", flush=True)
            self.assertLess(error, 1e-5)

    def test_orthogonal_heterogeneous_and_unweighted_centroid(self):
        h, w = 4, 12
        n = h * w
        ids = torch.arange(n, device="cuda")
        hidden = torch.eye(n, device="cuda")
        positions = torch.stack((ids * 0, ids // w, ids % w))
        group = torch.zeros_like(ids)
        masses = ids.new_tensor([n])
        coherence = residual_coherence(hidden, group, ids[:1], masses)
        torch.testing.assert_close(coherence, masses.float().rsqrt())
        self.assertLess(coherence.item(), 1)
        for power in (2, 4, 8):
            bias = effective_log_mass(masses, coherence, power).item()
            self.assertGreaterEqual(bias, 0)
            self.assertLess(bias, masses.float().log().item())
        options = dict(signed_attention=True, mass_power=4)
        weighted = merge_ap(hidden, positions, h, w, 5, ids.float(), .8, **options)
        uniform = merge_ap(hidden, positions, h, w, 5, ids.float(), .8, uniform_pool=True, **options)
        self.assertTrue(torch.equal(weighted.rectangles, uniform.rectangles))
        self.assertTrue(torch.equal(uniform.hidden[uniform.anchors], hidden[uniform.raster_ids[uniform.anchors]]))
        residual = ids < n - 4
        torch.testing.assert_close(uniform.hidden[~uniform.anchors], hidden[residual].mean(0, keepdim=True))
        self.assertTrue(torch.equal(uniform.positions[:, ~uniform.anchors],
                                    positions[:, residual].float().mean(1, keepdim=True).round().long()))
        self.assertFalse(torch.allclose(weighted.hidden[~weighted.anchors], uniform.hidden[~uniform.anchors]))
        reference = F.normalize(hidden[residual]).mean(0).norm()
        torch.testing.assert_close(uniform.log_mass[~uniform.anchors],
                                   effective_log_mass(masses - 4, reference, 4))
        self.assertTrue(torch.equal(uniform.log_mass[uniform.anchors], ids.new_zeros(4).float()))
        mixed = hidden.clone()
        mixed[residual] = torch.randn(1, n, device="cuda")
        identical = merge_ap(mixed, positions, h, w, 5, ids.float(), .8, uniform_pool=True, **options)
        self.assertTrue(torch.equal(identical.log_mass, identical.masses.float().log()))

    @torch.inference_mode()
    def test_physical_cache_and_mass(self):
        h, w, start, texts = 5, 8, 2, 7
        n = h * w
        ids = torch.arange(n, device="cuda")
        clean = torch.tensor([43, 44, 46], device="cuda")
        for layers, heads in ((28, 28), (36, 16)):
            width = heads * 16
            config = Qwen2_5_VLConfig(text_config={
                "vocab_size": 128, "hidden_size": width, "intermediate_size": width,
                "num_hidden_layers": layers, "num_attention_heads": heads,
                "num_key_value_heads": 4 if heads == 28 else 2, "use_sliding_window": False,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.,
                                    "mrope_section": [2, 3, 3]},
            }, vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                              "out_hidden_size": width, "num_heads": 4, "fullatt_block_indexes": [0]})
            config._attn_implementation = "sdpa"
            model = Qwen2_5_VLForConditionalGeneration(config).eval().to("cuda", torch.bfloat16)
            pilot = QwenPilot(model, exact_bias=True)
            hidden = torch.randn(1, n + texts, width, device="cuda", dtype=torch.bfloat16)
            positions = torch.arange(n + texts, device="cuda")[None, None].expand(3, 1, -1).clone()
            positions[:, 0, start:start + n] = torch.stack((ids * 0, ids // w, ids % w)) + start
            for retention in (20, 10):
                k = (retention * n + 99) // 100
                for uniform_pool in (False, True):
                    method = Method(0, "ap", beta=.5, gamma=.8, l0_mode="moran", mass=True,
                                    mass_power=4, uniform_pool=uniform_pool, retention=retention)
                    out = pilot.prefill(hidden, positions, start, h, w, slice(43, 46),
                                        method, clean_queries=clean)
                    self.assertEqual(out.cache_lengths, [texts + k] * layers)
                    self.assertEqual(out.hidden_lengths, [texts + k] * layers)
                    self.assertEqual(out.visual_masses.numel(), k)
                    self.assertEqual(out.visual_masses.sum().item(), n)
                    for layer, bias in zip(out.cache.layers, out.layer_biases, strict=True):
                        self.assertEqual(layer.keys.shape[-2], texts + k)
                        self.assertEqual(layer.values.shape[-2], texts + k)
                        self.assertIs(bias, out.bias)
                    pilot.decode(out.logits.argmax(-1), out, 0, method)
                    self.assertEqual([layer.keys.shape[-2] for layer in out.cache.layers],
                                     [texts + k + 1] * layers)
            print(f"BF16 {layers} layers / {heads} heads: exact physical K/V and HW mass at 20% and 10%.",
                  flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
