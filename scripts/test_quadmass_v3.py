"""Phase 4C invariants at the layer-0 boundary."""

from dataclasses import replace
import unittest

import test_quadmass_v2
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from quadmass_ap import merge_ap
from quadmass_baselines import hawk_indices
from quadmass_qwen import (
    METHODS, Method, QwenPilot, cross_modal_qk, l0_importance, spatial_head_weights,
)


class Phase4CTests(unittest.TestCase):
    grid = test_quadmass_v2.QuadMassAPTests.grid
    test_identical_kv_theorem = test_quadmass_v2.QuadMassAPTests.test_identical_kv_theorem

    def setUp(self):
        torch.manual_seed(19)

    def test_signed_rank_mass_and_exact_singletons(self):
        for h, w in ((1, 40), (5, 8), (8, 5), (40, 1)):
            ids, hidden, positions = self.grid(h, w, 32)
            scores = 13 - ids.float()
            for k in (4, 8):
                for gamma in (0, .4, .5, .6, .7, .8, 1):
                    for uniform in (False, True):
                        result = merge_ap(hidden, positions, h, w, k, scores, gamma,
                                          signed_attention=True, uniform_pool=uniform)
                        self.assertEqual(len(result.masses), k)
                        self.assertEqual(int(result.masses.sum()), h * w if gamma < 1 else k)
                        self.assertTrue(bool((result.masses > 0).all()))
                        self.assertEqual(result.raster_ids.unique().numel(), k)
                        self.assertTrue(torch.isfinite(result.hidden).all())
                        anchor_count = int(gamma * k)
                        self.assertEqual(int(result.anchors.sum()), anchor_count)
                        torch.testing.assert_close(result.raster_ids[result.anchors], ids[:anchor_count])
                        singleton = result.masses == 1
                        source = result.raster_ids[singleton]
                        self.assertTrue(torch.equal(result.hidden[singleton], hidden[source]))
                        self.assertTrue(torch.equal(result.positions[:, singleton], positions[:, source]))
                        coverage = (ids < anchor_count).long()
                        for y0, y1, x0, x1 in result.rectangles.tolist():
                            members = ((ids >= anchor_count) & (ids // w >= y0) & (ids // w < y1)
                                       & (ids % w >= x0) & (ids % w < x1))
                            self.assertTrue(bool(members.any()))
                            coverage += members
                        if gamma < 1:
                            self.assertTrue(torch.equal(coverage, torch.ones_like(ids)))

    def test_spatial_weights(self):
        y, x = torch.meshgrid(torch.arange(4, device="cuda"), torch.arange(6, device="cuda"), indexing="ij")
        maps = torch.stack((y, (y + x) % 2, x * 0)).float()
        for contrast in (False, True):
            torch.testing.assert_close(spatial_head_weights(maps, contrast),
                                       maps.new_tensor([1., 0., 0.]))
            torch.testing.assert_close(spatial_head_weights(maps[1:], contrast),
                                       maps.new_tensor([.5, .5]))

    @torch.inference_mode()
    def test_28_layer_physical_cache_and_hawk_identity(self):
        config = Qwen2_5_VLConfig(text_config={
            "vocab_size": 128, "hidden_size": 448, "intermediate_size": 448,
            "num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4,
            "bos_token_id": 1, "eos_token_id": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]},
            "use_sliding_window": False,
        }, vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                          "out_hidden_size": 448, "num_heads": 4, "fullatt_block_indexes": [0]})
        config._attn_implementation = "sdpa"
        model = Qwen2_5_VLForConditionalGeneration(config).eval().to("cuda", torch.bfloat16)
        pilot = QwenPilot(model, exact_bias=True)
        h, w, n, start, texts = 5, 8, 40, 2, 7
        _, visual, grid_pos = self.grid(h, w, 448)
        hidden = torch.cat((visual[:start], visual, visual[-(texts-start):]))[None]
        positions = torch.arange(n + texts, device="cuda")[None, None].expand(3, 1, -1).clone()
        positions[:, 0, start:start+n] = grid_pos
        query_slice = slice(43, 46)
        clean = torch.tensor([43, 44, 46], device="cuda")
        base = Method(0, "ap", beta=.5, mass=True, l0_mode="spatial")
        vision = slice(start, start + n)
        score, _ = l0_importance(pilot.lm.layers[0], hidden, query_slice, vision, h, w, "hawk")
        q, k, scale = cross_modal_qk(pilot.lm.layers[0], hidden, query_slice, vision)
        for retention in (20, 10):
            budget = (n * retention + 99) // 100
            expected = texts + budget
            controls = replace(base, gamma=1, l0_mode="hawk", query_mode="hawk_slice")
            selected = merge_ap(visual, grid_pos, h, w, budget, score, 1, signed_attention=True)
            torch.testing.assert_close(selected.raster_ids, hawk_indices(q, k, budget, scale))
            inputs = (hidden, positions, start, h, w, query_slice)
            hard = pilot.prefill(*inputs, replace(METHODS["HAWK"], retention=retention))
            pure = pilot.prefill(*inputs, replace(controls, retention=retention), clean_queries=clean)
            self.assertTrue(torch.equal(hard.logits, pure.logits))
            self.assertTrue(torch.equal(hard.positions, pure.positions))
            for method in (base, replace(base, l0_mode="uniform"), replace(base, l0_mode="moran"),
                           replace(controls, gamma=.7), replace(base, cut=2, gamma=.7)):
                method = replace(method, retention=retention)
                out = pilot.prefill(*inputs, method, clean_queries=clean)
                lengths = [n + texts] * method.cut + [expected] * (28 - method.cut)
                self.assertEqual(out.hidden_lengths, lengths)
                self.assertEqual(out.cache_lengths, lengths)
                self.assertEqual(int(out.bias[start:start+budget].exp().round().sum()), n)
                self.assertEqual(out.bias.dtype, torch.float32)
                self.assertTrue(torch.equal(out.positions[:, :, -5:], positions[:, :, -5:]))
                for layer, length in zip(out.cache.layers, lengths):
                    self.assertEqual(layer.keys.shape[-2], length)
                    self.assertEqual(layer.values.shape[-2], length)
                pilot.decode(out.logits.argmax(-1), out, 0, method)
                self.assertEqual([layer.keys.shape[-2] for layer in out.cache.layers],
                                 [length + 1 for length in lengths])
        print("Verified BF16 Qwen physical K/V in all 28 layers at 20% and 10%, plus decode and HAWK identity.",
              flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
