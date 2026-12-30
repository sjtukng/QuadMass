"""Qwen3-VL (DeepStack + QK-Norm + interleaved M-RoPE) batch-one prefill/decode with QuadMass."""

from dataclasses import dataclass
from fractions import Fraction
import math

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention.flex_attention import flex_attention
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    repeat_kv,
)

from quadmass import effective_log_mass, rectangle_sums, summed_area, ward_partition
from quadmass_ap import _representative
from quadmass_baselines import divprune_indices, s2prune_indices, topk
from quadmass_gated import DEFAULT_GATE_TAU, coherence_contrast_gate


@dataclass(frozen=True)
class Qwen3Method:
    cut: int
    selector: str
    retention: int = 20
    beta: float = 0.5
    mass: bool = True
    uniform_pool: bool = True
    gate_tau: float = DEFAULT_GATE_TAU
    residual_cap: int = 24


QWEN3_METHODS = {
    "Full": Qwen3Method(cut=0, selector="full", retention=100, mass=False),
    "FastV": Qwen3Method(cut=2, selector="fastv", mass=False),
    "DivPrune": Qwen3Method(cut=0, selector="divprune", mass=False),
    "S2Prune": Qwen3Method(cut=1, selector="s2prune", mass=False),
    "L0-Uniform-TopK": Qwen3Method(cut=0, selector="ap", mass=False, gate_tau=float("inf")),
    "QuadMass": Qwen3Method(cut=0, selector="ap", mass=True, gate_tau=DEFAULT_GATE_TAU),
}


@dataclass
class Qwen3Prefill:
    logits: torch.Tensor
    cache: DynamicCache
    positions: torch.Tensor  # shape (3, 1, seq_len)
    bias: torch.Tensor | None
    hidden_lengths: list
    cache_lengths: list
    partition_events: tuple
    visual_masses: torch.Tensor | None = None
    gate: dict | None = None


_flex_qwen3 = torch.compile(flex_attention, dynamic=True)
_PREFILL_KERNEL_OPTIONS = {"BLOCK_M": 64}


def qwen3_pilot_attention(module, query, key, value, attention_mask, scaling=None,
                          mass_bias=None, **kwargs):
    """Native SDPA when mass_bias is None; FP32 FlexAttention log-mass score_mod otherwise."""
    if mass_bias is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )
    if query.shape[-2] == 1:
        def score_mod(score, b, h, qi, ki):
            return score + mass_bias[ki]
        out = _flex_qwen3(query, key, value, score_mod=score_mod, scale=scaling, enable_gqa=True)
    else:
        def score_mod(score, b, h, qi, ki):
            return torch.where(qi >= ki, score + mass_bias[ki], -torch.inf)
        out = _flex_qwen3(
            query, key, value, score_mod=score_mod, scale=scaling, enable_gqa=True,
            kernel_options=_PREFILL_KERNEL_OPTIONS,
        )
    return out.transpose(1, 2).contiguous(), None


def cross_modal_qk_qwen3(layer, hidden, queries, vision):
    """Pre-RoPE cross-modal Q/K WITH Qwen3-VL's per-head QK-Norm applied."""
    attn = layer.self_attn
    norm = layer.input_layernorm(hidden)
    q_raw = attn.q_proj(norm[:, queries]).view(1, -1, attn.config.num_attention_heads, attn.head_dim)
    k_raw = attn.k_proj(norm[:, vision]).view(1, -1, attn.config.num_key_value_heads, attn.head_dim)
    q = attn.q_norm(q_raw).transpose(1, 2)
    k = attn.k_norm(k_raw).transpose(1, 2)
    return q, repeat_kv(k, attn.num_key_value_groups), attn.scaling


def l0_uniform_score_qwen3(layer, hidden, clean_queries, vision):
    """Calibration-free uniform head-averaged L2-normalized pre-RoPE Layer-0 score."""
    q, k, scaling = cross_modal_qk_qwen3(layer, hidden, clean_queries, vision)
    maps = ((q.float().mean(dim=2, keepdim=True) @ k.float().transpose(-2, -1)) * scaling)[0, :, 0]
    normalized = F.normalize(maps, dim=-1)
    return normalized.mean(0)


def prompt_attention_qwen3(layer, hidden, rotary, query_slice, visual_slice):
    """Post-RoPE FastV attention importance WITH Qwen3-VL QK-Norm."""
    attn = layer.self_attn
    norm = layer.input_layernorm(hidden)
    q_raw = attn.q_proj(norm[:, query_slice]).view(1, -1, attn.config.num_attention_heads, attn.head_dim)
    k_raw = attn.k_proj(norm).view(1, -1, attn.config.num_key_value_heads, attn.head_dim)
    q = attn.q_norm(q_raw).transpose(1, 2)
    k = attn.k_norm(k_raw).transpose(1, 2)
    cos, sin = rotary
    q, _ = apply_rotary_pos_emb(q, q, cos[:, query_slice], sin[:, query_slice])
    k, _ = apply_rotary_pos_emb(k, k, cos, sin)
    scores = (q.float() @ repeat_kv(k, attn.num_key_value_groups).float().transpose(-2, -1)) * attn.scaling
    loc = torch.arange(hidden.shape[1], device=hidden.device)
    scores.masked_fill_(loc[None, :] > loc[query_slice, None], -torch.inf)
    return scores.softmax(dim=-1)[0, :, :, visual_slice].mean(dim=(0, 1))


def merge_ap_with_deepstack(visual, deepstack, positions, h, w, budget, score, kb, beta=0.5):
    """Anchor-protected Ward bisection that synchronously pools visual hidden states and DeepStack tensors."""
    n = h * w
    loc = torch.arange(n, device=visual.device)
    ka = budget - kb
    anchors = topk(score, ka)
    if kb == 0:
        order = anchors.argsort()
        anchors = anchors[order]
        ds_out = [feat[anchors] for feat in deepstack]
        return (
            visual[anchors],
            ds_out,
            positions[:, anchors],
            torch.ones_like(anchors, dtype=torch.long),
            torch.ones_like(anchors, dtype=torch.bool),
            anchors,
            loc.new_empty((0, 4)),
            anchors.new_empty(0),
            order,
        )

    anchor_mask = torch.zeros(n, dtype=torch.bool, device=visual.device).scatter_(0, anchors, True)
    occupied = (~anchor_mask).long()
    shifted = score.float() - score.float().amin()
    ward_weights = 1.0 - beta + beta * n * shifted / shifted.sum().clamp_min(1e-30)
    active_weights = ward_weights * occupied
    counts = summed_area(occupied[:, None], h, w).to(torch.int32)
    rects, _, _, _ = ward_partition(visual, h, w, kb, active_weights, counts)

    # Unweighted uniform pooling over non-anchor cells in each residual rectangle.
    res_f = occupied.float()
    res_table = summed_area(res_f[:, None], h, w)
    block_mass = rectangle_sums(res_table, rects).flatten()

    def _pool(feat):
        f_float = feat.float()
        center = (f_float * res_f[:, None]).sum(0) / res_f.sum()
        sat = summed_area((f_float - center) * res_f[:, None], h, w)
        return (rectangle_sums(sat, rects) / block_mass[:, None] + center).to(feat.dtype)

    pooled_visual = _pool(visual)
    pooled_ds = [_pool(feat) for feat in deepstack]

    offset = positions[:, :1]
    coord = (positions - offset).T.float()
    w_coord = coord * res_f[:, None]
    block_pos = (rectangle_sums(summed_area(w_coord, h, w), rects) / block_mass[:, None]).round().long().T + offset

    origin_yx = positions[1:, :1] - torch.stack((loc[:1] // w, loc[:1] % w))
    yx = (block_pos[1:] - origin_yx).T.contiguous().to(torch.int32)
    reps = torch.empty(kb, dtype=torch.long, device=visual.device)
    _representative[(kb,)](rects, occupied, yx, reps, None, n, w, triton.next_power_of_2(n), False)

    singleton = rectangle_sums(counts, rects).flatten() == 1
    pooled_visual = torch.where(singleton[:, None], visual[reps], pooled_visual)
    pooled_ds = [torch.where(singleton[:, None], feat[reps], p) for feat, p in zip(deepstack, pooled_ds)]
    block_pos = torch.where(singleton[None, :], positions[:, reps], block_pos)

    pos = torch.cat((positions[:, anchors], block_pos), dim=1)
    # Sort stably by spatial raster order (matches Qwen2.5-VL packet ordering).
    order = (pos[1] * w + pos[2]).argsort(stable=True)
    masses = torch.cat((torch.ones_like(anchors, dtype=torch.long), block_mass.round().long()))[order]
    visual_out = torch.cat((visual[anchors], pooled_visual))[order]
    ds_out = [torch.cat((feat[anchors], p))[order] for feat, p in zip(deepstack, pooled_ds)]
    return (
        visual_out,
        ds_out,
        pos[:, order],
        masses,
        (order < ka),
        anchors,
        rects,
        reps,
        order,
    )


class Qwen3Pilot:
    def __init__(self, model):
        self.model = model
        self.inner = model.model
        self.lm = self.inner.language_model
        ALL_ATTENTION_FUNCTIONS.register("quadmass_qwen3", qwen3_pilot_attention)
        self.lm.config._attn_implementation = "quadmass_qwen3"
        for layer in self.lm.layers:
            layer.self_attn.config._attn_implementation = "quadmass_qwen3"
        assert not getattr(self.lm, "has_sliding_layers", False)

    def _run_layer(self, index, hidden, rotary, cache, bias=None, deepstack_feat=None, start=None, vis_len=None):
        hidden = self.lm.layers[index](
            hidden,
            position_embeddings=rotary,
            cache=cache,
            use_cache=True,
            attention_mask=None,
            mass_bias=bias,
        )
        if deepstack_feat is not None:
            out = hidden.clone()
            out[0, start:start + vis_len, :] = out[0, start:start + vis_len, :] + deepstack_feat.to(out.device, out.dtype)
            hidden = out
        return hidden

    def _logits(self, hidden):
        return self.model.lm_head(self.lm.norm(hidden[:, -1:]))

    @torch.inference_mode()
    def prefill(self, hidden, positions, start, h, w, deepstack, clean_queries, method,
                image=None, measure=False):
        n = h * w
        stop = start + n
        vision = slice(start, stop)
        text_length = hidden.shape[1] - n
        budget = n if method.selector == "full" else (method.retention * n + 99) // 100
        cache = DynamicCache(config=self.lm.config)
        rotary = self.lm.rotary_emb(hidden, positions)
        hidden_lengths = []
        part_events = ()
        bias = None
        masses = None
        gate = None
        ds_list = [f.to(hidden.device, hidden.dtype) for f in deepstack]
        orig_visual = None
        fastv_scores = None
        cur_vis_len = n

        for index in range(method.cut):
            if index == method.cut - 1:
                if method.selector == "s2prune":
                    orig_visual = hidden[0, vision].clone()
                elif method.selector == "fastv":
                    fastv_scores = prompt_attention_qwen3(self.lm.layers[index], hidden, rotary, slice(-1, None), vision)
            hidden_lengths.append(hidden.shape[1])
            ds_cur = ds_list[index] if index < len(ds_list) else None
            hidden = self._run_layer(index, hidden, rotary, cache, None, ds_cur, start, cur_vis_len)

        if method.selector != "full":
            visual = hidden[0, vision]
            ds_rem = ds_list[method.cut:]

            if method.selector == "ap":
                l0_score = l0_uniform_score_qwen3(self.lm.layers[0], hidden, clean_queries, vision)
                if measure:
                    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ev0.record()
                gate = coherence_contrast_gate(
                    visual, l0_score, h, w, budget, tau=method.gate_tau, residual_cap=method.residual_cap
                )
                kb = gate["kb"]
                vis_out, ds_pooled, pos_out, masses, _, _, _, _, _ = merge_ap_with_deepstack(
                    visual, ds_rem, positions[:, 0, vision], h, w, budget, l0_score, kb, beta=method.beta
                )
                if measure:
                    ev1.record()
                    part_events = (ev0, ev1)
                hidden = torch.cat((hidden[:, :start], vis_out[None], hidden[:, stop:]), dim=1)
                positions = torch.cat((positions[:, :, :start], pos_out[:, None], positions[:, :, stop:]), dim=2)
                rotary = self.lm.rotary_emb(hidden, positions)
                ds_list = ds_list[:method.cut] + ds_pooled
                if kb > 0 and method.mass:
                    bias = hidden.new_zeros(text_length + budget, dtype=torch.float32)
                    bias[start:start + budget] = effective_log_mass(masses, None, 0)
                cur_vis_len = budget
            else:
                if measure:
                    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ev0.record()
                if method.selector == "divprune":
                    indices = divprune_indices(visual, budget)
                elif method.selector == "fastv":
                    indices = topk(fastv_scores, budget)
                elif method.selector == "s2prune":
                    erc = (visual - orig_visual).float().norm(dim=-1)
                    indices = s2prune_indices(erc, image, h, w, budget)
                    absolute = torch.cat((
                        torch.arange(start, device=hidden.device),
                        start + indices,
                        torch.arange(stop, hidden.shape[1], device=hidden.device),
                    ))
                    cache.layers[0].keys = cache.layers[0].keys.index_select(-2, absolute)
                    cache.layers[0].values = cache.layers[0].values.index_select(-2, absolute)
                else:
                    raise ValueError(method.selector)
                vis_out = visual[indices]
                pos_out = positions[:, 0, start + indices]
                ds_pooled = [feat[indices] for feat in ds_rem]
                if measure:
                    ev1.record()
                    part_events = (ev0, ev1)
                hidden = torch.cat((hidden[:, :start], vis_out[None], hidden[:, stop:]), dim=1)
                positions = torch.cat((positions[:, :, :start], pos_out[:, None], positions[:, :, stop:]), dim=2)
                rotary = self.lm.rotary_emb(hidden, positions)
                ds_list = ds_list[:method.cut] + ds_pooled
                cur_vis_len = budget

        for index in range(method.cut, len(self.lm.layers)):
            hidden_lengths.append(hidden.shape[1])
            ds_cur = ds_list[index] if index < len(ds_list) else None
            hidden = self._run_layer(index, hidden, rotary, cache, bias, ds_cur, start, cur_vis_len)

        cache_lengths = [cache.get_seq_length(i) for i in range(len(self.lm.layers))]
        expected = text_length + budget
        assert all(l == expected for l in hidden_lengths[method.cut:])
        assert all(l == expected for l in cache_lengths[method.cut:])
        return Qwen3Prefill(
            self._logits(hidden), cache, positions, bias, hidden_lengths, cache_lengths,
            part_events, masses, gate,
        )

    @torch.inference_mode()
    def decode(self, token, prefill, step):
        hidden = self.lm.embed_tokens(token.reshape(1, 1))
        pos = prefill.positions[:, :, -1:] + 1 + step
        rotary = self.lm.rotary_emb(hidden, pos)
        bias = None if prefill.bias is None else torch.cat((prefill.bias, prefill.bias.new_zeros(step + 1)))
        for index in range(len(self.lm.layers)):
            hidden = self._run_layer(index, hidden, rotary, prefill.cache, bias)
        return self._logits(hidden)
