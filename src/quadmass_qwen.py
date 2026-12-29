"""Qwen2.5-VL batch-one prefill/decode with original-frame M-RoPE."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    repeat_kv,
)

from quadmass import biased_mask, effective_log_mass, merge_visual, rectangle_sums, summed_area
from quadmass_ap import focus_attention, merge_ap
from quadmass_baselines import divprune_indices, hawk_indices, hawk_scores, s2prune_indices, topk


@dataclass(frozen=True)
class Method:
    cut: int
    selector: str
    beta: float = 0.0
    mass: bool = False
    last_raster: bool = False
    match_kv: bool = False
    query_mode: str = "clean_q_trigger_focus"
    gamma: float = 0.5
    schedule: tuple = ()
    retention: int = 20
    l0_mode: str | None = None
    uniform_pool: bool = False
    mass_power: int = 0


METHODS = {
    "Full": Method(0, "full"),
    "FastV": Method(2, "fastv"),
    "DivPrune": Method(0, "divprune"),
    "HAWK": Method(0, "hawk"),
    "S2Prune": Method(1, "s2prune"),
    "UniformPool+LogMass": Method(0, "uniform", mass=True),
    "QuadMass-L0": Method(0, "ward", mass=True),
    "QuadMass-L2": Method(2, "ward", beta=0.5, mass=True),
}


class PilotCache(DynamicCache):
    def __init__(self, config):
        super().__init__(config=config)
        self.moment = None

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.moment is not None and self.moment[0] == layer_idx:
            _, visual_slice, keys, values = self.moment
            key_states[:, :, visual_slice, :] = keys
            value_states[:, :, visual_slice, :] = values
            self.moment = None
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def project(projection, hidden, head_dim):
    return projection(hidden).view(1, hidden.shape[1], -1, head_dim).transpose(1, 2)


def cross_modal_qk(layer, hidden, queries, vision):
    attn = layer.self_attn
    norm = layer.input_layernorm(hidden)
    q = project(attn.q_proj, norm[:, queries], attn.head_dim)
    k = project(attn.k_proj, norm[:, vision], attn.head_dim)
    return q, repeat_kv(k, attn.num_key_value_groups), attn.scaling


def spatial_head_weights(maps, contrast):
    """Moran's I on the non-wrapping horizontal and vertical lattice edges."""
    centered = maps - maps.mean(dim=(1, 2), keepdim=True)
    variance = centered.square().mean(dim=(1, 2))
    h, w = maps.shape[-2:]
    edges = h * (w - 1) + (h - 1) * w
    products = (centered[:, :, :-1] * centered[:, :, 1:]).sum(dim=(1, 2))
    products += (centered[:, :-1, :] * centered[:, 1:, :]).sum(dim=(1, 2))
    weights = (products / (edges * variance + 1e-12)).clamp_min(0).square()
    if contrast:
        peak = torch.quantile(centered.flatten(1), 0.98, dim=1)
        weights = weights * (peak / (variance.sqrt() + 1e-12)).clamp_min(0)
    total = weights.sum()
    return torch.where(total > 0, weights / total.clamp_min(1e-30),
                       torch.full_like(weights, 1 / len(weights)))


def l0_importance(layer, hidden, queries, vision, h, w, mode):
    q, k, scaling = cross_modal_qk(layer, hidden, queries, vision)
    if mode == "hawk":
        return hawk_scores(q, k, scaling), None
    # Averaging queries before the dot product is equivalent in FP32.
    maps = ((q.float().mean(dim=2, keepdim=True) @ k.float().transpose(-2, -1))
            * scaling)[0, :, 0]
    normalized = F.normalize(maps, dim=-1)
    if mode == "uniform":
        return normalized.mean(0), None
    weights = spatial_head_weights(maps.reshape(-1, h, w), contrast=mode == "spatial")
    return (normalized * weights[:, None]).sum(0), weights


def prompt_attention(layer, hidden, rotary, query_slice, visual_slice, *, focus=False, bias=None):
    """Compute the same post-RoPE softmax as Qwen for selected text queries."""
    attn = layer.self_attn
    norm = layer.input_layernorm(hidden)
    q = project(attn.q_proj, norm[:, query_slice], attn.head_dim)
    k = project(attn.k_proj, norm, attn.head_dim)
    cos, sin = rotary
    q, _ = apply_rotary_pos_emb(q, q, cos[:, query_slice], sin[:, query_slice])
    k, _ = apply_rotary_pos_emb(k, k, cos, sin)
    scores = (q.float() @ repeat_kv(k, attn.num_key_value_groups).float().transpose(-2, -1)) * attn.scaling
    if bias is not None:
        scores = scores + bias
    loc = torch.arange(hidden.shape[1], device=hidden.device)
    scores.masked_fill_(loc[None, :] > loc[query_slice, None], -torch.inf)
    visual_attention = scores.softmax(dim=-1)[0, :, :, visual_slice]
    if focus:
        return focus_attention(visual_attention.mean(1))
    return visual_attention.mean(dim=(0, 1))


def match_post_rope(layer, hidden, rotary, rects, h, w, masses):
    """Unweighted componentwise K/V means, computed after original-position RoPE."""
    a = layer.self_attn
    norm = layer.input_layernorm(hidden)
    keys = project(a.k_proj, norm, a.head_dim)
    values = project(a.v_proj, norm, a.head_dim)
    cos, sin = rotary
    _, keys = apply_rotary_pos_emb(keys, keys, cos, sin)
    packed = torch.cat((keys, values), dim=1)[0].transpose(0, 1).contiguous()
    averages = rectangle_sums(summed_area(packed.float(), h, w), rects) / masses[:, None]
    averages = averages.to(keys.dtype).view(1, -1, a.num_key_value_heads * 2, a.head_dim)
    return averages.transpose(1, 2).chunk(2, dim=1)


@dataclass
class Prefill:
    logits: torch.Tensor
    cache: PilotCache
    positions: torch.Tensor
    bias: torch.Tensor | None
    hidden_lengths: list
    cache_lengths: list
    partition_events: tuple | None
    layer_biases: list | None = None
    stage_events: tuple = ()
    head_weights: torch.Tensor | None = None
    visual_masses: torch.Tensor | None = None


_flex = torch.compile(flex_attention, dynamic=True)


def pilot_attention(module, query, key, value, attention_mask, scaling=None,
                    mass_bias=None, **kwargs):
    if mass_bias is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      scaling=scaling, **kwargs)
    if query.shape[-2] == 1:
        def score_mod(score, b, h, qi, ki):
            return score + mass_bias[ki]
    else:
        def score_mod(score, b, h, qi, ki):
            return torch.where(qi >= ki, score + mass_bias[ki], -torch.inf)

    output = _flex(query, key, value, score_mod=score_mod, scale=scaling, enable_gqa=True)
    return output.transpose(1, 2).contiguous(), None


class QwenPilot:
    merge_packets = staticmethod(merge_ap)

    def __init__(self, model, exact_bias=False):
        self.model = model
        self.inner = model.model
        self.lm = self.inner.language_model
        assert not self.lm.has_sliding_layers
        self.exact_bias = exact_bias
        if exact_bias:
            ALL_ATTENTION_FUNCTIONS.register("quadmass_pilot", pilot_attention)
            self.lm.config._attn_implementation = "quadmass_pilot"

    def run_layer(self, index, hidden, rotary, cache, mask, bias=None):
        return self.lm.layers[index](hidden, position_embeddings=rotary,
                                     cache=cache, use_cache=True, attention_mask=mask, mass_bias=bias)

    def logits(self, hidden):
        return self.model.lm_head(self.lm.norm(hidden[:, -1:]))

    def prefill(self, hidden, positions, start, h, w, query_slice, method, image=None,
                measure=False, clean_queries=None):
        if method.selector == "ap":
            return self.prefill_ap(hidden, positions, start, h, w, query_slice, clean_queries, method, measure)
        n = h * w
        stop = start + n
        budget = (method.retention * n + 99) // 100
        vision = slice(start, stop)
        text_length = hidden.shape[1] - n
        cache = PilotCache(self.lm.config)
        rotary = self.lm.rotary_emb(hidden, positions)
        hidden_lengths = []
        original_visual, importance = None, None
        partition_events = None
        mask, full_bias = None, None
        for index in range(method.cut):
            if index == method.cut - 1:
                if method.selector == "s2prune":
                    original_visual = hidden[0, vision]
                if method.selector == "fastv" or method.beta:
                    queries = slice(-1, None) if method.selector == "fastv" else query_slice
                    importance = prompt_attention(self.lm.layers[index], hidden, rotary, queries, vision)
            hidden_lengths.append(hidden.shape[1])
            hidden = self.run_layer(index, hidden, rotary, cache, None)

        if method.selector != "full":
            visual = hidden[0, vision]
            if measure:
                partition_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                partition_events[0].record()
            if method.selector in {"ward", "uniform"}:
                merged, pos, masses, rects = merge_visual(
                    visual, positions[:, 0, vision], h, w, budget,
                    attention=importance, beta=method.beta, uniform=method.selector == "uniform",
                    last_raster=method.last_raster,
                )
                if method.match_kv:
                    original_rope = tuple(x[:, vision] for x in rotary)
                    keys, values = match_post_rope(self.lm.layers[method.cut], hidden[:, vision],
                                                   original_rope, rects, h, w, masses)
                    cache.moment = (method.cut, slice(start, start + budget), keys, values)
            else:
                if method.selector == "hawk":
                    q, k, scaling = cross_modal_qk(self.lm.layers[method.cut], hidden, query_slice, vision)
                    indices = hawk_indices(q, k, budget, scaling)
                elif method.selector == "divprune":
                    indices = divprune_indices(visual, budget)
                elif method.selector == "fastv":
                    indices = topk(importance, budget)
                elif method.selector == "s2prune":
                    erc = (visual - original_visual).float().norm(dim=-1)
                    indices = s2prune_indices(erc, image, h, w, budget)
                    # S2Prune's official Qwen path also gathers the prefix cache.
                    absolute = torch.cat((torch.arange(start, device=hidden.device),
                                          start + indices,
                                          torch.arange(stop, hidden.shape[1], device=hidden.device)))
                    cache.layers[0].keys = cache.layers[0].keys.index_select(-2, absolute)
                    cache.layers[0].values = cache.layers[0].values.index_select(-2, absolute)
                else:
                    raise ValueError(method.selector)
                merged, pos = visual[indices], positions[:, 0, start + indices]
            if partition_events:
                partition_events[1].record()
            hidden = torch.cat((hidden[:, :start], merged[None], hidden[:, stop:]), dim=1)
            positions = torch.cat((positions[:, :, :start], pos[:, None], positions[:, :, stop:]), dim=2)
            rotary = self.lm.rotary_emb(hidden, positions)
            if method.mass:
                full_bias = torch.cat((torch.zeros(start, device=hidden.device),
                                       masses.float().log(),
                                       torch.zeros(text_length - start, device=hidden.device)))
                if not self.exact_bias:
                    mask = biased_mask(full_bias, hidden.dtype, prefill=True)

        for index in range(method.cut, len(self.lm.layers)):
            hidden_lengths.append(hidden.shape[1])
            hidden = self.run_layer(index, hidden, rotary, cache, mask, full_bias if self.exact_bias else None)
        lengths = [cache.get_seq_length(i) for i in range(len(self.lm.layers))]
        expected = text_length + (n if method.selector == "full" else budget)
        assert all(length == expected for length in hidden_lengths[method.cut:])
        assert all(length == expected for length in lengths[method.cut:])
        return Prefill(self.logits(hidden), cache, positions, full_bias, hidden_lengths, lengths, partition_events)

    def prefill_ap(self, hidden, positions, start, h, w, query_slice, clean_queries, method, measure):
        assert self.exact_bias
        original_size = h * w
        text_length = hidden.shape[1] - original_size
        size = original_size
        stages = dict(method.schedule or ((method.cut, method.retention),))
        cache = PilotCache(self.lm.config)
        rotary = self.lm.rotary_emb(hidden, positions)
        packets = None
        importance, bias = None, None
        l0_score, head_weights = None, None
        lengths, layer_biases, events = [], [], []
        for index, layer in enumerate(self.lm.layers):
            if index == 0 and method.l0_mode is not None:
                queries = query_slice if method.query_mode == "hawk_slice" else clean_queries
                l0_score, head_weights = l0_importance(
                    layer, hidden, queries, slice(start, start + original_size), h, w, method.l0_mode)
                importance = l0_score
            if index in stages:
                if measure:
                    events.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
                    events[-1][0].record()
                stop = start + size
                budget = (stages[index] * original_size + 99) // 100
                packets = self.merge_packets(
                    hidden[0, start:stop], positions[:, 0, start:stop], h, w,
                    budget, importance, method.gamma, method.beta,
                    source_raster=None if packets is None else packets.raster_ids,
                    source_masses=None if packets is None else packets.masses,
                    signed_attention=method.l0_mode is not None, uniform_pool=method.uniform_pool,
                    mass_power=method.mass_power if method.mass else 0,
                )
                if measure:
                    events[-1][1].record()
                hidden = torch.cat((hidden[:, :start], packets.hidden[None], hidden[:, stop:]), dim=1)
                positions = torch.cat((positions[:, :, :start], packets.positions[:, None], positions[:, :, stop:]), dim=2)
                rotary = self.lm.rotary_emb(hidden, positions)
                if method.l0_mode is None or method.gamma < 1:
                    bias = hidden.new_zeros(text_length + budget, dtype=torch.float32)
                    if method.mass:
                        bias[start:start + budget] = (packets.log_mass if packets.log_mass is not None
                                                     else effective_log_mass(packets.masses, None, 0))
                size = budget
            if index + 1 in stages:
                queries = (slice(-1, None) if method.query_mode == "trigger_only"
                           else clean_queries + size - original_size)
                importance = prompt_attention(
                    layer, hidden, rotary, queries, slice(start, start + size),
                    focus=method.query_mode == "clean_q_trigger_focus", bias=bias,
                )
                if l0_score is not None:
                    importance = (F.normalize(l0_score, dim=0) + F.normalize(importance, dim=0)) * 0.5
            lengths.append(text_length + size)
            layer_biases.append(bias)
            hidden = self.run_layer(index, hidden, rotary, cache, None, bias)
        cache_lengths = [cache.get_seq_length(i) for i in range(len(lengths))]
        assert cache_lengths == lengths
        return Prefill(self.logits(hidden), cache, positions, bias, lengths, cache_lengths,
                       None, layer_biases, tuple(events), head_weights, packets.masses)

    def decode(self, token, prefill, step, method):
        hidden = self.lm.embed_tokens(token.reshape(1, 1))
        pos = prefill.positions[:, :, -1:] + 1 + step
        rotary = self.lm.rotary_emb(hidden, pos)
        if prefill.layer_biases is not None:
            unique_biases = {id(base): base for base in prefill.layer_biases if base is not None}
            extended = {key: torch.cat((base, base.new_zeros(step + 1)))
                        for key, base in unique_biases.items()}
            for index, base in enumerate(prefill.layer_biases):
                hidden = self.run_layer(index, hidden, rotary, prefill.cache, None, extended.get(id(base)))
            return self.logits(hidden)
        mask, bias = None, None
        if prefill.bias is not None:
            bias = torch.cat((prefill.bias, prefill.bias.new_zeros(step + 1)))
            if not self.exact_bias:
                mask = biased_mask(bias, hidden.dtype, prefill=False)
        for index in range(len(self.lm.layers)):
            hidden = self.run_layer(index, hidden, rotary, prefill.cache,
                                    mask if index >= method.cut else None,
                                    bias if self.exact_bias and index >= method.cut else None)
        return self.logits(hidden)
