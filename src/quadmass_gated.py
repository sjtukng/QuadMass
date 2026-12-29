"""Coherence-Contrast Gated QuadMass (eta = adj_cos * score_cv >= tau) for Qwen2.5-VL."""

from fractions import Fraction
import torch
import torch.nn.functional as F

from quadmass import effective_log_mass
from quadmass_qwen import PilotCache, Prefill, QwenPilot, l0_importance

DEFAULT_GATE_TAU = 0.18


def coherence_contrast_gate(visual, l0_score, h, w, budget, tau=DEFAULT_GATE_TAU, residual_cap=24):
    """Compute online 4-neighbor lattice coherence and Layer-0 relevance contrast.

    Returns a dictionary containing `adj_cos`, `score_cv`, `eta`, `ka`, `kb`, and `active`.
    When `eta < tau`, `kb = 0` routes all `K` retained slots to exact anchors on native SDPA.
    """
    v_norm = F.normalize(visual.float(), dim=-1).view(h, w, -1)
    h_cos = (v_norm[:, :-1] * v_norm[:, 1:]).sum(dim=-1).reshape(-1) if w > 1 else visual.new_ones(1)
    v_cos = (v_norm[:-1, :] * v_norm[1:, :]).sum(dim=-1).reshape(-1) if h > 1 else visual.new_ones(1)
    adj_cos = float(torch.cat((h_cos, v_cos)).mean().item())

    shifted = l0_score.float() - l0_score.float().amin()
    score_cv = float((shifted.std() / (shifted.mean() + 1e-8)).item())
    eta = adj_cos * score_cv

    kb_max = min(budget // 5, residual_cap, max(0, budget - 1))
    kb = kb_max if eta >= tau else 0
    return {
        "adj_cos": adj_cos,
        "score_cv": score_cv,
        "eta": eta,
        "kb_max": kb_max,
        "kb": kb,
        "ka": budget - kb,
        "active": kb > 0,
    }


class GatedPilot(QwenPilot):
    """QwenPilot with the online Layer-0 coherence-contrast adaptive Kb gate."""

    def __init__(self, model, exact_bias=True, gate_tau=DEFAULT_GATE_TAU, residual_cap=24):
        super().__init__(model, exact_bias=exact_bias)
        self.gate_tau = gate_tau
        self.residual_cap = residual_cap
        self.capture_partition = False
        self.last_partition = None
        self.last_gate = None

    def prefill_ap(self, hidden, positions, start, h, w, query_slice, clean_queries, method, measure):
        assert self.exact_bias
        original_size = h * w
        text_length = hidden.shape[1] - original_size
        cache = PilotCache(self.lm.config)
        rotary = self.lm.rotary_emb(hidden, positions)
        lengths, layer_biases, events = [], [], []
        l0_score, head_weights = None, None
        packets = None
        bias = None
        size = original_size

        for index, layer in enumerate(self.lm.layers):
            if index == 0:
                queries = query_slice if method.query_mode == "hawk_slice" else clean_queries
                l0_score, head_weights = l0_importance(
                    layer, hidden, queries, slice(start, start + original_size), h, w, method.l0_mode
                )
                if measure:
                    events.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
                    events[-1][0].record()

                stop = start + size
                budget = (method.retention * original_size + 99) // 100
                visual = hidden[0, start:stop]

                gate = coherence_contrast_gate(
                    visual, l0_score, h, w, budget, tau=self.gate_tau, residual_cap=self.residual_cap
                )
                self.last_gate = gate
                kb = gate["kb"]
                gamma = Fraction(budget - kb, budget)

                packets = self.merge_packets(
                    visual, positions[:, 0, start:stop], h, w,
                    budget, l0_score, gamma, method.beta,
                    source_raster=None, source_masses=None,
                    signed_attention=True, uniform_pool=method.uniform_pool,
                    mass_power=0,
                )
                if self.capture_partition:
                    self.last_partition = (visual, h, w, packets)

                if measure:
                    events[-1][1].record()

                hidden = torch.cat((hidden[:, :start], packets.hidden[None], hidden[:, stop:]), dim=1)
                positions = torch.cat((positions[:, :, :start], packets.positions[:, None], positions[:, :, stop:]), dim=2)
                rotary = self.lm.rotary_emb(hidden, positions)

                # Native SDPA fast path whenever kb == 0 or mass bias is disabled.
                if kb > 0 and method.mass:
                    bias = hidden.new_zeros(text_length + budget, dtype=torch.float32)
                    bias[start:start + budget] = effective_log_mass(packets.masses, None, 0)
                else:
                    bias = None
                size = budget

            lengths.append(text_length + size)
            layer_biases.append(bias)
            hidden = self.run_layer(index, hidden, rotary, cache, None, bias)

        cache_lengths = [cache.get_seq_length(i) for i in range(len(lengths))]
        assert cache_lengths == lengths
        return Prefill(
            self.logits(hidden), cache, positions, bias, lengths, cache_lengths,
            None, layer_biases, tuple(events), head_weights, packets.masses,
        )
