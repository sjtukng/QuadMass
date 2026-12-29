"""Anchor-protected compression on the original post-merger image lattice."""

from dataclasses import dataclass
from fractions import Fraction
import math

import torch
import triton
import triton.language as tl

from quadmass import effective_log_mass, rectangle_sums, residual_coherence, summed_area, ward_partition
from quadmass_baselines import topk


def focus_attention(head_visual_attention):
    """Reduce per-head visual attention after averaging the selected queries."""
    n = head_visual_attention.shape[-1]
    visual_mass = head_visual_attention.sum(-1, keepdim=True)
    distribution = head_visual_attention / visual_mass.clamp_min(1e-30)
    entropy = -(distribution * distribution.clamp_min(1e-30).log()).sum(-1, keepdim=True)
    sharpness = (1 - entropy / math.log(n)).clamp(0, 1) if n > 1 else 1
    focus = visual_mass * sharpness
    total = focus.sum()
    weighted = (focus * head_visual_attention).sum(0) / total.clamp_min(1e-30)
    return torch.where(total > 1e-7, weighted, head_visual_attention.mean(0))


@triton.jit(do_not_specialize=["N", "W"])
def _representative(rects, occupied, yx, output, groups, N, W,
                    B: tl.constexpr, COHERENCE: tl.constexpr):
    group = tl.program_id(0)
    loc = tl.arange(0, B)
    y, x = loc // W, loc % W
    a, b = tl.load(rects + group * 4), tl.load(rects + group * 4 + 1)
    c, d = tl.load(rects + group * 4 + 2), tl.load(rects + group * 4 + 3)
    cy, cx = tl.load(yx + group * 2), tl.load(yx + group * 2 + 1)
    valid = (tl.load(occupied + loc, loc < N, other=0) > 0) & (y >= a) & (y < b) & (x >= c) & (x < d)
    distance = (y - cy) * (y - cy) + (x - cx) * (x - cx)
    best = tl.argmin(tl.where(valid, distance, 2147483647), 0, tie_break_left=True)
    tl.store(output + group, best)
    if COHERENCE:
        tl.store(groups + loc, group, valid)


@dataclass
class SpatialTokens:
    hidden: torch.Tensor
    positions: torch.Tensor
    masses: torch.Tensor
    raster_ids: torch.Tensor
    anchors: torch.Tensor
    rectangles: torch.Tensor
    log_mass: torch.Tensor | None = None


def merge_ap(visual, positions, h, w, budget, attention, gamma, beta=0.5,
             source_raster=None, source_masses=None, *, signed_attention=False,
             uniform_pool=False, mass_power=0, partitioner=ward_partition):
    """Keep anchors exact and split only occupied residual cells.

    In a second stage the original lattice carries one representative per
    packet. Packet masses retain their original-token multiplicity.
    """
    if mass_power and source_raster is not None:
        raise ValueError("Coherence requires the original residual hidden states")
    n = h * w
    loc = torch.arange(n, device=visual.device)
    raster = loc if source_raster is None else source_raster
    masses = torch.ones_like(raster) if source_masses is None else source_masses
    fraction = Fraction(str(gamma))
    ka = fraction.numerator * budget // fraction.denominator
    kb = budget - ka
    scores = attention
    if source_masses is not None:
        scores = scores.masked_fill(masses != 1, -torch.inf)
    anchors = (topk(scores, ka) if signed_attention
               else scores.argsort(descending=True, stable=True)[:ka])
    anchor_raster = raster[anchors]
    if kb == 0:
        order = anchor_raster.argsort()
        anchors = anchors[order]
        return SpatialTokens(visual[anchors], positions[:, anchors], masses[anchors],
                             raster[anchors], torch.ones_like(anchors, dtype=torch.bool),
                             raster.new_empty((0, 4)))

    anchor_mask = torch.zeros_like(raster, dtype=torch.bool).scatter_(0, anchors, True)
    occupied = torch.zeros_like(loc).scatter_(0, raster, (~anchor_mask).long())
    residual_mass = masses.masked_fill(anchor_mask, 0)
    mass_grid = torch.zeros_like(loc).scatter_(0, raster, residual_mass)
    if signed_attention:
        # Preserve the signed ranking for anchors and give Ward positive weights.
        attention = attention - attention.amin()
    weights = (1 - beta + beta * visual.shape[0] * attention / attention.sum().clamp_min(1e-30))
    active_weights = weights * residual_mass
    weight_grid = attention.new_zeros(n).scatter_(0, raster, active_weights)
    grid_hidden = visual if source_raster is None else visual.new_zeros(n, visual.shape[1]).index_copy_(0, raster, visual)
    counts = summed_area(occupied[:, None], h, w).to(torch.int32)
    rects, features, weight_table, center = partitioner(grid_hidden, h, w, kb, weight_grid, counts)
    if uniform_pool:
        active_weights = residual_mass.float()
        weight_grid = active_weights.new_zeros(n).scatter_(0, raster, active_weights)
        weight_table = summed_area(weight_grid[:, None], h, w)
        # Center the unweighted pool on a residual mean independent of Ward weights.
        center = (grid_hidden.float() * weight_grid[:, None]).sum(0) / weight_grid.sum()
        features = summed_area((grid_hidden.float() - center) * weight_grid[:, None], h, w)
    block_mass = rectangle_sums(summed_area(mass_grid[:, None], h, w), rects).flatten()
    totals = rectangle_sums(weight_table, rects)
    hidden = (rectangle_sums(features, rects) / totals + center).to(visual.dtype)

    offset = positions[:, :1]
    coord = (positions - offset).T.float()
    weighted_coord = coord.new_zeros(n, 3).index_copy_(0, raster, coord * active_weights[:, None])
    block_pos = (rectangle_sums(summed_area(weighted_coord, h, w), rects) / totals).round().long().T + offset
    origin_yx = positions[1:, :1] - torch.stack((raster[:1] // w, raster[:1] % w))
    if source_raster is not None:
        # Progressive representatives can be displaced by prior anchors.
        # Carry only occupied source cells, using their lattice centroids.
        lattice = torch.stack((raster // w, raster % w), dim=1).float()
        coord_grid = lattice.new_zeros(n, 2).index_copy_(0, raster, lattice * active_weights[:, None])
        yx = (rectangle_sums(summed_area(coord_grid, h, w), rects) / totals).round().to(torch.int32)
    else:
        yx = (block_pos[1:] - origin_yx).T.contiguous().to(torch.int32)
    reps = torch.empty(kb, dtype=torch.long, device=visual.device)
    groups = torch.full_like(loc, kb) if mass_power else None
    _representative[(kb,)](rects, occupied, yx, reps, groups, n, w,
                           triton.next_power_of_2(n), bool(mass_power))
    source_indices = torch.empty_like(loc).scatter_(0, raster, torch.arange(raster.numel(), device=visual.device))
    rep_source = source_indices[reps]
    singleton = rectangle_sums(counts, rects).flatten() == 1
    hidden = torch.where(singleton[:, None], visual[rep_source], hidden)
    block_pos = torch.where(singleton[None, :], positions[:, rep_source], block_pos)

    pos = torch.cat((positions[:, anchors], block_pos), dim=1)
    raster_ids = torch.cat((anchor_raster, reps))
    order = (pos[1] * w + pos[2]).argsort(stable=True)
    log_mass = None
    if mass_power:
        coherence = residual_coherence(visual, groups, reps, block_mass)
        log_mass = torch.cat((coherence.new_zeros(ka), effective_log_mass(
            block_mass, coherence, mass_power)))[order]
    return SpatialTokens(torch.cat((visual[anchors], hidden))[order], pos[:, order],
                         torch.cat((masses[anchors], block_mass))[order], raster_ids[order],
                         order < ka, rects, log_mass)
