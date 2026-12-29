"""Spatial Ward partition and mass-preserving visual token replacement."""

import heapq

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rect_norm(gram, a, b, c, d, N):
    diag = (tl.load(gram + a * N + a) + tl.load(gram + b * N + b)
            + tl.load(gram + c * N + c) + tl.load(gram + d * N + d))
    cross = (tl.load(gram + a * N + d) + tl.load(gram + b * N + c)
             - tl.load(gram + a * N + b) - tl.load(gram + a * N + c)
             - tl.load(gram + d * N + b) - tl.load(gram + d * N + c))
    return diag + 2.0 * cross


@triton.jit
def _best_split(gram, weights, counts, y0, y1, x0, x1,
                H, W, SPAN, C: tl.constexpr, MASKED: tl.constexpr):
    N = (H + 1) * (W + 1)
    S = W + 1
    lane = tl.arange(0, C)
    horizontal = lane < SPAN
    py = tl.minimum(y0 + 1 + lane, y1)
    px = tl.minimum(x0 + 1 + lane - SPAN, x1)
    px = tl.maximum(px, x0)
    a = y0 * S + x0
    b = y0 * S + x1
    c = y1 * S + x0
    d = y1 * S + x1
    lb = tl.where(horizontal, b, y0 * S + px)
    lc = tl.where(horizontal, py * S + x0, c)
    ld = tl.where(horizontal, py * S + x1, y1 * S + px)
    ra = tl.where(horizontal, lc, lb)
    rb = tl.where(horizontal, ld, b)
    rc = tl.where(horizontal, c, ld)
    wl = tl.load(weights + a) + tl.load(weights + ld) - tl.load(weights + lb) - tl.load(weights + lc)
    wr = tl.load(weights + ra) + tl.load(weights + d) - tl.load(weights + rb) - tl.load(weights + rc)
    left = _rect_norm(gram, a, lb, lc, ld, N)
    right = _rect_norm(gram, ra, rb, rc, d, N)
    parent = _rect_norm(gram, a, b, c, d, N)
    gain = left / tl.maximum(wl, 1e-7) + right / tl.maximum(wr, 1e-7) - parent / tl.maximum(wl + wr, 1e-7)
    valid = tl.where(horizontal, py < y1, (px < x1) & (px > x0))
    if MASKED:
        cl = tl.load(counts + a) + tl.load(counts + ld) - tl.load(counts + lb) - tl.load(counts + lc)
        cr = tl.load(counts + ra) + tl.load(counts + d) - tl.load(counts + rb) - tl.load(counts + rc)
        valid = valid & (cl >= 1) & (cr >= 1)
    gain = tl.where(valid, tl.maximum(gain, 0.0), -1.0)
    return tl.max(gain, 0), tl.argmax(gain, 0, tie_break_left=True)


@triton.jit(do_not_specialize=["H", "W", "K", "SPAN"])
def _ward(gram, weights, counts, output, H, W,
          K, B: tl.constexpr, SPAN, C: tl.constexpr, MASKED: tl.constexpr):
    leaf = tl.arange(0, B)
    score, split = _best_split(gram, weights, counts, 0, H, 0, W, H, W, SPAN, C, MASKED)
    scores = tl.where(leaf == 0, score, -2.0)
    splits = tl.where(leaf == 0, split, 0)
    ys = tl.full((B,), 0, tl.int32)
    ye = tl.full((B,), H, tl.int32)
    xs = tl.full((B,), 0, tl.int32)
    xe = tl.full((B,), W, tl.int32)
    for new_leaf in range(1, K):
        best = tl.argmax(scores, 0, tie_break_left=True)
        old = leaf == best
        new = leaf == new_leaf
        y0 = tl.sum(tl.where(old, ys, 0), 0)
        y1 = tl.sum(tl.where(old, ye, 0), 0)
        x0 = tl.sum(tl.where(old, xs, 0), 0)
        x1 = tl.sum(tl.where(old, xe, 0), 0)
        cut = tl.sum(tl.where(old, splits, 0), 0)
        ycut = y0 + 1 + cut
        xcut = x0 + 1 + cut - SPAN
        horizontal = cut < SPAN
        ly = tl.where(horizontal, ycut, y1)
        lx = tl.where(horizontal, x1, xcut)
        ry = tl.where(horizontal, ycut, y0)
        rx = tl.where(horizontal, x0, xcut)
        left_score, left_next = _best_split(gram, weights, counts, y0, ly, x0, lx, H, W, SPAN, C, MASKED)
        right_score, right_next = _best_split(gram, weights, counts, ry, y1, rx, x1, H, W, SPAN, C, MASKED)
        scores = tl.where(old, left_score, tl.where(new, right_score, scores))
        splits = tl.where(old, left_next, tl.where(new, right_next, splits))
        ys = tl.where(new, ry, ys)
        ye = tl.where(old, ly, tl.where(new, y1, ye))
        xs = tl.where(new, rx, xs)
        xe = tl.where(old, lx, tl.where(new, x1, xe))
    tl.store(output + leaf * 4, ys, leaf < K)
    tl.store(output + leaf * 4 + 1, ye, leaf < K)
    tl.store(output + leaf * 4 + 2, xs, leaf < K)
    tl.store(output + leaf * 4 + 3, xe, leaf < K)


def summed_area(values, h, w):
    grid = values.reshape(h, w, -1)
    return F.pad(grid.cumsum(0).cumsum(1), (0, 0, 1, 0, 1, 0))


def rectangle_sums(table, rectangles):
    y0, y1, x0, x1 = rectangles.unbind(1)
    return table[y1, x1] + table[y0, x0] - table[y1, x0] - table[y0, x1]


def residual_coherence(hidden, groups, representatives, masses):
    """Resultant lengths of unit hidden directions for disjoint residual groups."""
    hidden = hidden.float()
    norms = hidden.norm(dim=-1, keepdim=True)
    unit = hidden / norms.masked_fill(norms == 0, 1)
    # Extend the direction of a zero embedding with a fixed unit vector.
    unit[:, :1] += (norms == 0)
    reference = F.pad(unit[representatives], (0, 0, 0, 1))
    # Accumulate relative to a member of each group so repeated directions
    # have exactly zero deviation. The last bucket contains excluded anchors.
    deviations = torch.zeros_like(reference).index_add_(0, groups, unit - reference[groups])
    delta = deviations[:-1] / masses[:, None]
    squared_norm = 1 + (delta * (2 * reference[:-1] + delta)).sum(-1)
    return squared_norm.clamp(0, 1).sqrt()


def effective_log_mass(masses, coherence, power):
    exact = masses.float().log()
    if power == 0:
        return exact
    calibrated = torch.log1p(coherence.pow(power) * (masses.float() - 1))
    return torch.where(coherence == 1, exact, calibrated)


def ward_partition(visual, h, w, budget, weights, counts=None):
    # Centering reduces cancellation in Gram differences. Common rescaling of
    # weights leaves the greedy order and centroids invariant.
    visual_fp32 = visual.float()
    center = (visual_fp32.mean(0) if counts is None else
              (visual_fp32 * weights[:, None]).sum(0) / weights.sum())
    features = summed_area((visual_fp32 - center) * weights[:, None], h, w)
    weight_table = summed_area(weights[:, None], h, w)
    corners = features.flatten(0, 1)
    gram = corners @ corners.T
    rectangles = torch.empty((budget, 4), device=visual.device, dtype=torch.int32)
    span = max(h, w)
    _ward[(1,)](gram, weight_table, counts, rectangles, h, w, budget,
                triton.next_power_of_2(budget), span, triton.next_power_of_2(2 * span),
                counts is not None, num_warps=4)
    return rectangles.long(), features, weight_table, center


def uniform_rectangles(h, w, budget):
    """Split the largest remaining cell at its midpoint until the exact budget."""
    queue = [(-h * w, 0, h, 0, w)]
    while len(queue) < budget:
        _, y0, y1, x0, x1 = heapq.heappop(queue)
        if y1 - y0 >= x1 - x0:
            mid = (y0 + y1) // 2
            children = [(y0, mid, x0, x1), (mid, y1, x0, x1)]
        else:
            mid = (x0 + x1) // 2
            children = [(y0, y1, x0, mid), (y0, y1, mid, x1)]
        for a, b, c, d in children:
            heapq.heappush(queue, (-(b - a) * (d - c), a, b, c, d))
    return [item[1:] for item in queue]


def merge_visual(visual, positions, h, w, budget, attention=None, beta=0.0,
                 uniform=False, last_raster=False):
    """Return merged states, original-frame position IDs, masses and rectangles."""
    weights = torch.ones(h * w, device=visual.device, dtype=torch.float32)
    if beta:
        weights = (1 - beta) * weights + beta * (h * w) * attention / attention.sum()
    if uniform:
        rects = torch.tensor(uniform_rectangles(h, w, budget), device=visual.device)
        features = summed_area(visual.float(), h, w)
        weight_table = summed_area(weights[:, None], h, w)
        center = 0
    else:
        rects, features, weight_table, center = ward_partition(visual, h, w, budget, weights)
    last = (rects[:, 1] - 1) * w + rects[:, 3] - 1
    order = last.argsort()
    rects, last = rects[order], last[order]
    y0, y1, x0, x1 = rects.unbind(1)
    mass = (y1 - y0) * (x1 - x0)
    totals = rectangle_sums(weight_table, rects)
    hidden = (rectangle_sums(features, rects) / totals + center).to(visual.dtype)
    hidden = torch.where((mass == 1)[:, None], visual[last], hidden)
    if last_raster:
        pos = positions[:, last]
    else:
        offset = positions[:, :1]
        if beta:
            local = (positions[1:] - offset[1:]).T.float()
            coord = rectangle_sums(summed_area(local * weights[:, None], h, w), rects) / totals
        else:
            coord = torch.stack(((y0 + y1 - 1) / 2, (x0 + x1 - 1) / 2), dim=1)
        pos = torch.cat((offset[:1].expand(1, budget), offset[1:] + coord.T.round().long()))
        pos = torch.where((mass == 1)[None, :], positions[:, last], pos)
    return hidden, pos, mass, rects


def biased_mask(bias, dtype, prefill):
    n = bias.numel()
    padded = (n + 7) // 8 * 8
    row = F.pad(bias.to(dtype), (0, padded - n))
    if not prefill:
        return row[:n].view(1, 1, 1, n)
    index = torch.arange(padded, device=bias.device)
    mask = torch.where(index[None, :] <= index[:n, None], row, -torch.inf)
    return mask[None, None, :, :n]
