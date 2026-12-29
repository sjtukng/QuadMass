"""Matched-budget token selectors, ported at the original pruning boundaries."""

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# HAWK public release coefficients, normalized in hawk_scores.
HAWK_HEADS = (
    .0875, .3000, .0480, .0321, .0104, .0102, .0336, .0460, .0540, .0472,
    .0234, .0537, .0109, .0573, .0276, .0403, .0429, .0352, .0162, .0519,
    .0553, .0266, .0222, .0480, .0337, .0250, .0000, .0224,
)


def topk(scores, budget):
    return scores.topk(budget, sorted=False).indices.sort().values


def hawk_scores(q, k, scale):
    weights = q.new_tensor(HAWK_HEADS, dtype=torch.float32)
    weights /= weights.sum()
    scores = ((q @ k.transpose(-2, -1)) * scale).mean(2)
    scores = F.normalize(torch.nan_to_num(scores), dim=-1).float()
    return (scores[0] * weights[:, None]).sum(0)


def hawk_indices(q, k, budget, scale):
    return topk(hawk_scores(q, k, scale), budget)


@triton.jit(do_not_specialize=["N", "K"])
def _max_min(distances, seed_scores, output, N,
             K, B: tl.constexpr):
    loc = tl.arange(0, B)
    scores = tl.load(seed_scores + loc, loc < N, other=-float("inf"))
    nearest = tl.full((B,), float("inf"), tl.float32)
    for step in range(K):
        choice = tl.argmax(scores, 0, tie_break_left=True)
        tl.store(output + step, choice)
        row = tl.load(distances + choice * N + loc, loc < N, other=-float("inf"))
        nearest = tl.minimum(nearest, row)
        nearest = tl.where(loc == choice, -float("inf"), nearest)
        scores = nearest


def divprune_indices(visual, budget):
    """Official second-nearest seed, followed by greedy cosine max-min."""
    normal = visual.float()
    normal = F.normalize(normal, dim=-1)
    distances = 1 - normal @ normal.T
    seed = distances.topk(2, dim=0, largest=False).values[1].contiguous()
    indices = torch.empty(budget, device=visual.device, dtype=torch.long)
    _max_min[(1,)](distances, seed, indices, visual.shape[0],
                    budget, triton.next_power_of_2(visual.shape[0]), num_warps=4)
    return indices.sort().values


def _allocate(scores, capacity, budget):
    """Released S2Prune capped largest-remainder allocation."""
    allocated = np.ones(len(capacity), dtype=np.int64)
    remaining = budget - len(capacity)
    while remaining:
        eligible = np.flatnonzero(capacity > allocated)
        weights = scores[eligible].astype(np.float64)
        if weights.sum() <= np.finfo(np.float64).eps:
            weights.fill(1)
        quota = weights / weights.sum() * remaining
        additions = np.minimum(np.floor(quota).astype(np.int64), capacity[eligible] - allocated[eligible])
        allocated[eligible] += additions
        remaining -= int(additions.sum())
        fractions = dict(zip(eligible, quota - np.floor(quota)))
        for index in sorted(eligible, key=lambda i: (-fractions[i], -scores[i], i)):
            if remaining == 0:
                break
            if allocated[index] < capacity[index]:
                allocated[index] += 1
                remaining -= 1
    return allocated


def _s2_cells(y0, y1, x0, x1, budget):
    # Upstream resolves area ties by the current position in the cell list.
    cells = [(y0, y1, x0, x1)]
    while len(cells) < budget:
        def area(cell):
            a, b, c, d = cell
            return (b - a) * (d - c)

        index = max(range(len(cells)), key=lambda i: area(cells[i]))
        a, b, c, d = cells[index]
        if b - a >= d - c:
            m = (a + b) // 2
            cells[index:index + 1] = [(a, m, c, d), (m, b, c, d)]
        else:
            m = (c + d) // 2
            cells[index:index + 1] = [(a, b, c, m), (a, b, m, d)]
    return cells


def s2prune_indices(erc, image, h, w, budget):
    # At 20%, use the nearest released ratio (128/576) and preserve the
    # associated 8:24 coarse-to-token density along each native axis.
    rows, cols = max(1, round(h / 3)), max(1, round(w / 3))
    while rows * cols > budget:
        if rows >= cols:
            rows -= 1
        else:
            cols -= 1
    ye = [round(i * h / rows) for i in range(rows + 1)]
    xe = [round(i * w / cols) for i in range(cols + 1)]
    regions = [(a, b, c, d) for a, b in zip(ye, ye[1:]) for c, d in zip(xe, xe[1:])]
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    pad = np.pad(gray, 1, mode="edge")
    laplacian = pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:] - 4 * gray
    ih, iw = gray.shape
    variance = np.asarray([
        laplacian[round(a * ih / h):round(b * ih / h),
                  round(c * iw / w):round(d * iw / w)].var(dtype=np.float64)
        for a, b, c, d in regions
    ], dtype=np.float32)
    scores = (variance - variance.min()) / max(float(variance.max() - variance.min()), np.finfo(np.float32).eps)
    allocation = _allocate(scores, np.array([(b - a) * (d - c) for a, b, c, d in regions]), budget)
    erc_grid = erc.float().cpu().numpy().reshape(h, w)
    selected = []
    for region, k in zip(regions, allocation):
        for a, b, c, d in _s2_cells(*region, int(k)):
            row, col = divmod(erc_grid[a:b, c:d].argmax(), d - c)
            selected.append((a + row) * w + c + col)
    assert len(set(selected)) == budget
    return torch.tensor(sorted(selected), device=erc.device, dtype=torch.long)
