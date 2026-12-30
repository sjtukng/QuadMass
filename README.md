# QuadMass: Anchor-Protected Mass-Preserving Spatial KV Compression for Dynamic-Resolution Vision-Language Models

Official PyTorch / Triton implementation of **QuadMass**, a **training-free** and **calibration-free** visual token and KV-cache compression method for dynamic-resolution vision-language models (Qwen2.5-VL and Qwen3-VL).

<p align="center">
  <img src="assets/overview.png" width="100%" alt="QuadMass Architecture Overview"/>
</p>

## Overview

Dynamic-resolution VLMs allocate hundreds to thousands of post-merger visual tokens per image on an adaptive $H \times W$ lattice with multimodal rotary positions (M-RoPE). Hard visual token pruning discards contextual background evidence and its contribution to softmax normalization, whereas forcing coarse residual grouping on dense text pages can displace fine-print glyphs.

**QuadMass** compresses the physical visual sequence **before the first decoder block (Layer 0)** in four steps:
1. **Calibration-Free Layer-0 Scoring**: Computes pre-RoPE $Q_0 K_0^\top$ relevance over clean question + assistant trigger tokens, $\ell_2$-normalizes per head, and averages uniformly across all query heads—requiring **no offline head-importance calibration** and transferring zero-shot across head counts (e.g., 28-head 7B and 16-head 3B).
2. **Theorem-1-Motivated Coherence-Contrast Gate**: Computes online 4-neighbor cosine coherence $\bar{c}_{\text{adj}}$ on post-merger visual states and Layer-0 relevance contrast $\mathrm{CV}_S = \mathrm{std}(a)/(\mathrm{mean}(a)+\varepsilon)$, forming $\eta = \bar{c}_{\text{adj}}\mathrm{CV}_S$ with a single universal threshold $\tau = 0.18$ shared across all benchmarks, budgets, and scales:
   - When $\eta \ge 0.18$: activates **Bounded Masked Triton 2D SAT Ward Bisection** ($K_b = \min(\lfloor 0.2K \rfloor, 24, K-1)$) on non-anchor cells while protecting the top-$K_a = K - K_b$ cells as exact $1\times 1$ anchors.
   - When $\eta < 0.18$: sets $K_b = 0$, devoting all $K$ slots to exact singletons and routing directly to the **native SDPA fast path** with zero bias (eliminating both partition search and FlexAttention decode overhead on dense text/document pages).
3. **Packet Assembly & M-RoPE Recomputation**: Emits untouched exact anchors ($m=1$) and unweighted residual centroids $\bar{h}_{G'}$ with rounded mean M-RoPE positions $\bar{p}_{G'}$ and exact multiplicities $m = |G'|$, sorted stably before Layer 0.
4. **Mass-Preserving FlexAttention / Native SDPA (All $L$ Layers)**: Injects $b_G = \log |G'|$ in FP32 via compiled PyTorch `flex_attention` whenever $K_b > 0$ (or runs native SDPA when $K_b = 0$) while physically shortening K and V cache tensors across every decoder layer.

---

## Main Results (All 12,849 Official Questions on Both 7B & 3B)

### 1. Qwen2.5-VL-7B Full Official Benchmarks (12,849 Questions, Batch-1 RTX 4090)

| Keep | Method | Offline Calib. | ChartQA (2,500) | ChartQA Human | TextVQA (5,000) | DocVQA (5,349) | 3-Bench Macro | TextVQA p50 TTFT | DocVQA p50 TTFT |
|:---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | Full | -- | 85.84 | 77.04 | 83.55 | 94.77 | 88.05 | 202.09 ms | 422.88 ms |
| 20% | HAWK *(offline)* | Yes | 69.80 | 51.44 | <u>81.22</u> | 84.03 | 78.35 | 125.77 ms | 278.92 ms |
| 20% | FastV | No | 66.96 | 50.00 | 80.59 | 66.83 | 71.46 | 131.01 ms | 282.72 ms |
| 20% | DivPrune | No | 60.76 | 45.36 | 74.30 | 73.63 | 69.57 | 125.79 ms | **272.07 ms** |
| 20% | S²Prune | No | 64.48 | 50.00 | 75.30 | 76.71 | 72.16 | 128.88 ms | 293.68 ms |
| 20% | **QuadMass** | **No** | **71.04** | **54.72** | **81.06** | **84.34** | **78.81** | **125.61 ms** | 282.97 ms |
| 10% | HAWK *(offline)* | Yes | <u>54.84</u> | <u>38.32</u> | 76.37 | 64.63 | <u>65.28</u> | 120.52 ms | <u>255.81 ms</u> |
| 10% | FastV | No | 47.04 | 32.16 | 73.57 | 38.19 | 52.94 | 125.88 ms | 268.25 ms |
| 10% | DivPrune | No | 42.56 | 32.88 | 62.62 | 54.86 | 53.35 | 120.40 ms | **256.08 ms** |
| 10% | S²Prune | No | 50.60 | 36.16 | 64.34 | 52.29 | 55.74 | 123.46 ms | 274.25 ms |
| 10% | **QuadMass** | **No** | **52.80** | **37.92** | **76.40** | **65.26** | **64.82** | **120.15 ms** | 260.77 ms |

*Multi-benchmark 20% budget/gate progression (12,849 questions): `Anchors only (K_b=0)` 78.24% → `Moran (unbounded)` 78.37% → `Ungated (cap 24)` 78.72% → **`QuadMass (η ≥ 0.18)` 78.81%** (surpassing offline HAWK 78.35%). Across all 6 cells combined, calibration-free QuadMass matches offline HAWK (71.82% vs. 71.82%).*

### 2. Qwen2.5-VL-3B Zero-Calibration Transfer (All 12,849 Official Questions, 36 Layers, 16 Heads)

| Keep | Method | ChartQA (2,500) | TextVQA (5,000) | DocVQA (5,349) | 3-Bench Macro | TextVQA Decode | DocVQA Decode |
|:---:|---|---:|---:|---:|---:|---:|---:|
| 100% | Full | 83.68 | 79.59 | 93.00 | 85.42 | 10.12 ms/tok | 10.22 ms/tok |
| 20% | FastV | 58.44 | 75.22 | 60.84 | 64.83 | 9.99 ms/tok | 10.02 ms/tok |
| 20% | DivPrune | 57.96 | 67.47 | 62.48 | 62.64 | 9.99 ms/tok | 10.02 ms/tok |
| 20% | S²Prune | 51.20 | 46.09 | 51.48 | 49.59 | 10.01 ms/tok | 10.01 ms/tok |
| 20% | Ours *(K_b=0, Top-K control)* | 65.56 | <u>76.09</u> | <u>71.68</u> | 71.11 | 10.00 ms/tok | 10.01 ms/tok |
| 20% | **QuadMass** | **67.20** | **76.01** | **71.58** | **71.60** | **10.10 ms/tok** | **10.24 ms/tok** |
| 10% | FastV | 28.96 | 68.38 | 35.48 | 44.27 | 9.99 ms/tok | 9.99 ms/tok |
| 10% | DivPrune | **43.28** | 57.62 | 45.52 | 48.81 | 9.98 ms/tok | 10.00 ms/tok |
| 10% | S²Prune | 35.88 | 20.63 | 25.78 | 27.43 | 10.01 ms/tok | 10.00 ms/tok |
| 10% | Ours *(K_b=0, Top-K control)* | 38.80 | <u>69.41</u> | <u>47.87</u> | 52.03 | 9.98 ms/tok | 10.00 ms/tok |
| 10% | **QuadMass** | 41.56 | **69.14** | **47.75** | **52.82** | **10.09 ms/tok** | **10.24 ms/tok** |

### 3. Qwen3-VL-8B-Instruct Cross-Generation Transfer (All 12,849 Official Questions, Post-DeepStack `cut=3`, 20%)

Evaluates zero-calibration transfer to next-generation Qwen3-VL-8B-Instruct (36L, 32Q/8KV, QK-Norm, interleaved M-RoPE, DeepStack `[8, 16, 24]`). Because DeepStack injects features after decoder layers 0–2, compression moves to `cut=3` (33/36 = 91.7% layers compressed; physical K/V lengths verified on all 36 layers).

| Keep | Method | ChartQA (2,500) | TextVQA (5,000) | DocVQA (5,349) | 3-Bench Macro | ChartQA p50 TTFT | TextVQA p50 TTFT | DocVQA p50 TTFT |
|:---:|---|---:|---:|---:|---:|---:|---:|---:|
| 100% | Full | 85.28 | 82.07 | 94.99 | 87.45 | 84.94 ms | 144.48 ms | 317.53 ms |
| 20% | FastV | 51.04 | 73.88 | 62.56 | 62.49 | 58.79 ms | 87.24 ms | **199.81 ms** |
| 20% | DivPrune | **55.40** | 73.23 | **67.92** | **65.52** | **58.66 ms** | **87.19 ms** | 200.23 ms |
| 20% | S²Prune | 52.24 | 56.66 | 59.89 | 56.26 | 58.95 ms | 87.40 ms | 201.89 ms |
| 20% | Ours *(K_b=0, L3-TopK)* | 51.68 | <u>75.43</u> | 64.49 | 63.87 | 58.79 ms | 87.23 ms | 199.84 ms |
| 20% | **QuadMass** | 51.96 | **74.19** | 66.00 | 64.05 | 66.57 ms | 88.29 ms | 201.93 ms |

*Notes: (i) DocVQA 32-q boundary probe climbs monotonically from `cut=0` (41.14%) → `cut=1` (48.26%) → `cut=2` (58.46%) → `cut=3` (58.66%); (ii) post-RoPE scoring outperforms pre-RoPE at `cut=3` (256-q macro 65.15% vs. 62.36%), though heavy-tailed post-softmax scores (`CV_S = 2.30–3.40`) saturate the unchanged `τ = 0.18` gate at 100%, hurting TextVQA vs. `K_b=0` (−1.24 pp), whereas pre-RoPE logits retain domain selectivity (`66.0% / 45.3% / 18.4%`); (iii) coarser 32×32 px/token patching leaves only 439.56 mean ChartQA tokens (~88 at 20%), favoring query-agnostic DivPrune on ChartQA.*

---

## Repository Structure

```text
QuadMass/
├── assets/
│   └── overview.png                    # QuadMass 4-stage gated architecture schematic
├── src/
│   ├── quadmass.py                     # Triton 2D SAT Ward partition & FlexAttention log-mass mask
│   ├── quadmass_ap.py                  # Anchor-protected bounded residual compression
│   ├── quadmass_baselines.py           # Matched FastV, DivPrune, S2Prune, HAWK, Top-K selectors
│   ├── quadmass_qwen.py                # Qwen2.5-VL pre-decoder integration & KV-cache verification
│   ├── quadmass_gated.py               # Online coherence-contrast gate (eta >= 0.18) & GatedPilot
│   ├── quadmass_qwen3.py               # Qwen3-VL (DeepStack + QK-Norm + interleaved M-RoPE) integration
│   └── main_7b_vqa_normalization.py    # Official ChartQA / TextVQA / DocVQA scoring utilities
├── scripts/
│   ├── stage_main_7b.py                # Build pinned official benchmark manifests
│   ├── run_main_7b.py                  # Official 7B baseline evaluation runner
│   ├── report_main_7b.py               # Paired cluster-bootstrap summary for baselines
│   ├── run_stage_5b1.py                # Ungated cap-24 7B + ChartQA component ablations
│   ├── diag_stage_5b1.py               # Baseline mechanistic probe
│   ├── report_stage_5b1.py             # Stage 5B-1 paired bootstrap report generator
│   ├── run_stage_5b2.py                # 7B 50% Pareto & Qwen2.5-VL-3B ChartQA/TextVQA baselines
│   ├── report_stage_5b2.py             # Stage 5B-2 report generator
│   ├── run_stage_5e.py                 # Primary Gated QuadMass (eta >= 0.18) 7B + 3B + 50% Pareto
│   ├── diag_stage_5e.py                # Gated Theorem-1 FP64 bound & 128-image mass-drift probe
│   ├── report_stage_5e.py              # Stage 5E paired cluster-bootstrap report generator
│   ├── run_stage_5f.py                 # 7B full-split Anchors-only ablation & 3B DocVQA 11-cell transfer
│   ├── report_stage_5f.py              # Full 7B + 3B three-benchmark paired bootstrap report generator
│   ├── run_stage_5g_qwen3.py           # Qwen3-VL-8B Post-DeepStack (cut=3) 12,849-question evaluation
│   ├── report_stage_5g_qwen3.py        # Qwen3-VL-8B paired cluster-bootstrap verifier & report generator
│   ├── test_quadmass_qwen3.py          # Qwen3-VL DeepStack pooling, parity & memory verification test
│   ├── quadmass_chartqa.py             # ChartQA dataset adapter
│   ├── quadmass_docvqa.py              # DocVQA dataset adapter
│   ├── quadmass_run.py                 # Shared synchronized batch-1 benchmark harness
│   ├── quadmass_profile.py             # Triton partition & attention micro-benchmark
│   └── test_quadmass*.py               # Exactness, log-mass equivalence & KV-length unit tests
├── requirements.txt
└── LICENSE
```

---

## Installation

QuadMass requires Python 3.10+, PyTorch with `flex_attention` (PyTorch 2.5+ / CUDA 12+), Triton, and Transformers with Qwen2.5-VL support:

```bash
pip install -r requirements.txt
```

Set the dataset root directory before staging or running official benchmarks:

```bash
export QUADMASS_DATA_DIR=/path/to/datasets
```

Expected layout under `$QUADMASS_DATA_DIR`:
- `ChartQA/` (HuggingFace `HuggingFaceM4/ChartQA` test split parquet)
- `TextVQA/` (HuggingFace `lmms-lab/textvqa` validation split)
- `DocVQA/` (HuggingFace `lmms-lab/DocVQA` validation split)

---

## Quick Verification & Reproduction

### 1. Run Unit Tests (Identical-Group Exactness, Triton Ward Equivalence, Physical KV Lengths)

```bash
PYTHONPATH=src python scripts/test_quadmass.py
PYTHONPATH=src python scripts/test_quadmass_v4.py
```

### 2. Stage Official Benchmark Manifests

```bash
PYTHONPATH=src python scripts/stage_main_7b.py
```

### 3. Run Official 7B & 3B Benchmarks, Ablations, and Mechanistic Diagnostics

```bash
# 1) Matched 7B baselines (Full, FastV, DivPrune, S2Prune, HAWK)
PYTHONPATH=src:scripts python scripts/run_main_7b.py --shard 0 --num-shards 1 --gpu 0
PYTHONPATH=src:scripts python scripts/report_main_7b.py

# 2) Ungated cap-24 reference & ChartQA component ablations + 50% / 3B baselines
PYTHONPATH=src:scripts python scripts/run_stage_5b1.py --block all --shard 0 --num-shards 1 --gpu 0
PYTHONPATH=src:scripts python scripts/run_stage_5b2.py --block all --shard 0 --num-shards 1 --gpu 0

# 3) Primary Coherence-Contrast Gated QuadMass (eta >= 0.18): 7B + 3B + ablations + 50% Pareto
PYTHONPATH=src:scripts python scripts/run_stage_5e.py all
PYTHONPATH=src:scripts python scripts/diag_stage_5e.py
PYTHONPATH=src:scripts python scripts/report_stage_5e.py

# 4) Full 3-benchmark 7B Anchors-only ablation & 3B DocVQA (5,349 questions, all 11 cells)
PYTHONPATH=src:scripts python scripts/run_stage_5f.py --part all
PYTHONPATH=src:scripts python scripts/report_stage_5f.py

# 5) Qwen3-VL-8B-Instruct Post-DeepStack (cut=3, 12,849 questions, 20%)
export QWEN3_MODEL_DIR=/path/to/Qwen3-VL-8B-Instruct
PYTHONPATH=src:scripts python scripts/test_quadmass_qwen3.py
PYTHONPATH=src:scripts python scripts/run_stage_5g_qwen3.py --shard 0 --gpu 0
PYTHONPATH=src:scripts python scripts/report_stage_5g_qwen3.py
```

---

## Citation

If you find QuadMass useful in your research, please consider citing:

```bibtex
@inproceedings{quadmass2027,
  title     = {QuadMass: Anchor-Protected Mass-Preserving Spatial KV Compression for Dynamic-Resolution Vision-Language Models},
  booktitle = {Proc. IEEE International Conference on Multimedia and Expo (ICME)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
