# QuadMass: Anchor-Protected Mass-Preserving Spatial KV Compression for Dynamic-Resolution Vision-Language Models

Official PyTorch / Triton implementation of **QuadMass**, a **training-free** and **calibration-free** visual token and KV-cache compression method for dynamic-resolution vision-language models (e.g., Qwen2.5-VL).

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

## Main Results (Qwen2.5-VL-7B & 3B)

### Full Official 7B Benchmarks (12,849 Questions, Batch-1 RTX 4090)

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

*Bold marks the best calibration-free result per budget/column; underline marks a strictly better offline-calibrated HAWK result. Across all 6 cells combined, calibration-free QuadMass matches offline HAWK (71.82% vs. 71.82%).*

### Zero-Calibration Cross-Scale Transfer (Qwen2.5-VL-3B, 36 Layers, 16 Heads)

| Method | ChartQA 20% | ChartQA 10% | TextVQA 20% | TextVQA 10% | 2-Bench Avg (20%) | 2-Bench Avg (10%) | TextVQA Decode (20%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 83.68 | 83.68 | 79.59 | 79.59 | 81.63 | 81.63 | 10.12 ms/tok |
| FastV | 58.44 | 28.96 | 75.22 | 68.38 | 66.83 | 48.67 | 9.99 ms/tok |
| DivPrune | 57.96 | **43.28** | 67.47 | 57.62 | 62.71 | 50.45 | 9.99 ms/tok |
| S²Prune | 51.20 | 35.88 | 46.09 | 20.63 | 48.65 | 28.26 | 10.01 ms/tok |
| L0-Uniform-TopK | 65.56 | 38.80 | **76.09** | **69.41** | 70.83 | 54.11 | 10.00 ms/tok |
| **QuadMass** | **67.20** | 41.56 | 76.01 | 69.14 | **71.61** | **55.35** | **10.10 ms/tok** |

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
│   └── main_7b_vqa_normalization.py    # Official ChartQA / TextVQA / DocVQA scoring utilities
├── scripts/
│   ├── stage_main_7b.py                # Build pinned official benchmark manifests
│   ├── run_main_7b.py                  # Official 7B baseline evaluation runner
│   ├── report_main_7b.py               # Paired cluster-bootstrap summary for baselines
│   ├── run_stage_5b1.py                # Ungated cap-24 7B + ChartQA component ablations
│   ├── diag_stage_5b1.py               # Baseline mechanistic probe
│   ├── report_stage_5b1.py             # Stage 5B-1 paired bootstrap report generator
│   ├── run_stage_5b2.py                # 7B 50% Pareto & Qwen2.5-VL-3B baseline transfer
│   ├── report_stage_5b2.py             # Stage 5B-2 report generator
│   ├── run_stage_5e.py                 # Primary Gated QuadMass (eta >= 0.18) 7B + 3B + 50% Pareto
│   ├── diag_stage_5e.py                # Gated Theorem-1 FP64 bound & 128-image mass-drift probe
│   ├── report_stage_5e.py              # Full Stage 5E paired cluster-bootstrap report generator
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
