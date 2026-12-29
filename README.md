# QuadMass: Anchor-Protected Mass-Preserving Spatial KV Compression for Dynamic-Resolution Vision-Language Models

Official PyTorch / Triton implementation of **QuadMass**, a **training-free** and **calibration-free** visual token and KV-cache compression method for dynamic-resolution vision-language models (e.g., Qwen2.5-VL).

<p align="center">
  <img src="assets/overview.png" width="100%" alt="QuadMass Architecture Overview"/>
</p>

## Overview

Dynamic-resolution VLMs allocate hundreds to thousands of post-merger visual tokens per image on an adaptive $H \times W$ lattice with multimodal rotary positions (M-RoPE). Hard visual token pruning discards contextual background evidence and its contribution to softmax normalization.

**QuadMass** compresses the physical visual sequence **before the first decoder block (Layer 0)** in four steps:
1. **Calibration-Free Layer-0 Scoring**: Computes pre-RoPE $Q_0 K_0^\top$ relevance over clean question + assistant trigger tokens, $\ell_2$-normalizes per head, and averages uniformly across all query heads—requiring **no offline head-importance calibration** and transferring directly across head counts (e.g., 28-head 7B and 16-head 3B).
2. **Anchor Protection ($K_a$ slots)**: Protects the top-$K_a$ highest-scoring cells ($K_a = K - K_b$, with bounded residual budget $K_b = \min(\lfloor 0.2K \rfloor, 24, K-1)$) as exact $1\times 1$ singletons preserving their untouched hidden states $h_i$ and original M-RoPE positions $p_i$ ($m=1$).
3. **Masked Triton 2D SAT Ward Bisection ($K_b$ slots)**: Masks anchors ($w_i = 0$) and partitions remaining cells into $K_b$ nonempty spatial rectangles via a single fused Triton summed-area-table + Gram-matrix greedy Ward search ($\beta = 0.5$, 0.99–1.90 ms p50 on RTX 4090), emitting unweighted centroids $\bar{h}_{G'}$, rounded mean M-RoPE positions $\bar{p}_{G'}$, and exact multiplicities $m = |G'|$.
4. **Mass-Preserving FlexAttention (All $L$ Layers)**: Injects $b_G = \log |G'|$ in FP32 via a compiled PyTorch `flex_attention` score modifier during both prefill and decode while physically shortening the K and V cache tensors across all decoder layers.

---

## Main Results (Qwen2.5-VL-7B & 3B)

### Full Official 7B Benchmarks (12,849 Questions, Batch-1 RTX 4090)

| Keep | Method | Offline Calib. | ChartQA (2,500) | ChartQA Human | TextVQA (5,000) | DocVQA (5,349) | 3-Bench Macro | DocVQA p50 TTFT | Speedup |
|:---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | Full | -- | 85.84 | 77.04 | 83.55 | 94.77 | 88.05 | 422.88 ms | 1.00x |
| 20% | FastV | No | 66.96 | 50.00 | 80.59 | 66.83 | 71.46 | 282.72 ms | 1.50x |
| 20% | DivPrune | No | 60.76 | 45.36 | 74.30 | 73.63 | 69.57 | **272.07 ms** | **1.55x** |
| 20% | S²Prune | No | 64.48 | 50.00 | 75.30 | 76.71 | 72.16 | 293.68 ms | 1.44x |
| 20% | HAWK | Yes | 69.80 | 51.44 | 81.22 | **84.03** | 78.35 | 278.92 ms | 1.52x |
| 20% | **QuadMass** | **No** | **71.92** | **56.16** | **81.40** | 82.85 | **78.72** | 278.10 ms | 1.52x |
| 10% | FastV | No | 47.04 | 32.16 | 73.57 | 38.19 | 52.94 | 268.25 ms | 1.58x |
| 10% | DivPrune | No | 42.56 | 32.88 | 62.62 | 54.86 | 53.35 | 256.08 ms | 1.65x |
| 10% | S²Prune | No | 50.60 | 36.16 | 64.34 | 52.29 | 55.74 | 274.25 ms | 1.54x |
| 10% | HAWK | Yes | **54.84** | 38.32 | **76.37** | **64.63** | **65.28** | 255.81 ms | 1.65x |
| 10% | **QuadMass** | **No** | 53.80 | **39.60** | 76.17 | 63.70 | 64.56 | **255.31 ms** | **1.66x** |

### Zero-Calibration Cross-Scale Transfer (Qwen2.5-VL-3B, 36 Layers, 16 Heads)

| Method | ChartQA 20% | ChartQA 10% | TextVQA 20% | TextVQA 10% | 2-Bench Avg (20%) | 2-Bench Avg (10%) |
|---|---:|---:|---:|---:|---:|---:|
| Full | 83.68 | 83.68 | 79.59 | 79.59 | 81.63 | 81.63 |
| FastV | 58.44 | 28.96 | 75.22 | 68.38 | 66.83 | 48.67 |
| DivPrune | 57.96 | **43.28** | 67.47 | 57.62 | 62.71 | 50.45 |
| S²Prune | 51.20 | 35.88 | 46.09 | 20.63 | 48.65 | 28.26 |
| L0-Uniform-TopK | 65.56 | 38.80 | **76.09** | **69.41** | 70.83 | 54.11 |
| **QuadMass** | **68.04** | 42.60 | 75.86 | 68.20 | **71.95** | **55.40** |

---

## Repository Structure

```text
QuadMass/
├── assets/
│   └── overview.png                    # QuadMass 4-stage architecture schematic
├── src/
│   ├── quadmass.py                     # Triton 2D SAT Ward partition & FlexAttention log-mass mask
│   ├── quadmass_ap.py                  # Anchor-protected bounded residual compression
│   ├── quadmass_baselines.py           # Matched FastV, DivPrune, S2Prune, HAWK, Top-K selectors
│   ├── quadmass_qwen.py                # Qwen2.5-VL pre-decoder integration & KV-cache verification
│   └── main_7b_vqa_normalization.py    # Official ChartQA / TextVQA / DocVQA scoring utilities
├── scripts/
│   ├── stage_main_7b.py                # Build pinned official benchmark manifests
│   ├── run_main_7b.py                  # Official 7B baseline evaluation runner
│   ├── report_main_7b.py               # Paired cluster-bootstrap summary for baselines
│   ├── run_stage_5b1.py                # Locked QuadMass 7B main + ChartQA component ablations
│   ├── diag_stage_5b1.py               # Mechanistic Theorem-1 & layer-wise mass-drift verification
│   ├── report_stage_5b1.py             # Stage 5B-1 paired bootstrap report generator
│   ├── run_stage_5b2.py                # 7B 50% Pareto & Qwen2.5-VL-3B zero-calibration transfer
│   ├── report_stage_5b2.py             # Stage 5B-2 report generator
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

### 3. Run Qwen2.5-VL-7B Benchmarks, Ablations, and Mechanistic Diagnostics

```bash
# Matched 7B baselines (Full, FastV, DivPrune, S2Prune, HAWK)
PYTHONPATH=src:scripts python scripts/run_main_7b.py --shard 0 --num-shards 1 --gpu 0
PYTHONPATH=src:scripts python scripts/report_main_7b.py

# Locked QuadMass (20% & 10%) + ChartQA ablations + HAWK-score plug-in
PYTHONPATH=src:scripts python scripts/run_stage_5b1.py --block all --shard 0 --num-shards 1 --gpu 0
PYTHONPATH=src:scripts python scripts/diag_stage_5b1.py --gpu 0
PYTHONPATH=src:scripts python scripts/report_stage_5b1.py

# 7B 50% Pareto frontier + Qwen2.5-VL-3B zero-calibration transfer
PYTHONPATH=src:scripts python scripts/run_stage_5b2.py --block all --shard 0 --num-shards 1 --gpu 0
PYTHONPATH=src:scripts python scripts/report_stage_5b2.py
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
