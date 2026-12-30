"""Verify Stage 5G Qwen3-VL-8B-Instruct Post-DeepStack (cut=3) shards (all 3 official benchmarks, 36/36 KV layers)."""

import argparse
from math import fsum
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from run_stage_5g_qwen3 import CUT, LAYERS, METHOD_NAMES, OUT, cell_path, verify_row_q3
from report_main_7b import RESAMPLES, SEED, assert_score, load_dataset, subsets
from report_stage_5b1 import format_ci, score_array, table
from report_stage_5b2 import cell_stats as cell_stats_5b2, paired_bootstrap, timing_pair
from report_stage_5e import gate_summary
from run_main_7b import log_rows
from quadmass_chartqa import relaxed_correct, write_json


def audit_score_q3(ds_name, row):
    if ds_name == "ChartQA":
        score = float(any(relaxed_correct(row["prediction"], label) for label in row["labels"]))
        assert score == row["score"], (row["id"], score, row["score"])
        return score
    return assert_score(ds_name, row)


def verify_dataset(ds_name, retention):
    index, manifest = load_dataset(ds_name)
    views = subsets(ds_name, index, manifest)
    overall = next(iter(views))
    cells = [(100, "Full")] + [(retention, m) for m in METHOD_NAMES if m != "Full"]

    groups = {}
    for ret, name in cells:
        found = {}
        for sh in (0, 1):
            expected = {it["id"]: it for it in index[sh::2]}
            p = cell_path(ds_name, ret, name, sh)
            for row in log_rows(p):
                qid = row["id"]
                assert qid not in found, (p, qid)
                verify_row_q3(row, expected[qid], ds_name, ret, name, layers=LAYERS)
                row["audit_score"] = audit_score_q3(ds_name, row)
                found[qid] = row
            assert expected.keys() <= found.keys(), (p, len(expected.keys() - found.keys()))
        assert len(found) == len(index), (ds_name, ret, name, len(found), len(index))
        groups[ret, name] = [found[it["id"]] for it in index]

    full = groups[100, "Full"]
    for rows in groups.values():
        for ref, r in zip(full, rows, strict=True):
            assert all(r[k] == ref[k] for k in ("query", "labels", "text_tokens"))

    scores = {cell: score_array(groups[cell]) for cell in cells}
    primary = [
        ((retention, "QuadMass"), cell)
        for cell in cells
        if cell != (retention, "QuadMass")
    ]
    intervals, paired = paired_bootstrap(views, index, scores, primary)
    stats = {cell: cell_stats_5b2(groups[cell], views, scores[cell], intervals[cell], LAYERS, "Stage 5G") for cell in cells}

    budgets = {}
    for ret, m in cells:
        budgets.setdefault(str(ret), {})[m] = stats[ret, m]
    gates = {str(retention): gate_summary(groups[retention, "QuadMass"])}

    print(f"Qwen3-VL-8B cut={CUT} {ds_name}: {len(cells)}x{len(index)}={len(cells)*len(index):,} verified ({LAYERS}/{LAYERS} KV), gate={gates[str(retention)]['active_pct']:.1f}%", flush=True)
    return {
        "dataset_rows": len(index),
        "split": manifest["split"],
        "overall_view": overall,
        "subset_rows": {v: len(ids) for v, ids in views.items()},
        "prediction_rows": len(cells) * len(index),
        "missing_rows": 0,
        "physical_kv_verified_predictions": len(cells) * len(index),
        "physical_kv_layers_verified_per_prediction": LAYERS,
        "budgets": budgets,
        "paired_bootstrap": paired,
        "quadmass_comparisons": [f"{r}:{m} vs {s}:{b}" for (r, m), (s, b) in primary],
        "gate_stats": gates,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="ChartQA,TextVQA,DocVQA")
    p.add_argument("--retention", type=int, default=20)
    args = p.parse_args()
    datasets = [s for s in args.datasets.split(",") if s]
    ret = args.retention
    rk = str(ret)

    ds_out = {ds: verify_dataset(ds, ret) for ds in datasets}
    macros = {}
    for m in METHOD_NAMES:
        cell_rk = "100" if m == "Full" else rk
        macros[m] = fsum(ds_out[ds]["budgets"][cell_rk][m]["scores_pct"][ds_out[ds]["overall_view"]] for ds in datasets) / len(datasets)

    summary = {
        "status": "COMPLETE",
        "model": "Qwen/Qwen3-VL-8B-Instruct",
        "cut": CUT,
        "layers": LAYERS,
        "compressed_layers": LAYERS - CUT,
        "query_heads": 32,
        "kv_heads": 8,
        "deepstack_visual_indexes": [8, 16, 24],
        "gate_tau": 0.18,
        "max_pixels": 1605632,
        "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "unit": "image or document cluster", "confidence_level": 0.95, "paired": True},
        "datasets": ds_out,
        "macro_averages": {rk: macros},
    }
    write_json(OUT / "stage_5g_qwen3_summary.json", summary)

    lines = [
        f"# Stage 5G · Qwen3-VL-8B-Instruct Post-DeepStack (cut={CUT}, {LAYERS-CUT}/{LAYERS} layers compressed, {ret}%)",
        "",
        "Zero-calibration cross-generation transfer on Qwen3-VL-8B-Instruct (36L, 32Q/8KV, QK-Norm, interleaved M-RoPE, DeepStack `[8,16,24]`).",
        "",
        "## Summary Table",
        "",
    ]
    rows = [("100%", "Full", *(f"{ds_out[ds]['budgets']['100']['Full']['scores_pct'][ds_out[ds]['overall_view']]:.2f}" for ds in datasets), f"{macros['Full']:.2f}")]
    for m in METHOD_NAMES:
        if m == "Full":
            continue
        rows.append((f"{ret}%", m, *(f"{ds_out[ds]['budgets'][rk][m]['scores_pct'][ds_out[ds]['overall_view']]:.2f}" for ds in datasets), f"{macros[m]:.2f}"))
    table(lines, ("Keep", "Method", *datasets, "Macro"), rows)

    lines += ["## Gate Activation (post-RoPE clean-query attention at Layer 3)", ""]
    table(lines, ("Dataset", "Active %", "η mean", "adj_cos", "CV_S"),
          ((ds, f"{g['active_pct']:.2f}%", f"{g['eta_mean']:.4f}", f"{g['adj_cos_mean']:.4f}", f"{g['score_cv_mean']:.4f}")
           for ds in datasets for g in [ds_out[ds]["gate_stats"][rk]]))

    for ds in datasets:
        d = ds_out[ds]
        ov = d["overall_view"]
        lines += [f"## {ds} ({d['dataset_rows']:,} questions)", ""]
        trows = []
        for mrk, ms in d["budgets"].items():
            for m, v in ms.items():
                t = v["timing"]
                lo, hi = v["score_ci95_pct"][ov]
                trows.append((
                    f"{mrk}%", m, f"{v['scores_pct'][ov]:.2f} [{lo:.2f}, {hi:.2f}]",
                    *(timing_pair(t, k) for k in ("ttft_ms", "llm_prefill_ms", "partition_ms")),
                    f"{t['decode_ms_per_token']:.2f}", f"{t['peak_cuda_allocated_mib']:.1f}", f"{t['mean_downstream_visual_kv']:.2f}",
                ))
        table(lines, ("Ret", "Method", "Score % [95% CI]", "TTFT p50/p95", "Prefill p50/p95", "Part p50/p95", "Decode", "Peak MiB", "Mean KV"), trows)
        table(lines, ("QuadMass", "Comparator", "Delta pp", "95% CI pp", "Clusters"),
              ((f"{l.split(':')[0]}%", f"{r.split(':', 1)[1]} ({r.split(':')[0]}%)", *format_ci(d["paired_bootstrap"][pair][ov]))
               for pair in d["quadmass_comparisons"] for l, r in [pair.split(" vs ")]))

    (OUT / "stage_5g_qwen3_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("MACRO:", " | ".join(f"{m}={macros[m]:.2f}%" for m in METHOD_NAMES), flush=True)


if __name__ == "__main__":
    main()
