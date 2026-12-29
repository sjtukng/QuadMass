"""Verify Stage 5F (7B Anchors-only full 3-bench + 3B DocVQA 11 cells) and merge into stage_5f_summary.json."""

import json
from math import fsum
from pathlib import Path
import sys

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR / "scripts"), str(ROOT_DIR / "src")]

import run_stage_5b1 as stage1
import run_stage_5e as stage5e
from run_stage_5f import CELLS_3B_DOC, CONTROL, OUT as OUT_5F, verify_3b_doc_row
from report_main_7b import RESAMPLES, SEED, assert_score, cluster_bootstrap, load_dataset, matched_rows, speed, subsets
from report_stage_5b1 import cell_stats as cell_stats_5b1, format_ci, score_array, stage_groups, table
from report_stage_5b2 import cell_stats as cell_stats_5b2, paired_bootstrap, timing_pair
from report_stage_5e import gate_summary
from run_main_7b import log_rows
from stage_main_7b import load
from quadmass_chartqa import write_json

OUT_5E = Path("results/stage_5e")
ANCHORS = "anchors_only_no_merge"


def analyze_7b_anchors(summary_5e):
    """Verify full 12,849-question 7B anchors_only_no_merge (Kb=0) across ChartQA, TextVQA, DocVQA."""
    per_ds = {}
    for ds in ("ChartQA", "TextVQA", "DocVQA"):
        index, manifest = load_dataset(ds)
        views = subsets(ds, index, manifest)
        old_5a = matched_rows(ds, index)
        full_rows = old_5a[100, "Full"]

        budgets = {}
        for ret in (20, 10):
            # Load primary Stage 5E QuadMass
            q_found = {}
            for sh in range(2):
                for r in log_rows(stage5e.shard_file("A", ds, ret, "QuadMass", sh)):
                    r["audit_score"] = assert_score(ds, r)
                    q_found[r["id"]] = r
            q_rows = [q_found[item["id"]] for item in index]

            # Load anchors_only_no_merge (Stage 5B-1 for ChartQA; Stage 5F for TextVQA/DocVQA)
            if ds == "ChartQA":
                ao_rows = stage_groups(ds, index, (ANCHORS,), full_rows)[ret, ANCHORS]
            else:
                path = OUT_5F / f"F7B_{ds}_{ret}_{ANCHORS}.jsonl"
                found = {}
                for r in log_rows(path):
                    assert r["id"] not in found
                    r["audit_score"] = assert_score(ds, r)
                    found[r["id"]] = r
                assert len(found) == len(index), (ds, ret, len(found), len(index))
                ao_rows = [found[item["id"]] for item in index]
                for r, f in zip(ao_rows, full_rows, strict=True):
                    assert all(r[k] == f[k] for k in ("query", "labels", "text_tokens"))

            q_scores = score_array(q_rows)
            ao_scores = score_array(ao_rows)
            budgets[str(ret)] = {
                "stats": cell_stats_5b1(ao_rows, ds, views),
                "quadmass_minus_anchors": {
                    view: cluster_bootstrap(ids, index, q_scores, ao_scores)
                    for view, ids in views.items()
                },
            }
            ov = next(iter(views))
            print(
                f"7B Anchors-only {ds} {ret}%: {budgets[str(ret)]['stats']['scores_pct'][ov]:.3f}% "
                f"(QuadMass - Anchors = {budgets[str(ret)]['quadmass_minus_anchors'][ov]['delta_pp']:+.3f} pp)",
                flush=True,
            )
        per_ds[ds] = budgets

    cells = {
        str(ret): {
            ds: next(iter(per_ds[ds][str(ret)]["stats"]["scores_pct"].values()))
            for ds in ("ChartQA", "TextVQA", "DocVQA")
        }
        for ret in (20, 10)
    }
    macro = {
        "20_pct": fsum(cells["20"].values()) / 3,
        "10_pct": fsum(cells["10"].values()) / 3,
        "six_cell_pct": fsum(v for by_ds in cells.values() for v in by_ds.values()) / 6,
        "cell_scores_pct": cells,
    }
    print(f"7B Anchors-only Macro: 20%={macro['20_pct']:.3f}%, 10%={macro['10_pct']:.3f}%, 6-cell={macro['six_cell_pct']:.3f}%", flush=True)
    return per_ds, macro


def analyze_3b_docvqa():
    """Verify all 11 cells (58,839 predictions, 36/36 KV layers) for 3B DocVQA."""
    index, manifest = load_dataset("DocVQA")
    views = subsets("DocVQA", index, manifest)
    overall = next(iter(views))

    groups = {}
    for ret, name in CELLS_3B_DOC:
        path = OUT_5F / f"E_DocVQA_{ret}_{name}_shard0.jsonl"
        found = {}
        for r in log_rows(path):
            qid = r["id"]
            assert qid not in found, (path, qid)
            found[qid] = r
        assert len(found) == len(index), (path, len(found), len(index))
        rows = []
        for item in index:
            r = found[item["id"]]
            verify_3b_doc_row(r, item, ret, name, layers=36)
            r["audit_score"] = assert_score("DocVQA", r)
            rows.append(r)
        groups[ret, name] = rows

    full = groups[100, "Full"]
    for rows in groups.values():
        for ref, r in zip(full, rows, strict=True):
            assert all(r[k] == ref[k] for k in ("query", "labels", "text_tokens"))

    ordered = [(100, "Full")] + [cell for r in (20, 10) for cell in groups if cell[0] == r]
    scores = {cell: score_array(groups[cell]) for cell in ordered}
    primary = [
        ((r, "QuadMass"), cell)
        for r in (20, 10)
        for cell in ordered
        if cell == (100, "Full") or (cell[0] == r and cell[1] != "QuadMass")
    ]
    intervals, paired = paired_bootstrap(views, index, scores, primary)
    stats = {
        cell: cell_stats_5b2(groups[cell], views, scores[cell], intervals[cell], 36, "Stage 5F")
        for cell in ordered
    }
    budgets = {}
    for ret, m in ordered:
        budgets.setdefault(str(ret), {})[m] = stats[ret, m]
    gates = {str(ret): gate_summary(groups[ret, "QuadMass"]) for ret in (20, 10)}

    print(
        f"Block E DocVQA (3B): 11 cells x {len(index)} = {11*len(index):,} verified (36/36 KV layers), "
        f"gate active={gates['20']['active_pct']:.2f}%",
        flush=True,
    )
    for ret in ("100", "20", "10"):
        for m, st in budgets[ret].items():
            print(
                f"  3B DocVQA {ret:>3s}% {m:16s}: ANLS={st['scores_pct'][overall]:.2f}% "
                f"(src-held-out={st['scores_pct']['Source-document-held-out 5,057']:.2f}%) "
                f"TTFT={st['timing']['ttft_ms']['p50']:.2f}ms dec={st['timing']['decode_ms_per_token']:.2f}ms/tok",
                flush=True,
            )

    ds_obj = {
        "dataset_rows": len(index),
        "split": manifest["split"],
        "overall_view": overall,
        "subset_rows": {v: len(ids) for v, ids in views.items()},
        "prediction_rows": len(stats) * len(index),
        "missing_rows": 0,
        "physical_kv_verified_predictions": len(stats) * len(index),
        "physical_kv_layers_verified_per_prediction": 36,
        "budgets": budgets,
        "paired_bootstrap": paired,
        "quadmass_comparisons": [f"{r}:{m} vs {s}:{b}" for (r, m), (s, b) in primary],
    }
    return ds_obj, gates


def render_md(summary):
    lines = [
        "# Stage 5F · Complete Plan-2 Verification (7B Full-Split Anchors-Only + 3B DocVQA)",
        "",
        "## 7B Multi-Benchmark Budget & Gate Ablation (12,849 questions)",
        "",
    ]
    rows_7b = []
    for m in ("Full", "HAWK", ANCHORS, "QuadMass-Moran(γ=0.8)", "ungated_cap24", "QuadMass"):
        mc = summary["macro_averages"][m]
        c20, c10 = mc["cell_scores_pct"]["20"], mc["cell_scores_pct"]["10"]
        rows_7b.append((
            m,
            f"{c20['ChartQA']:.2f}", f"{c20['TextVQA']:.2f}", f"{c20['DocVQA']:.2f}", f"{mc['20_pct']:.2f}",
            f"{c10['ChartQA']:.2f}", f"{c10['TextVQA']:.2f}", f"{c10['DocVQA']:.2f}", f"{mc['10_pct']:.2f}",
            f"{mc['six_cell_pct']:.2f}",
        ))
    table(
        lines,
        ("Method", "Chart 20", "Text 20", "Doc 20", "Macro 20", "Chart 10", "Text 10", "Doc 10", "Macro 10", "6-Cell"),
        rows_7b,
    )

    lines += ["## Block E · Qwen2.5-VL-3B Three-Benchmark Transfer (12,849 questions)", ""]
    ds_e = summary["block_E"]["datasets"]
    g_doc = summary["gate_statistics"]["3B"]["DocVQA"]["20"]
    lines.append(
        f"3B DocVQA gate active: **{g_doc['active_pct']:.2f}%** "
        f"(η mean={g_doc['eta_mean']:.4f}, adj_cos={g_doc['adj_cos_mean']:.4f}, CV_S={g_doc['score_cv_mean']:.4f})."
    )
    lines.append("")
    t3_rows = []
    for m in ("Full", "FastV", "DivPrune", "S2Prune", CONTROL, "QuadMass"):
        def get_sc(ds, ret):
            r_key = "100" if m == "Full" else ret
            return ds_e[ds]["budgets"][r_key][m]["scores_pct"][ds_e[ds]["overall_view"]]
        c20, c10 = get_sc("ChartQA", "20"), get_sc("ChartQA", "10")
        t20, t10 = get_sc("TextVQA", "20"), get_sc("TextVQA", "10")
        d20, d10 = get_sc("DocVQA", "20"), get_sc("DocVQA", "10")
        t3_rows.append((
            m, f"{c20:.2f}", f"{c10:.2f}", f"{t20:.2f}", f"{t10:.2f}", f"{d20:.2f}", f"{d10:.2f}",
            f"{(c20+t20+d20)/3:.2f}", f"{(c10+t10+d10)/3:.2f}",
        ))
    table(
        lines,
        ("Method", "Chart 20", "Chart 10", "Text 20", "Text 10", "Doc 20", "Doc 10", "3B Macro 20", "3B Macro 10"),
        t3_rows,
    )

    doc_e = ds_e["DocVQA"]
    ov = doc_e["overall_view"]
    lines += ["### 3B DocVQA Paired Comparisons (5,349 questions)", ""]
    table(
        lines,
        ("QuadMass", "Comparator", "Delta pp", "95% CI pp", "Clusters"),
        (
            (f"{l.split(':')[0]}%", f"{r.split(':', 1)[1]} ({r.split(':')[0]}%)", *format_ci(doc_e["paired_bootstrap"][pair][ov]))
            for pair in doc_e["quadmass_comparisons"]
            for l, r in [pair.split(" vs ")]
        ),
    )
    lines += ["### 3B DocVQA Timing & Memory", ""]
    t_rows = []
    for ret, methods in doc_e["budgets"].items():
        for m, val in methods.items():
            t = val["timing"]
            t_rows.append((
                f"{ret}%", m, f"{val['scores_pct'][ov]:.2f}",
                *(timing_pair(t, k) for k in ("ttft_ms", "llm_prefill_ms", "partition_ms")),
                f"{t['decode_ms_per_token']:.2f}", f"{t['peak_cuda_allocated_mib']:.1f}",
                f"{t['mean_downstream_visual_kv']:.2f}",
            ))
    table(lines, ("Ret", "Method", "ANLS %", "TTFT p50/p95", "Prefill p50/p95", "Part p50/p95", "Decode", "Peak MiB", "Mean KV"), t_rows)
    return "\n".join(lines) + "\n"


def main():
    summary = load(OUT_5E / "stage_5e_summary.json")
    ao_per_ds, ao_macro = analyze_7b_anchors(summary)
    doc_3b, doc_3b_gates = analyze_3b_docvqa()

    # Merge 7B anchors_only_no_merge into block_a & macro_averages
    for ds in ("ChartQA", "TextVQA", "DocVQA"):
        for ret in ("20", "10"):
            summary["block_a"][ds]["budgets"][ret]["methods"][ANCHORS] = ao_per_ds[ds][ret]["stats"]
            summary["block_a"][ds]["budgets"][ret]["quadmass_minus_baseline"][ANCHORS] = ao_per_ds[ds][ret]["quadmass_minus_anchors"]
    summary["macro_averages"][ANCHORS] = ao_macro

    # Merge 3B DocVQA into block_E & gate_statistics
    summary["block_E"]["datasets"]["DocVQA"] = doc_3b
    summary["gate_statistics"]["3B"]["DocVQA"] = doc_3b_gates
    summary["stage_5f_new_3b_docvqa_predictions"] = doc_3b["prediction_rows"]

    write_json(OUT_5F / "stage_5f_summary.json", summary)
    (OUT_5F / "stage_5f_report.md").write_text(render_md(summary), encoding="utf-8")
    print(f"STAGE 5F VERIFIED & MERGED -> {OUT_5F / 'stage_5f_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
