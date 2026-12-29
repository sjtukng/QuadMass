"""Verify all Stage 5E shards (7B + 3B + ablations + 50% Pareto) and generate paired bootstrap reports."""

from itertools import combinations
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR / "scripts"), str(ROOT_DIR / "src")]

import run_stage_5b1 as stage1
import run_stage_5b2 as stage2
from run_stage_5e import GATE_TAU, NO_BIAS, OUT, PRIMARY, shard_file, verify_row_5e
from report_main_7b import RESAMPLES, SEED, assert_score, cluster_bootstrap, line, load_dataset, matched_rows, speed, subsets
from report_stage_5b1 import (
    BASELINES, MORAN, cell_stats as cell_stats_5b1, format_ci, score_array, stage_groups, table, verified_baseline_hashes,
)
from report_stage_5b2 import cell_stats as cell_stats_5b2, new_rows as stage2_new_rows, paired_bootstrap, prior_hashes, timing_pair
from run_main_7b import log_rows
from stage_main_7b import checksum, load
from quadmass_chartqa import write_json

UNGATED = "ungated_cap24"
PLUGIN = stage1.PLUGIN
DATASETS_7B = ("ChartQA", "TextVQA", "DocVQA")
DATASETS_3B = ("ChartQA", "TextVQA")


def load_5e_cell(block, dataset, retention, name, index, layers, reference_full):
    found = {}
    for shard in range(2):
        expected = {item["id"]: item for item in index[shard::2]}
        path = shard_file(block, dataset, retention, name, shard)
        for row in log_rows(path):
            qid = row["id"]
            assert qid not in found, (path, qid)
            verify_row_5e(row, expected[qid], dataset, shard, retention, name, layers)
            row["audit_score"] = assert_score(dataset, row)
            found[qid] = row
        assert expected.keys() <= found.keys(), (path, len(expected.keys() - found.keys()))
    assert len(found) == len(index), (block, dataset, retention, name, len(found), len(index))
    rows = [found[item["id"]] for item in index]
    for row, full in zip(rows, reference_full, strict=True):
        assert all(row[k] == full[k] for k in ("query", "labels", "text_tokens"))
    return rows


def gate_summary(rows):
    active = [1 if r["gate_active"] else 0 for r in rows]
    etas = np.asarray([r["gate_eta"] for r in rows], dtype=np.float64)
    adjs = np.asarray([r["gate_adj_cos"] for r in rows], dtype=np.float64)
    cvs = np.asarray([r["gate_score_cv"] for r in rows], dtype=np.float64)
    kas = np.asarray([r["planned_anchor_tokens"] for r in rows], dtype=np.float64)
    kbs = np.asarray([r["planned_residual_tokens"] for r in rows], dtype=np.float64)
    return {
        "questions": len(rows),
        "active_count": int(sum(active)),
        "active_pct": 100.0 * sum(active) / len(rows),
        "eta_mean": float(etas.mean()),
        "eta_p50": float(np.median(etas)),
        "adj_cos_mean": float(adjs.mean()),
        "score_cv_mean": float(cvs.mean()),
        "mean_ka": float(kas.mean()),
        "mean_kb": float(kbs.mean()),
    }


def partition_summary_5e(rows):
    partitions = [row["partition_stats"] for row in rows]
    keys = (
        "groups", "residual_groups", "total_mass", "singletons", "residual_mass",
        "residual_variance_sum", "residual_coherence_sum",
    )
    sums = {k: fsum(p[k] for p in partitions) for k in keys}
    count, residual = sums["groups"], sums["residual_groups"]
    return {
        "questions": len(rows),
        "all_groups": int(count),
        "residual_groups": int(residual),
        "mean_group_mass": sums["total_mass"] / count,
        "singleton_fraction": sums["singletons"] / count,
        "max_group_mass": max(p["max_mass"] for p in partitions),
        "mean_residual_group_mass": (sums["residual_mass"] / residual) if residual else 0.0,
        "max_residual_group_mass": max(p["max_residual_mass"] for p in partitions),
        "mean_residual_group_variance": (sums["residual_variance_sum"] / residual) if residual else 0.0,
        "mean_residual_group_coherence": (sums["residual_coherence_sum"] / residual) if residual else 0.0,
        "questions_without_residual_groups": sum(p["residual_groups"] == 0 for p in partitions),
    }


def analyze_blocks_a_b():
    block_a, block_b, partitions, gates_7b = {}, {}, {}, {}
    for dataset in DATASETS_7B:
        index, manifest = load_dataset(dataset)
        views = subsets(dataset, index, manifest)
        old_5a = matched_rows(dataset, index)
        full_rows = old_5a[100, "Full"]
        # Load Stage 5B-1 ungated QuadMass (and ChartQA ablations)
        b1_names = (PRIMARY, *stage1.ABLATIONS) if dataset == "ChartQA" else (PRIMARY,)
        old_5b1 = stage_groups(dataset, index, b1_names, full_rows)

        budgets, part_budgets, gate_budgets = {}, {}, {}
        for retention in (20, 10):
            primary = load_5e_cell("A", dataset, retention, PRIMARY, index, 28, full_rows)
            scores = score_array(primary)
            existing = {
                name: old_5a[100 if name == "Full" else retention, "QuadMass" if name == MORAN else name]
                for name in BASELINES
            }
            existing[UNGATED] = old_5b1[retention, PRIMARY]

            methods = {name: cell_stats_5b1(rows, dataset, views) for name, rows in (*existing.items(), (PRIMARY, primary))}
            paired = {
                name: {view: cluster_bootstrap(ids, index, scores, score_array(rows)) for view, ids in views.items()}
                for name, rows in existing.items()
            }
            if dataset == "TextVQA":
                direct = score_array(primary, "score_count_over_3")
                for name, rows in existing.items():
                    paired[name]["Count/3 Full 5,000"] = cluster_bootstrap(
                        views["Full 5,000"], index, direct, score_array(rows, "score_count_over_3")
                    )

            budgets[str(retention)] = {"methods": methods, "quadmass_minus_baseline": paired}
            part_budgets[str(retention)] = partition_summary_5e(primary)
            gate_budgets[str(retention)] = gate_summary(primary)

            if dataset == "ChartQA":
                no_bias_gated = load_5e_cell("B", dataset, retention, NO_BIAS, index, 28, full_rows)
                chart = {
                    PRIMARY: primary,
                    "no_mass_bias": no_bias_gated,
                    UNGATED: old_5b1[retention, PRIMARY],
                    MORAN: existing[MORAN],
                    **{name: old_5b1[retention, name] for name in stage1.ABLATIONS if name != "no_mass_bias"},
                }
                all_ids = views["Overall"]
                assert len(all_ids) == 2500
                block_b[str(retention)] = {
                    "questions": len(all_ids),
                    "methods": {name: cell_stats_5b1(rows, dataset, views) for name, rows in chart.items()},
                    "ablation_minus_quadmass": {
                        name: cluster_bootstrap(all_ids, index, score_array(rows), scores)
                        for name, rows in chart.items()
                        if name != PRIMARY
                    },
                    "hawk_plugin_minus_hawk": cluster_bootstrap(
                        all_ids, index, score_array(chart[PLUGIN]), score_array(existing["HAWK"])
                    ),
                    "mass_bias_on_minus_off": cluster_bootstrap(
                        all_ids, index, scores, score_array(no_bias_gated)
                    ),
                }
            print(f"Block A {dataset} {retention}% verified ({len(index)} rows, gate active={gate_budgets[str(retention)]['active_pct']:.1f}%)", flush=True)

        block_a[dataset] = {
            "questions": len(index),
            "split": manifest["split"],
            "subset_rows": {v: len(ids) for v, ids in views.items()},
            "budgets": budgets,
        }
        partitions[dataset] = part_budgets
        gates_7b[dataset] = gate_budgets

    assert sum(block_a[d]["questions"] for d in DATASETS_7B) == 12849
    macros = {}
    for name in (*BASELINES, UNGATED, PRIMARY):
        cells = {
            str(ret): {
                ds: next(iter(block_a[ds]["budgets"][str(ret)]["methods"][name]["scores_pct"].values()))
                for ds in DATASETS_7B
            }
            for ret in (20, 10)
        }
        macros[name] = {
            "20_pct": fsum(cells["20"].values()) / 3,
            "10_pct": fsum(cells["10"].values()) / 3,
            "six_cell_pct": fsum(v for by_ds in cells.values() for v in by_ds.values()) / 6,
            "cell_scores_pct": cells,
        }
    return block_a, block_b, partitions, gates_7b, macros


def analyze_blocks_d_e():
    old_hashes = prior_hashes()
    dummy_hashes = {}
    block_d_datasets, block_e_datasets = {}, {}
    gates_3b = {}

    for dataset in DATASETS_3B:
        index, manifest = load_dataset(dataset)
        views = subsets(dataset, index, manifest)
        overall = next(iter(views))

        # --- Block D (7B 50% / 20% / 10% Pareto) ---
        d_stage2 = stage2_new_rows("D", dataset, index, dummy_hashes)
        old_5a = matched_rows(dataset, index)
        full_7b = old_5a[100, "Full"]
        groups_d = {}
        sources_d = {}
        for cell, rows in old_5a.items():
            if cell[1] == "QuadMass":
                continue
            groups_d[cell] = rows
            sources_d[cell] = "Stage 5A"
        for cell, rows in d_stage2.items():
            if cell[1] == "QuadMass":
                continue
            groups_d[cell] = rows
            sources_d[cell] = "Stage 5B-2"
        # Replace QuadMass at 50%, 20%, 10% with Stage 5E gated QuadMass
        groups_d[50, PRIMARY] = load_5e_cell("D", dataset, 50, PRIMARY, index, 28, full_7b)
        sources_d[50, PRIMARY] = "Stage 5E"
        for ret in (20, 10):
            groups_d[ret, PRIMARY] = load_5e_cell("A", dataset, ret, PRIMARY, index, 28, full_7b)
            sources_d[ret, PRIMARY] = "Stage 5E"

        ordered_d = [(100, "Full")] + [cell for r in (50, 20, 10) for cell in groups_d if cell[0] == r]
        scores_d = {cell: score_array(groups_d[cell]) for cell in ordered_d}
        primary_d = [
            ((r, PRIMARY), cell)
            for r in (50, 20, 10)
            for cell in ordered_d
            if cell == (100, "Full") or (cell[0] == r and cell[1] != PRIMARY)
        ]
        pairs_d = primary_d.copy()
        seen_d = {frozenset(p) for p in pairs_d}
        pairs_d.extend(p for p in combinations(ordered_d, 2) if frozenset(p) not in seen_d)
        intervals_d, paired_d = paired_bootstrap(views, index, scores_d, pairs_d)
        stats_d = {
            cell: cell_stats_5b2(groups_d[cell], views, scores_d[cell], intervals_d[cell], 28, sources_d[cell])
            for cell in ordered_d
        }
        if dataset == "TextVQA":
            direct = {cell: score_array(groups_d[cell], "score_count_over_3") for cell in ordered_d}
            d_ci, d_pairs = paired_bootstrap(views, index, direct, pairs_d)
            for cell in ordered_d:
                stats_d[cell]["count_over_3_pct"] = 100 * float(direct[cell].mean())
                stats_d[cell]["count_over_3_ci95_pct"] = d_ci[cell][overall]
            for key in paired_d:
                paired_d[key]["Count/3 Full 5,000"] = d_pairs[key][overall]
        points_d = {cell: (v["timing"]["ttft_ms"]["p50"], v["scores_pct"][overall]) for cell, v in stats_d.items()}
        for cell, (ms, acc) in points_d.items():
            stats_d[cell]["pareto_frontier"] = not any(
                t <= ms and a >= acc and (t < ms or a > acc) for t, a in points_d.values()
            )
        budgets_d = {}
        for ret, m in ordered_d:
            budgets_d.setdefault(str(ret), {})[m] = stats_d[ret, m]
        assert len(stats_d) == 16
        block_d_datasets[dataset] = {
            "dataset_rows": len(index),
            "split": manifest["split"],
            "overall_view": overall,
            "subset_rows": {v: len(ids) for v, ids in views.items()},
            "prediction_rows": len(stats_d) * len(index),
            "missing_rows": 0,
            "physical_kv_verified_predictions": len(stats_d) * len(index),
            "physical_kv_layers_verified_per_prediction": 28,
            "budgets": budgets_d,
            "paired_bootstrap": paired_d,
            "quadmass_comparisons": [f"{r}:{m} vs {s}:{b}" for (r, m), (s, b) in primary_d],
            "gate_50_stats": gate_summary(groups_d[50, PRIMARY]),
        }
        print(f"Block D {dataset}: 16 cells verified", flush=True)

        # --- Block E (3B 20% / 10% Transfer) ---
        e_stage2 = stage2_new_rows("E", dataset, index, dummy_hashes)
        full_3b = e_stage2[100, "Full"]
        groups_e = {}
        sources_e = {}
        for cell, rows in e_stage2.items():
            if cell[1] == "QuadMass":
                continue
            groups_e[cell] = rows
            sources_e[cell] = "Stage 5B-2"
        gates_3b[dataset] = {}
        for ret in (20, 10):
            rows_5e = load_5e_cell("E", dataset, ret, PRIMARY, index, 36, full_3b)
            groups_e[ret, PRIMARY] = rows_5e
            sources_e[ret, PRIMARY] = "Stage 5E"
            gates_3b[dataset][str(ret)] = gate_summary(rows_5e)

        ordered_e = [(100, "Full")] + [cell for r in (20, 10) for cell in groups_e if cell[0] == r]
        scores_e = {cell: score_array(groups_e[cell]) for cell in ordered_e}
        primary_e = [
            ((r, PRIMARY), cell)
            for r in (20, 10)
            for cell in ordered_e
            if cell == (100, "Full") or (cell[0] == r and cell[1] != PRIMARY)
        ]
        intervals_e, paired_e = paired_bootstrap(views, index, scores_e, primary_e)
        stats_e = {
            cell: cell_stats_5b2(groups_e[cell], views, scores_e[cell], intervals_e[cell], 36, sources_e[cell])
            for cell in ordered_e
        }
        if dataset == "TextVQA":
            direct = {cell: score_array(groups_e[cell], "score_count_over_3") for cell in ordered_e}
            e_ci, e_pairs = paired_bootstrap(views, index, direct, primary_e)
            for cell in ordered_e:
                stats_e[cell]["count_over_3_pct"] = 100 * float(direct[cell].mean())
                stats_e[cell]["count_over_3_ci95_pct"] = e_ci[cell][overall]
            for key in paired_e:
                paired_e[key]["Count/3 Full 5,000"] = e_pairs[key][overall]
        budgets_e = {}
        for ret, m in ordered_e:
            budgets_e.setdefault(str(ret), {})[m] = stats_e[ret, m]
        assert len(stats_e) == 11
        block_e_datasets[dataset] = {
            "dataset_rows": len(index),
            "split": manifest["split"],
            "overall_view": overall,
            "subset_rows": {v: len(ids) for v, ids in views.items()},
            "prediction_rows": len(stats_e) * len(index),
            "missing_rows": 0,
            "physical_kv_verified_predictions": len(stats_e) * len(index),
            "physical_kv_layers_verified_per_prediction": 36,
            "budgets": budgets_e,
            "paired_bootstrap": paired_e,
            "quadmass_comparisons": [f"{r}:{m} vs {s}:{b}" for (r, m), (s, b) in primary_e],
        }
        print(
            f"Block E {dataset}: 11 cells verified (gate 20%={gates_3b[dataset]['20']['active_pct']:.1f}%, "
            f"10%={gates_3b[dataset]['10']['active_pct']:.1f}%)",
            flush=True,
        )

    return block_d_datasets, block_e_datasets, gates_3b


def render_md(summary):
    lines = [
        "# Stage 5E · Coherence-Contrast Gated QuadMass (η ≥ 0.18)",
        "",
        "Online Layer-0 gate: `η = adj_cos × score_cv >= 0.18` activates bounded Ward residual grouping "
        "(`Kb = min(floor(0.2K), 24, K-1)`) with FP32 FlexAttention log-mass bias; otherwise `Kb = 0` "
        "retains `K` exact anchors on the native SDPA fast path.",
        "",
        "## Three-benchmark 7B macro",
        "",
    ]
    table(
        lines,
        ("Method", "20%", "10%", "Six-cell"),
        ((name, *(f"{cell[k]:.3f}" for k in ("20_pct", "10_pct", "six_cell_pct"))) for name, cell in summary["macro_averages"].items()),
    )

    lines += ["## Gate Activation Summary", ""]
    gate_rows = []
    for scale, gdict in (("7B", summary["gate_statistics"]["7B"]), ("3B", summary["gate_statistics"]["3B"])):
        for ds, by_ret in gdict.items():
            for ret, g in by_ret.items():
                gate_rows.append((
                    scale, ds, f"{ret}%", f"{g['active_pct']:.2f}%", f"{g['eta_mean']:.4f}",
                    f"{g['eta_p50']:.4f}", f"{g['adj_cos_mean']:.4f}", f"{g['score_cv_mean']:.4f}",
                    f"{g['mean_ka']:.1f}", f"{g['mean_kb']:.1f}",
                ))
    table(
        lines,
        ("Scale", "Dataset", "Ret", "Active %", "η mean", "η p50", "adj_cos", "CV_S", "mean Ka", "mean Kb"),
        gate_rows,
    )

    lines += ["## Block A · 7B Official Benchmarks (12,849 questions)", ""]
    for dataset, result in summary["block_a"].items():
        for ret, values in result["budgets"].items():
            lines += [f"### {dataset} · {ret}%", ""]
            views = list(result["subset_rows"])
            cols = views + (["Count/3"] if dataset == "TextVQA" else [])
            table(
                lines,
                ("Method", *cols),
                (
                    (
                        name,
                        *(f"{v:.3f}" for v in (list(st["scores_pct"].values()) + ([st["count_over_3_pct"]] if dataset == "TextVQA" else []))),
                    )
                    for name, st in values["methods"].items()
                ),
            )
            table(
                lines,
                ("QuadMass minus", "View", "Delta pp", "95% CI pp", "Clusters"),
                (
                    (method, view, *format_ci(ci))
                    for method, tests in values["quadmass_minus_baseline"].items()
                    for view, ci in tests.items()
                ),
            )
            table(
                lines,
                ("Method", "TTFT p50 / p95", "Prefill p50 / p95", "Part p50 / p95", "Decode ms/tok", "Peak MiB", "Mean KV"),
                (
                    (
                        name,
                        *(timing_pair(st["timing"], k) for k in ("ttft_ms", "llm_prefill_ms", "partition_ms")),
                        f"{st['timing']['decode_ms_per_token']:.2f}",
                        f"{st['timing']['peak_cuda_allocated_mib']:.1f}",
                        f"{st['timing']['mean_downstream_visual_kv']:.2f}",
                    )
                    for name, st in values["methods"].items()
                ),
            )

    lines += ["## Block B · 7B ChartQA Ablations (2,500 questions)", ""]
    for ret, b in summary["block_b"].items():
        lines += [f"### {ret}%", ""]
        table(
            lines,
            ("Method", "Overall", "Human", "Augmented", "Delta vs QuadMass pp", "95% CI pp"),
            (
                (
                    name,
                    *(f"{st['scores_pct'][s]:.3f}" for s in ("Overall", "Human", "Augmented")),
                    *(format_ci(b["ablation_minus_quadmass"][name])[:2] if name != PRIMARY else ("—", "—")),
                )
                for name, st in b["methods"].items()
            ),
        )
        table(
            lines,
            ("Paired comparison", "Delta pp", "95% CI pp", "Clusters"),
            (
                (f"{PLUGIN} minus HAWK", *format_ci(b["hawk_plugin_minus_hawk"])),
                ("Bias on minus bias off (gated)", *format_ci(b["mass_bias_on_minus_off"])),
            ),
        )

    for block, title in (("D", "7B Accuracy–Latency Frontier"), ("E", "3B Zero-Calibration Transfer")):
        lines += [f"## Block {block} · {title}", ""]
        for ds, res in summary[f"block_{block}"]["datasets"].items():
            ov = res["overall_view"]
            lines += [f"### {ds} ({res['dataset_rows']:,})", ""]
            rows = []
            for ret, methods in res["budgets"].items():
                for name, val in methods.items():
                    t = val["timing"]
                    lo, hi = val["score_ci95_pct"][ov]
                    r = (
                        f"{ret}%", name, f"{val['scores_pct'][ov]:.2f} [{lo:.2f}, {hi:.2f}]",
                        *(timing_pair(t, k) for k in ("ttft_ms", "llm_prefill_ms", "partition_ms")),
                        f"{t['decode_ms_per_token']:.2f}", f"{t['peak_cuda_allocated_mib']:.1f}",
                        f"{t['mean_downstream_visual_kv']:.2f}", val["physical_kv"]["layers"],
                    )
                    rows.append(r + (("Yes" if val["pareto_frontier"] else "—",) if block == "D" else ()))
            headers = ("Ret", "Method", "Acc % [95% CI]", "TTFT p50/p95", "Prefill p50/p95", "Part p50/p95", "Decode", "Peak MiB", "Mean KV", "KV L")
            table(lines, headers + (("Frontier",) if block == "D" else ()), rows)
            table(
                lines,
                ("QuadMass", "Comparator", "Delta pp", "95% CI pp", "Clusters"),
                (
                    (f"{left.split(':')[0]}%", f"{right.split(':', 1)[1]} ({right.split(':')[0]}%)",
                     *format_ci(res["paired_bootstrap"][pair][ov]))
                    for pair in res["quadmass_comparisons"]
                    for left, right in [pair.split(" vs ")]
                ),
            )
    return "\n".join(lines) + "\n"


def main():
    hashes_5a = verified_baseline_hashes()
    block_a, block_b, partitions, gates_7b, macros = analyze_blocks_a_b()
    block_d_datasets, block_e_datasets, gates_3b = analyze_blocks_d_e()

    diag_path = OUT / "mechanistic_diag_5e.json"
    diag = load(diag_path)
    assert diag["images"] == 128 and diag["subsets"] == {"human": 64, "augmented": 64}
    assert len(diag["qualitative_assets"]) == 3
    diag["partition_statistics"] = partitions
    diag["gate_statistics"] = {"7B": gates_7b, "3B": gates_3b}
    write_json(diag_path, diag)

    b1_prov = load(stage1.OUT / "run_provenance.json")
    b2_prov = load(stage2.OUT / "run_provenance.json")
    b2_resume = load(stage2.OUT / "gpu_status_resume.json")

    summary = {
        "status": "COMPLETE",
        "gate_tau": GATE_TAU,
        "questions": 12849,
        "new_stage_5e_predictions": 53198,
        "missing_rows": 0,
        "nonfinite_values": 0,
        "physical_kv_layers_verified": {"7B": 28, "3B": 36},
        "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "unit": "image or document cluster", "confidence_level": 0.95, "paired": True},
        "stage_5a_prediction_sha256": hashes_5a,
        "protocol": {**b1_prov, "gate": f"eta = adj_cos * score_cv >= {GATE_TAU}"},
        "run_provenance": b2_prov,
        "resume_gpu_preflight": b2_resume,
        "gate_statistics": {"7B": gates_7b, "3B": gates_3b},
        "macro_averages": macros,
        "block_a": block_a,
        "block_b": block_b,
        "block_c": diag,
        "mechanistic_diag_sha256": checksum(diag_path),
        "block_D": {"model": b2_prov["models"]["D"], "datasets": block_d_datasets},
        "block_E": {"model": b2_prov["models"]["E"], "datasets": block_e_datasets},
    }
    write_json(OUT / "stage_5e_summary.json", summary)
    report_path = OUT / "stage_5e_report.md"
    report_path.write_text(render_md(summary), encoding="utf-8")
    print(f"STAGE 5E VERIFIED COMPLETE: 53,198 new predictions, 0 missing, 0 NaN", flush=True)
    print(f"7B 20% Macro: QuadMass={macros[PRIMARY]['20_pct']:.2f}% vs HAWK={macros['HAWK']['20_pct']:.2f}% (ungated={macros[UNGATED]['20_pct']:.2f}%)", flush=True)
    print(f"7B 10% Macro: QuadMass={macros[PRIMARY]['10_pct']:.2f}% vs HAWK={macros['HAWK']['10_pct']:.2f}% (ungated={macros[UNGATED]['10_pct']:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
