"""Validate Stage 5B-1 shards and publish paired full-split results."""

import argparse
from math import fsum
from pathlib import Path

import numpy as np

from run_stage_5b1 import (ABLATIONS, BASE, DATASETS, OUT, PLUGIN, PRIMARY, RETENTIONS, checksum,
                           load, log_rows, shard_path, verify_stage_row, write_json)
from report_main_7b import (RESAMPLES, SEED, assert_score, cluster_bootstrap, line, load_dataset,
                            matched_rows, speed, subsets)

MORAN = "QuadMass-Moran(γ=0.8)"
BASELINES = ("Full", "FastV", "DivPrune", "S2Prune", "HAWK", MORAN)


def verified_baseline_hashes():
    for entry in (BASE / "delivery_sha256.txt").read_text().splitlines():
        sha, name = entry.split()
        assert checksum(BASE / name) == sha, name
    manifests = load(BASE / "dataset_manifests_sha256.json")
    hashes = {}
    for dataset in DATASETS:
        manifest = manifests[dataset]
        for name, sha in manifest["prediction_log_sha256"].items():
            assert checksum(BASE / name) == sha, name
            hashes[name] = sha
    assert len(hashes) == 66
    return hashes


def stage_groups(dataset, index, names, baseline):
    groups = {}
    for name in names:
        for retention in RETENTIONS:
            found = {}
            for shard in range(2):
                expected = {item["id"]: item for item in index[shard::2]}
                for row in log_rows(shard_path(dataset, retention, name, shard)):
                    qid = row["id"]
                    assert qid not in found and row["gpu"] == shard
                    verify_stage_row(row, expected[qid], dataset, shard, retention, name)
                    row["audit_score"] = assert_score(dataset, row)
                    found[qid] = row
            assert len(found) == len(index), (dataset, retention, name, len(found), len(index))
            rows = [found[item["id"]] for item in index]
            for row, full in zip(rows, baseline, strict=True):
                assert all(row[key] == full[key] for key in ("query", "labels", "text_tokens"))
            groups[retention, name] = rows
    return groups


def score_array(rows, key="audit_score"):
    return np.asarray([row[key] for row in rows], dtype=np.float64)


def partition_summary(rows):
    partitions = [row["partition_stats"] for row in rows]
    keys = ("groups", "residual_groups", "total_mass", "singletons", "residual_mass",
            "residual_variance_sum", "residual_coherence_sum")
    sums = {key: fsum(row[key] for row in partitions) for key in keys}
    count, residual = sums["groups"], sums["residual_groups"]
    return {"questions": len(rows), "all_groups": int(count), "residual_groups": int(residual),
            "mean_group_mass": sums["total_mass"] / count, "singleton_fraction": sums["singletons"] / count,
            "max_group_mass": max(row["max_mass"] for row in partitions),
            "mean_residual_group_mass": sums["residual_mass"] / residual,
            "max_residual_group_mass": max(row["max_residual_mass"] for row in partitions),
            "mean_residual_group_variance": sums["residual_variance_sum"] / residual,
            "mean_residual_group_coherence": sums["residual_coherence_sum"] / residual,
            "questions_without_residual_groups": sum(row["residual_groups"] == 0 for row in partitions)}


def cell_stats(rows, dataset, views):
    scores = score_array(rows)
    result = {"questions": len(rows), "scores_pct": {name: 100 * float(scores[ids].mean())
              for name, ids in views.items()}, "timing": speed(rows)}
    if dataset == "TextVQA":
        result["count_over_3_pct"] = 100 * float(score_array(rows, "score_count_over_3").mean())
    return result


def primary_and_ablations(include_ablations):
    block_a, block_b, partitions = {}, {}, {}
    for dataset in DATASETS:
        index, manifest = load_dataset(dataset)
        views = subsets(dataset, index, manifest)
        old = matched_rows(dataset, index)
        before = old[100, "Full"]
        names = (PRIMARY, *ABLATIONS) if include_ablations and dataset == "ChartQA" else (PRIMARY,)
        new = stage_groups(dataset, index, names, before)
        budgets, partition_budgets = {}, {}
        for retention in RETENTIONS:
            primary = new[retention, PRIMARY]
            scores = score_array(primary)
            existing = {name: old[100 if name == "Full" else retention, "QuadMass" if name == MORAN else name]
                        for name in BASELINES}
            methods = {name: cell_stats(rows, dataset, views)
                       for name, rows in (*existing.items(), (PRIMARY, primary))}
            paired = {name: {view: cluster_bootstrap(ids, index, scores, score_array(rows))
                             for view, ids in views.items()} for name, rows in existing.items()}
            if dataset == "TextVQA":
                direct = score_array(primary, "score_count_over_3")
                for name, rows in existing.items():
                    paired[name]["Count/3 Full 5,000"] = cluster_bootstrap(
                        views["Full 5,000"], index, direct, score_array(rows, "score_count_over_3"))
            budgets[str(retention)] = {"methods": methods, "quadmass_minus_baseline": paired}
            partition_budgets[str(retention)] = partition_summary(primary)
            if dataset == "ChartQA" and include_ablations:
                chart = {PRIMARY: primary, MORAN: existing[MORAN],
                         **{name: new[retention, name] for name in ABLATIONS}}
                all_ids = views["Overall"]
                assert len(all_ids) == 2500
                block_b[str(retention)] = {
                    "questions": len(all_ids),
                    "methods": {name: cell_stats(rows, dataset, views) for name, rows in chart.items()},
                    "ablation_minus_quadmass": {name: cluster_bootstrap(all_ids, index, score_array(rows), scores)
                                                for name, rows in chart.items() if name != PRIMARY},
                    "hawk_plugin_minus_hawk": cluster_bootstrap(all_ids, index, score_array(chart[PLUGIN]),
                                                               score_array(existing["HAWK"])),
                    "mass_bias_on_minus_off": cluster_bootstrap(all_ids, index, scores,
                                                               score_array(chart["no_mass_bias"]))}
            print(f"{dataset} {retention}% verified ({len(index)} questions)", flush=True)
        block_a[dataset] = {"questions": len(index), "split": manifest["split"],
                            "subset_rows": {name: len(ids) for name, ids in views.items()}, "budgets": budgets}
        partitions[dataset] = partition_budgets
    assert sum(block_a[name]["questions"] for name in DATASETS) == 12849
    counts = block_a["DocVQA"]["subset_rows"]
    assert list(counts.values()) == [5349, 5285, 5091, 5057], counts
    return block_a, block_b, partitions


def macro_averages(block_a):
    macros = {}
    for name in (*BASELINES, PRIMARY):
        cells = {str(retention): {
            dataset: next(iter(block_a[dataset]["budgets"][str(retention)]["methods"][name]["scores_pct"].values()))
            for dataset in DATASETS} for retention in RETENTIONS}
        macros[name] = {"20_pct": fsum(cells["20"].values()) / 3, "10_pct": fsum(cells["10"].values()) / 3,
                        "six_cell_pct": fsum(value for by_dataset in cells.values() for value in by_dataset.values()) / 6,
                        "cell_scores_pct": cells}
    return macros


def table(lines, headers, rows):
    lines.extend((line(*headers), line(*(["---"] * len(headers)))))
    lines.extend(line(*row) for row in rows)
    lines.append("")


def format_ci(ci):
    low, high = ci["ci95_pp"]
    return f"{ci['delta_pp']:+.3f}", f"[{low:+.3f}, {high:+.3f}]", ci["clusters"]


def timing_row(name, value):
    timing = value["timing"]
    return (name, *(" / ".join(f"{timing[key][p]:.2f}" for p in ("p50", "p95"))
                    for key in ("ttft_ms", "llm_prefill_ms", "partition_ms")),
            f"{timing['decode_ms_per_token']:.2f}", f"{timing['peak_cuda_allocated_mib']:.1f}",
            f"{timing['mean_downstream_visual_kv']:.2f}")


def render(summary):
    lines = ["# Stage 5B-1 · QuadMass (Uniform L0 + cap24)", "",
             "Primary QuadMass uses clean question and assistant-trigger queries, uniform normalized "
             "pre-RoPE Layer-0 head scores, Triton Ward at β=0.5, unweighted residual centroids, "
             "and FP32 FlexAttention log-multiplicity bias. The matched K is rounded up. Kb is "
             "capped at 24 and leaves at least one anchor. A zero residual budget retains K exact anchors.", "",
             "Qwen2.5-VL-7B-Instruct ran in BF16 with use_kernels=False on two RTX 4090s. "
             "Six Stage 5A comparison runs are read from the original SHA-256-verified shards. "
             "The Full reference is shared at both retentions.", "",
             "All 12,849 official questions are included. Scores are percentages. "
             "DocVQA uses ANLS and the Stage 5A question, page and source-document exclusions. "
             "TextVQA uses the upstream consensus score and includes direct count/3 as a secondary column. "
             "Intervals use paired percentile bootstrap with 1,000 image or document-cluster resamples and seed 42.", "",
             "## Three-benchmark macro", "",
             "The macro weights the three full official splits equally. The six-cell column weights "
             "both retentions equally.", ""]
    table(lines, ("Method", "20%", "10%", "Six-cell"),
          ((name, *(f"{cell[key]:.3f}" for key in ("20_pct", "10_pct", "six_cell_pct")))
           for name, cell in summary["macro_averages"].items()))
    lines += ["## Block A · Official benchmarks", "",
              "Synchronized batch-one timings use the Stage 5A boundaries. TTFT includes image preparation "
              "and the first token. LLM prefill includes Layer-0 scoring and merging. CUDA-event partition "
              "time covers the partition/merge interval. Decode reports the aggregate follow-up token cost. "
              "Peak MiB is maximum PyTorch allocated memory.", ""]
    for dataset, result in summary["block_a"].items():
        for retention, values in result["budgets"].items():
            lines += [f"### {dataset} · {retention}%", ""]
            views = list(result["subset_rows"])
            columns = views + (["Count/3"] if dataset == "TextVQA" else [])
            table(lines, ("Method", *columns), ((name, *(f"{score:.3f}" for score in (
                list(stat["scores_pct"].values()) + ([stat["count_over_3_pct"]] if dataset == "TextVQA" else []))))
                for name, stat in values["methods"].items()))
            table(lines, ("QuadMass minus", "View", "Delta pp", "95% CI pp", "Clusters"),
                  ((method, view, *format_ci(ci)) for method, tests in values["quadmass_minus_baseline"].items()
                   for view, ci in tests.items()))
            table(lines, ("Method", "TTFT ms p50 / p95", "LLM prefill ms p50 / p95", "Partition ms p50 / p95",
                          "Decode ms/token", "Peak MiB", "Mean visual KV downstream"),
                  (timing_row(name, stat) for name, stat in values["methods"].items()))
    if not summary["block_b"]:
        return "\n".join(lines)

    lines += ["## Block B · ChartQA test ablations", "",
              "Each comparison is paired on the same 2,500 questions. The HAWK plug-in uses the same "
              "pre-RoPE HAWK head weights, query span and ranking function as the HAWK baseline. "
              "Pure Ward uses all K residual groups with β=0.5. Midpoint bisection splits the largest eligible "
              "spatial cell and skips empty residual cells. Unbounded γ=0.8 uses Ka=floor(0.8K).", ""]
    for retention, budget in summary["block_b"].items():
        lines += [f"### {retention}%", ""]
        table(lines, ("Method", "Overall", "Human", "Augmented", "Delta vs QuadMass pp", "95% CI pp"), (
            (name, *(f"{stat['scores_pct'][subset]:.3f}" for subset in ("Overall", "Human", "Augmented")),
             *(format_ci(budget["ablation_minus_quadmass"][name])[:2] if name != PRIMARY else ("—", "—")))
            for name, stat in budget["methods"].items()))
        table(lines, ("Paired comparison", "Delta pp", "95% CI pp", "Clusters"),
              ((f"{PLUGIN} minus HAWK", *format_ci(budget["hawk_plugin_minus_hawk"])),
               ("Bias on minus bias off", *format_ci(budget["mass_bias_on_minus_off"]))))

    diag = summary["block_c"]
    lines += ["## Block C · Mechanism and figure assets", "",
              "The probe uses 128 distinct ChartQA images, with 64 human and 64 augmented examples. "
              "The final-trigger visual mass is averaged across heads. Drift is the per-example absolute "
              "difference from the matching Full run. Attention output error is relative L2 on the "
              "concatenated heads before the output projection.", ""]
    for retention, result in diag["budgets"].items():
        layers = [str(layer) for layer in diag["layers"]]
        lines += [f"### {retention}%", ""]
        table(lines, ("Method", *(f"L{layer} mass / drift" for layer in layers), "L0 rel. L2"),
              ((name, *(f"{by_layer[layer]['mean_visual_mass']:.5f} / "
                        f"{by_layer[layer]['mean_absolute_mass_drift']:.5f}" for layer in layers),
                f"{by_layer['0']['mean_relative_l2']:.5f}") for name, by_layer in result["methods"].items()))
        bounds = result["theorem1_bounds"]
        lines += [f"Theorem 1 bounds checked in FP64 on {bounds['group_head_pairs']:,} real group–head pairs. "
                  f"Maximum log-mass and value-bound violations were {bounds['max_log_bound_violation']:.2e} "
                  f"and {bounds['max_value_bound_violation']:.2e} respectively. The bound check uses Full "
                  "post-RoPE keys and values grouped by the extracted QuadMass residual rectangles. "
                  "End-to-end drift uses the deployed hidden-centroid and centroid-position implementation.", ""]
    lines += ["### Primary partition statistics", "",
              "Group statistics pool actual groups across all questions. Residual variance is the mean "
              "squared deviation per hidden coordinate from the group mean. Coherence is the norm of the "
              "mean unit hidden direction within each residual group.", ""]
    table(lines, ("Dataset", "Retention", "Mean group mass", "Singleton %", "Max group mass", "Mean residual mass",
                  "Residual variance", "Residual coherence"),
          ((dataset, retention, f"{cell['mean_group_mass']:.3f}", f"{100*cell['singleton_fraction']:.2f}",
            cell["max_group_mass"], f"{cell['mean_residual_group_mass']:.3f}",
            f"{cell['mean_residual_group_variance']:.5f}", f"{cell['mean_residual_group_coherence']:.5f}")
           for dataset, budgets in diag["partition_statistics"].items() for retention, cell in budgets.items()))
    for asset in diag["qualitative_assets"]:
        lines.append(f"- {asset['dataset']} `{asset['id']}` · [Original PNG](qualitative/{asset['image']}) · "
                     f"[Exact anchors, rectangles and answers](qualitative/{asset['metadata']})")
    return "\n".join(lines) + "\n"


def main(primary_only):
    hashes = verified_baseline_hashes()
    block_a, block_b, partitions = primary_and_ablations(not primary_only)
    questions = sum(dataset["questions"] for dataset in block_a.values())
    primary_rows, ablation_rows = questions * 2, 0 if primary_only else 2500 * 2 * len(ABLATIONS)
    summary = {"status": "BLOCK_A_COMPLETE" if primary_only else "COMPLETE", "questions": questions,
               "primary_prediction_rows": primary_rows, "ablation_prediction_rows": ablation_rows,
               "reused_stage_5a_prediction_rows": questions * 11,
               "missing_rows": 0, "nonfinite_values": 0, "physical_kv_layers_verified_per_prediction": 28,
               "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "paired": True},
               "stage_5a_prediction_sha256": hashes, "protocol": load(OUT / "run_provenance.json"),
               "block_a": block_a, "macro_averages": macro_averages(block_a), "block_b": block_b}
    if not primary_only:
        diag = load(OUT / "mechanistic_diag.json")
        assert diag["images"] == 128 and diag["subsets"] == {"human": 64, "augmented": 64}
        assert len(diag["qualitative_assets"]) == 3
        diag["partition_statistics"] = partitions
        write_json(OUT / "mechanistic_diag.json", diag)
        summary["block_c"] = diag
        summary["mechanistic_diag_sha256"] = checksum(OUT / "mechanistic_diag.json")
    else:
        summary["partition_statistics"] = partitions
    stem = "block_a_verified" if primary_only else "stage_5b1_summary"
    write_json(OUT / f"{stem}.json", summary)
    report = OUT / ("block_a_verified.md" if primary_only else "stage_5b1_report.md")
    tmp = report.with_suffix(".tmp")
    tmp.write_text(render(summary), encoding="utf-8")
    tmp.replace(report)
    if not primary_only:
        files = [OUT / name for name in ("stage_5b1_summary.json", "stage_5b1_report.md", "mechanistic_diag.json",
                                        "gpu_status.json", "run_provenance.json")]
        files += sorted((OUT / "qualitative").iterdir()) + sorted(OUT.glob("*.jsonl"))
        assert len(files) == 49 and len(list((OUT / "qualitative").glob("*.png"))) == 3
        delivery = OUT / "delivery_sha256.txt"
        tmp = delivery.with_suffix(".tmp")
        tmp.write_text("".join(f"{checksum(path)}  {path.relative_to(OUT).as_posix()}\n" for path in files),
                       encoding="ascii")
        tmp.replace(delivery)
    print(f"{summary['status']}: {primary_rows + ablation_rows:,} new verified predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only", action="store_true")
    main(parser.parse_args().primary_only)
