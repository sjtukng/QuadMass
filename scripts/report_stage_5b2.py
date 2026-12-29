"""Verify matched Stage 5B-2 prediction logs and build the manuscript tables."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from run_stage_5b2 import BASE, CELLS, DATASETS, MODELS, OUT, rows_path, verify_row
import run_stage_5b1 as stage1
from report_main_7b import RESAMPLES, SEED, assert_score, load_dataset, matched_rows, speed, subsets
from report_stage_5b1 import format_ci, score_array, stage_groups, table
from run_main_7b import log_rows, rows_path as stage5a_path
from stage_main_7b import checksum, load
from quadmass_chartqa import write_json


def prior_hashes():
    def checked_manifest(directory, required):
        manifest = directory / "delivery_sha256.txt"
        hashes = dict((name, sha) for sha, name in (line.split() for line in manifest.read_text().splitlines()))
        for name in required:
            assert checksum(directory / name) == hashes[name], name
        return hashes

    checked_manifest(BASE, ("dataset_manifests_sha256.json",))
    before = load(BASE / "dataset_manifests_sha256.json")
    stage5a = {name: sha for dataset in DATASETS
               for name, sha in before[dataset]["prediction_log_sha256"].items()}
    wanted = [stage1.shard_path(dataset, r, "QuadMass", shard).name for dataset in DATASETS
              for r in (20, 10) for shard in range(2)]
    stage5b1 = checked_manifest(stage1.OUT, wanted)
    assert len(stage5a) == 44
    for name, sha in stage5a.items():
        assert checksum(BASE / name) == sha, name
    return stage5a, {name: stage5b1[name] for name in wanted}


def new_rows(block, dataset, index, hashes):
    shards = [{item["id"]: item for item in index[shard::2]} for shard in range(2)]
    groups = {}
    for retention, name in CELLS[block]:
        found = {}
        for shard, expected in enumerate(shards):
            path = rows_path(block, dataset, retention, name, shard)
            for row in log_rows(path):
                qid = row["id"]
                assert qid not in found, path
                verify_row(row, expected[qid], dataset, shard, retention, name, MODELS[block][1])
                json.dumps(row, allow_nan=False)
                row["audit_score"] = assert_score(dataset, row)
                found[qid] = row
            assert expected.keys() <= found.keys(), (path, len(expected.keys() - found.keys()))
            hashes[str(path)] = checksum(path)
        assert len(found) == len(index)
        groups[retention, name] = [found[item["id"]] for item in index]
    return groups


def paired_bootstrap(views, index, scores, pairs):
    """Use the same resampled image clusters for every method in a view."""
    differences = {f"{left[0]}:{left[1]} vs {right[0]}:{right[1]}": {} for left, right in pairs}
    intervals = {cell: {} for cell in scores}
    for view, ids in views.items():
        count = len(ids)
        _, inverse, sizes = np.unique([index[i]["cluster"] for i in ids], return_inverse=True, return_counts=True)
        n = len(sizes)
        draws = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
        divisor = sizes[draws].sum(axis=1)
        means, samples = {}, {}
        for cell, values in scores.items():
            values = values[ids]
            means[cell] = 100 * float(values.mean())
            group_sums = np.bincount(inverse, weights=values)
            samples[cell] = 100 * group_sums[draws].sum(axis=1) / divisor
            intervals[cell][view] = np.quantile(samples[cell], [0.025, 0.975]).tolist()
        for left, right in pairs:
            key = f"{left[0]}:{left[1]} vs {right[0]}:{right[1]}"
            differences[key][view] = {"delta_pp": means[left] - means[right], "questions": count,
                                      "clusters": n, "ci95_pp": np.quantile(samples[left] - samples[right],
                                                                            [0.025, 0.975]).tolist()}
    return intervals, differences


def cell_stats(rows, views, scores, intervals, layers, source):
    profiles = {}
    for when in ("prefill", "final"):
        lengths = np.asarray([row[f"{when}_key_lengths"] for row in rows])
        assert lengths.shape == (len(rows), layers)
        profiles[when] = {"min_by_layer": lengths.min(axis=0).tolist(),
                          "mean_by_layer": lengths.mean(axis=0).tolist(),
                          "max_by_layer": lengths.max(axis=0).tolist()}
    return {"source": source, "questions": len(rows), "timing": speed(rows),
            "scores_pct": {view: 100 * float(scores[ids].mean()) for view, ids in views.items()},
            "score_ci95_pct": intervals,
            "physical_kv": {"layers": layers, "verified_predictions": len(rows),
                            "key_and_value_lengths": profiles}}


def analyze(block, dataset, index, manifest, hashes, old_hashes):
    groups = new_rows(block, dataset, index, hashes)
    sources = dict.fromkeys(groups, "Stage 5B-2")
    if block == "D":
        old = matched_rows(dataset, index)
        prior = stage_groups(dataset, index, ("QuadMass",), old[100, "Full"])
        for cell, rows in old.items():
            if cell[1] == "QuadMass":
                continue
            groups[cell] = rows
            sources[cell] = "Stage 5A"
            for shard in range(2):
                path = stage5a_path(dataset, *cell, shard)
                hashes[str(path)] = old_hashes[0][path.name]
        groups.update(prior)
        sources.update(dict.fromkeys(prior, "Stage 5B-1"))
        for cell in prior:
            for shard in range(2):
                path = stage1.shard_path(dataset, *cell, shard)
                hashes[str(path)] = old_hashes[1][path.name]
    full = groups[100, "Full"]
    for rows in groups.values():
        for reference, row in zip(full, rows, strict=True):
            assert all(row[key] == reference[key] for key in ("query", "labels", "text_tokens"))
    ordered = [(100, "Full")] + [cell for r in (50, 20, 10) for cell in groups if cell[0] == r]
    views = subsets(dataset, index, manifest)
    scores = {cell: score_array(groups[cell]) for cell in ordered}
    # Include all Block D pairs for comparisons across the retention frontier.
    primary = [((r, "QuadMass"), cell) for r in (50, 20, 10) if (r, "QuadMass") in scores
               for cell in ordered if cell == (100, "Full") or (cell[0] == r and cell[1] != "QuadMass")]
    pairs = primary.copy()
    if block == "D":
        seen = {frozenset(pair) for pair in pairs}
        pairs.extend(pair for pair in combinations(ordered, 2) if frozenset(pair) not in seen)
    intervals, paired = paired_bootstrap(views, index, scores, pairs)
    layers = MODELS[block][1]
    stats = {cell: cell_stats(groups[cell], views, scores[cell], intervals[cell], layers, sources[cell])
             for cell in ordered}
    overall = next(iter(views))
    if dataset == "TextVQA":
        direct = {cell: score_array(groups[cell], "score_count_over_3") for cell in ordered}
        direct_ci, direct_pairs = paired_bootstrap(views, index, direct, pairs)
        for cell in ordered:
            stats[cell]["count_over_3_pct"] = 100 * float(direct[cell].mean())
            stats[cell]["count_over_3_ci95_pct"] = direct_ci[cell][overall]
        for key in paired:
            paired[key]["Count/3 Full 5,000"] = direct_pairs[key][overall]
    if block == "D":
        points = {cell: (value["timing"]["ttft_ms"]["p50"], value["scores_pct"][overall])
                  for cell, value in stats.items()}
        for cell, (ms, accuracy) in points.items():
            stats[cell]["pareto_frontier"] = not any(t <= ms and a >= accuracy and (t < ms or a > accuracy)
                                                    for t, a in points.values())
    budgets = {}
    for retention, method in ordered:
        budgets.setdefault(str(retention), {})[method] = stats[retention, method]
    assert len(stats) == (16 if block == "D" else 11)
    assert len(paired) == (120 if block == "D" else 10)
    assert sum(value["questions"] for value in stats.values()) == len(stats) * len(index)
    print(f"Block {block} {dataset}: {len(stats) * len(index):,} predictions, {layers}/{layers} layers", flush=True)
    return {"dataset_rows": len(index), "split": manifest["split"], "overall_view": overall,
            "subset_rows": {view: len(ids) for view, ids in views.items()}, "prediction_rows": len(stats) * len(index),
            "missing_rows": 0, "physical_kv_verified_predictions": len(stats) * len(index),
            "physical_kv_layers_verified_per_prediction": layers, "budgets": budgets,
            "paired_bootstrap": paired, "quadmass_comparisons": [f"{r}:{m} vs {s}:{b}"
                                                                for (r, m), (s, b) in primary]}


def timing_pair(timing, metric):
    return " / ".join(f"{timing[metric][p]:.2f}" for p in ("p50", "p95"))


def render(summary):
    lines = ["# Stage 5B-2", "",
             "QuadMass uses Uniform L0 + cap24, with clean question and assistant-trigger queries, "
             "uniform head aggregation, uniform residual centroids and log-mass attention bias. "
             "The retained budget is `ceil(retention × HW)`. The residual budget is `min(floor(K/5), 24, K−1)`.",
             "",
             "TextVQA uses the official leave-one-annotator-out VQA score. The count/3 variant is in the JSON. "
             "Confidence intervals resample image clusters with replacement (1,000 draws, seed 42). "
             "TTFT is synchronized at batch size 1. Decode ms/token is weighted by generated follow-up tokens. "
             "Peak memory is the maximum PyTorch CUDA allocation across predictions.", ""]
    for block, title in (("D", "7B accuracy–latency frontier"), ("E", "3B zero-calibration transfer")):
        if f"block_{block}" not in summary:
            continue
        lines.extend((f"## Block {block} — {title}", ""))
        if block == "D":
            lines.extend(("Full and the four 20%/10% baselines come from Stage 5A. QuadMass 20%/10% comes "
                          "from Stage 5B-1. The 50% points are new measurements. The frontier uses overall "
                          "accuracy and TTFT p50. Timing was collected across those stages.", ""))
        else:
            lines.extend(("The cached 3B model has 36 decoder layers and 16 query heads. "
                          "HAWK's published 28-head weights are specific to the 7B model. L0-Uniform-TopK "
                          "selects K anchors using the same online score, with no merging or mass bias. "
                          "The 3B QuadMass prefill uses FlexAttention with `BLOCK_M=64` to fit RTX 4090 "
                          "shared memory. The score modifier, masking, and decode configuration are inherited.", ""))
        for dataset, result in summary[f"block_{block}"]["datasets"].items():
            questions = result["dataset_rows"]
            overall = result["overall_view"]
            lines.extend((f"### {dataset} {result['split']} ({questions:,} questions)", ""))
            rows = []
            for retention, methods in result["budgets"].items():
                for name, value in methods.items():
                    timing = value["timing"]
                    acc = value["scores_pct"][overall]
                    low, high = value["score_ci95_pct"][overall]
                    row = (f"{retention}%", name, f"{acc:.2f} [{low:.2f}, {high:.2f}]",
                           *(timing_pair(timing, metric) for metric in ("ttft_ms", "llm_prefill_ms", "partition_ms")),
                           f"{timing['decode_ms_per_token']:.2f}", f"{timing['peak_cuda_allocated_mib']:.1f}",
                           f"{timing['mean_downstream_visual_kv']:.2f}", value["physical_kv"]["layers"])
                    rows.append(row + (("Yes" if value["pareto_frontier"] else "—",) if block == "D" else ()))
            headers = ("Retention", "Method", "Accuracy % [95% CI]", "TTFT p50 / p95 ms",
                       "LLM prefill p50 / p95 ms", "Partition p50 / p95 ms", "Decode ms/token",
                       "Peak MiB", "Mean downstream visual KV", "KV layers verified")
            table(lines, headers + (("Frontier",) if block == "D" else ()), rows)
            table(lines, ("QuadMass retention", "Comparator", "Δ pp", "Paired 95% CI (pp)", "Image clusters"),
                  ((f"{left.split(':')[0]}%", f"{right.split(':', 1)[1]} ({right.split(':')[0]}%)",
                    *format_ci(result["paired_bootstrap"][pair][overall]))
                   for pair in result["quadmass_comparisons"] for left, right in [pair.split(" vs ")]))
    return "\n".join(lines) + "\n"


def main(blocks):
    old_hashes = prior_hashes() if "D" in blocks else None
    provenance = load(OUT / "run_provenance.json")
    summary = {"bootstrap": {"seed": SEED, "resamples": RESAMPLES, "unit": "image cluster",
                             "confidence_level": 0.95, "interval": "paired percentile"},
               "missing_rows": 0, "nonfinite_values": 0, "run_provenance": provenance}
    resume_status = OUT / "gpu_status_resume.json"
    if resume_status.exists():
        summary["resume_gpu_preflight"] = load(resume_status)
    manifests = {"datasets": {}, "prediction_log_sha256": {}}
    for dataset in DATASETS:
        index, manifest = load_dataset(dataset)
        manifests["datasets"][dataset] = manifest
        for block in blocks:
            result = summary.setdefault(f"block_{block}", {"model": provenance["models"][block], "datasets": {}})
            result["datasets"][dataset] = analyze(block, dataset, index, manifest,
                                                   manifests["prediction_log_sha256"], old_hashes)
    for block in blocks:
        datasets = summary[f"block_{block}"]["datasets"]
        assert sum(result["prediction_rows"] for result in datasets.values()) == (120000 if block == "D" else 82500)
    if len(blocks) == 1:
        prefix = f"block_{blocks[0].lower()}_verified"
    else:
        prefix = "stage_5b2"
        assert len(manifests["prediction_log_sha256"]) == 108
        manifests["reporter_sha256"] = checksum(Path(__file__))
        write_json(OUT / "dataset_manifests_sha256.json", manifests)
    summary_path = OUT / (f"{prefix}.json" if len(blocks) == 1 else f"{prefix}_summary.json")
    report_path = OUT / (f"{prefix}.md" if len(blocks) == 1 else f"{prefix}_report.md")
    write_json(summary_path, summary)
    tmp = report_path.with_suffix(".tmp")
    tmp.write_text(render(summary), encoding="utf-8")
    tmp.replace(report_path)
    if len(blocks) == 2:
        files = (summary_path, report_path, OUT / "dataset_manifests_sha256.json",
                 OUT / "gpu_status.json", OUT / "run_provenance.json")
        tmp = OUT / "delivery_sha256.tmp"
        tmp.write_text("".join(f"{checksum(path)}  {path.name}\n" for path in files), encoding="ascii")
        tmp.replace(OUT / "delivery_sha256.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", choices=tuple(CELLS))
    args = parser.parse_args()
    main((args.block,) if args.block else tuple(CELLS))
