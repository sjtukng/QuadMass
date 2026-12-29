"""Validate complete Stage 5A shards and report paired, cluster-bootstrap results."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np

from quadmass_chartqa import relaxed_correct, write_json
from run_main_7b import CELLS, METHODS, docvqa_score, log_rows, rows_path, textvqa_scores, verify_kv
from stage_main_7b import DATASETS, OUT, ROOT, checksum, load

SEED = 42
RESAMPLES = 1000


def load_dataset(dataset):
    index_path = OUT / f"{dataset}_index.json"
    manifest = load(OUT / f"{dataset}_manifest.json")
    assert checksum(index_path) == manifest["index_sha256"]
    index = load(index_path)
    source_dir = ROOT / dataset
    for file in manifest["parquet"]:
        assert checksum(source_dir / file["file"]) == file["sha256"]
    assert len(index) == manifest["rows"] == DATASETS[dataset][2]
    return index, manifest


def assert_score(dataset, row):
    pred, labels = row["prediction"], row["labels"]
    if dataset == "ChartQA":
        score = float(any(relaxed_correct(pred, label) for label in labels))
        assert score == row["correct"]
    elif dataset == "TextVQA":
        score, direct = textvqa_scores(pred, labels)
        assert score == row["score"] and direct == row["score_count_over_3"]
    else:
        score = docvqa_score(pred, labels)
        assert score == row["score"]
    assert 0 <= score <= 1
    return score


def matched_rows(dataset, index):
    groups = {}
    gpus = load(OUT / "run_provenance.json")["gpus"]
    shard_maps = [{item["id"]: item for item in index[shard::2]} for shard in range(2)]
    for retention, method in CELLS:
        found = {}
        for shard, expected in enumerate(shard_maps):
            count = 0
            for row in log_rows(rows_path(dataset, retention, method, shard)):
                qid = row["id"]
                assert qid in expected and qid not in found, (dataset, retention, method, shard, qid)
                assert row["dataset"] == dataset and row["retention_pct"] == retention
                assert row["method"] == method and row["shard"] == shard and row["gpu"] == gpus[shard]
                assert all(row[key] == expected[qid][key] for key in ("cluster", "subset"))
                assert row["input_visual_tokens"] == expected[qid]["visual_tokens"]
                verify_kv(row, retention, method)
                assert 1 <= len(row["generated_ids"]) <= 16
                assert row["decode_steps"] == len(row["generated_ids"]) - 1
                assert row["ttft_ms"] >= row["llm_prefill_ms"] > 0
                assert row["peak_cuda_allocated_mib"] > 0
                assert row["decode_ms"] >= 0 and row["partition_ms"] >= 0
                assert row["decode_ms_per_token"] == (row["decode_ms"] / row["decode_steps"]
                                                       if row["decode_steps"] else 0.0)
                json.dumps(row, allow_nan=False)
                row["audit_score"] = assert_score(dataset, row)
                found[qid] = row
                count += 1
            assert count == len(expected), (dataset, retention, method, shard, count, len(expected))
        groups[retention, method] = [found[item["id"]] for item in index]
    full = groups[100, "Full"]
    for rows in groups.values():
        for reference, row in zip(full, rows, strict=True):
            assert row["labels"] == reference["labels"] and row["query"] == reference["query"]
            assert row["text_tokens"] == reference["text_tokens"]
    return groups


def subsets(dataset, index, manifest):
    if dataset == "ChartQA":
        views = {"Overall": list(range(len(index))),
                 **{name.capitalize(): [i for i, item in enumerate(index) if item["subset"] == name]
                    for name in ("human", "augmented")}}
        overlap = set(manifest["phase4_matching_pixel_question_ids"])
        if overlap:
            views[f"Pilot-image-held-out {len(index) - len(overlap):,}"] = [
                i for i, item in enumerate(index) if item["id"] not in overlap]
        return views
    if dataset == "TextVQA":
        return {"Full 5,000": list(range(len(index)))}
    qids = set(manifest["phase4_question_overlap_ids"])
    pages = set(manifest["phase4_page_overlap_ids"])
    documents = {item["cluster"] for item in index if item["id"] in pages}
    document_held_out = [i for i, item in enumerate(index) if item["cluster"] not in documents]
    return {"Full Official 5,349": list(range(len(index))),
            "Question-held-out 5,285": [i for i, item in enumerate(index) if item["id"] not in qids],
            f"Page-held-out {len(index) - len(pages):,}": [
                i for i, item in enumerate(index) if item["id"] not in pages],
            f"Source-document-held-out {len(document_held_out):,}": document_held_out}


def cluster_bootstrap(indices, index, left, right):
    clusters = [index[i]["cluster"] for i in indices]
    _, inverse, counts = np.unique(clusters, return_inverse=True, return_counts=True)
    assert len(counts) and np.all(counts > 0)
    delta = left[indices] - right[indices]
    sums = np.bincount(inverse, weights=delta)
    draw = np.random.default_rng(SEED).integers(len(counts), size=(RESAMPLES, len(counts)))
    paired = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    low, high = np.quantile(paired, [0.025, 0.975])
    return {"delta_pp": 100 * float(delta.mean()), "ci95_pp": [100 * float(low), 100 * float(high)],
            "questions": len(indices), "clusters": len(counts)}


def percentiles(values):
    p50, p95 = np.percentile(values, [50, 95])
    assert isfinite(p50) and isfinite(p95)
    return {"p50": float(p50), "p95": float(p95)}


def speed(rows):
    timing = {key: percentiles([row[key] for row in rows])
              for key in ("ttft_ms", "llm_prefill_ms", "partition_ms")}
    decode = [row for row in rows if row["decode_steps"]]
    assert decode
    return {**timing, "decode_ms_per_token": sum(row["decode_ms"] for row in decode)
            / sum(row["decode_steps"] for row in decode),
            "decode_ms_per_token_per_question": percentiles([row["decode_ms_per_token"] for row in decode]),
            "decode_steps": sum(row["decode_steps"] for row in decode), "questions_with_decode": len(decode),
            "peak_cuda_allocated_mib": max(row["peak_cuda_allocated_mib"] for row in rows),
            "mean_downstream_visual_kv": float(np.mean([row["visual_tokens_downstream"] for row in rows])),
            "mean_all_layer_visual_kv_sum": float(np.mean([sum(row["cache_visual_by_layer"]) for row in rows])),
            "mean_visual_kv_by_layer": np.mean([row["cache_visual_by_layer"] for row in rows], axis=0).tolist(),
            "flex_cold_retimed": sum(row["flex_recompiled_and_retimed"] for row in rows)}


def analyze(dataset):
    index, manifest = load_dataset(dataset)
    groups = matched_rows(dataset, index)
    views = subsets(dataset, index, manifest)
    scores = {}
    stats = {}
    for cell, rows in groups.items():
        scores[cell] = np.asarray([row["audit_score"] for row in rows], dtype=np.float64)
        stats[cell] = speed(rows)
    report = {}
    for retention in (20, 10):
        methods, comparisons = {}, {}
        hawk, full = stats[retention, "HAWK"]["ttft_ms"], stats[100, "Full"]["ttft_ms"]
        for name in METHODS:
            cell = (100 if name == "Full" else retention, name)
            result = stats[cell].copy()
            result["scores_pct"] = {view: 100 * float(scores[cell][ids].mean()) for view, ids in views.items()}
            if dataset == "TextVQA":
                result["requested_count_over_3_pct"] = 100 * float(np.mean([
                    row["score_count_over_3"] for row in groups[cell]]))
            result["ttft_ratio_to_full"] = {p: result["ttft_ms"][p] / full[p] for p in full}
            result["ttft_ratio_to_hawk"] = {p: result["ttft_ms"][p] / hawk[p] for p in hawk}
            methods[name] = result
            if name != "QuadMass":
                comparisons[name] = {view: cluster_bootstrap(ids, index, scores[retention, "QuadMass"], scores[cell])
                                     for view, ids in views.items()}
                if dataset == "TextVQA":
                    direct = [np.asarray([row["score_count_over_3"] for row in groups[method_cell]])
                              for method_cell in ((retention, "QuadMass"), cell)]
                    comparisons[name]["Count/3 Full 5,000"] = cluster_bootstrap(
                        views["Full 5,000"], index, *direct)
        report[str(retention)] = {"methods": methods, "quadmass_vs": comparisons}
    rows = sum(len(group) for group in groups.values())
    assert rows == 11 * len(index)
    result = {"dataset": dataset, "dataset_rows": len(index), "prediction_rows": rows,
              "missing_rows": 0, "nonfinite_values": 0, "physical_kv_layers_verified_per_row": 28,
              "subset_rows": {key: len(ids) for key, ids in views.items()}, "budgets": report}
    write_json(OUT / f"{dataset}_summary.json", result)
    for retention, budget in report.items():
        scores_line = " | ".join(f"{name} " + "/".join(f"{x:.2f}" for x in method["scores_pct"].values())
                                 for name, method in budget["methods"].items())
        print(f"{dataset} {retention}% ({'/'.join(views)}): {scores_line}", flush=True)
    return result, manifest


def line(*cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def render(summary):
    gate_note = ""
    if "sanity_gate_correction" in summary:
        gate_note = (" The earlier gate applied the band to the upstream score. The gate correction "
                     "reused the same 50 predictions and preserved the scoring and generation code.")
    lines = ["# Stage 5A · Qwen2.5-VL-7B-Instruct", "",
             f"evaluation host evaluated {summary['questions']:,} questions and recorded "
             f"{summary['prediction_rows']:,} predictions on two RTX 4090s. "
             "Every row passed physical key and value length checks on all 28 decoder layers.",
             "",
             "The Full run is shared across both retention tables. TextVQA uses upstream "
             "leave-one-annotator-out VQA consensus and also reports the requested direct count/3 score. "
             "DocVQA reports exclusions for the 64 pilot questions, all questions on matching "
             "pilot pages or identical page pixels, and all questions from their source documents.",
             "",
             "ChartQA includes its complete official test split. The additional pilot-image-held-out "
             "column, when present, excludes any test questions whose chart pixels match a Phase 4 pilot image.",
             "",
             "TextVQA used no supplied OCR. The seed-42 50-question Full check scored "
             f"{summary['textvqa_sanity']['upstream_vqa']:.2%} upstream and "
             f"{summary['textvqa_sanity']['requested_count_over_3']:.2%} with direct count/3. "
             "The requested direct count/3 score met the 80–86% sanity band." + gate_note,
             "",
             "Accuracy and ANLS are percentages. CIs are paired percentile intervals from "
             "1,000 resamples of whole image clusters for ChartQA and TextVQA and whole source "
             "document clusters for DocVQA, using seed 42. Differences are in percentage points.",
             "",
             "Timing is synchronized batch-one. TTFT starts before image processing and ends "
             "with the first generated token. LLM prefill includes selection and first-token "
             "argmax. Partition is the CUDA-event selection/merge interval. "
             "Decode ms/token divides measured follow-up decoding time by the follow-up token count, "
             "including EOS where generated. VRAM is maximum PyTorch CUDA allocated MiB. "
             "KV counts exclude text and generated tokens.", ""]
    for dataset, result in summary["datasets"].items():
        for retention, values in result["budgets"].items():
            view_names = list(result["subset_rows"])
            score_columns = view_names + (["Count/3"] if dataset == "TextVQA" else [])
            lines += [f"## {dataset} · {retention}%", "", line("Method", *score_columns),
                      line(*(["---"] * (1 + len(score_columns))))]
            for name, stat in values["methods"].items():
                scores = list(stat["scores_pct"].values())
                if dataset == "TextVQA":
                    scores.append(stat["requested_count_over_3_pct"])
                lines.append(line(name, *(f"{score:.3f}" for score in scores)))
            lines += ["", line("QuadMass minus", "Subset", "Δ pp", "95% CI (pp)", "Clusters"),
                      line(*(["---"] * 5))]
            for baseline, views in values["quadmass_vs"].items():
                for view, ci in views.items():
                    low, high = ci["ci95_pp"]
                    lines.append(line(baseline, view, f"{ci['delta_pp']:+.3f}",
                                      f"[{low:+.3f}, {high:+.3f}]", ci["clusters"]))
            lines += ["", line("Method", "TTFT ms p50 / p95", "TTFT / Full p50 / p95",
                               "TTFT / HAWK p50 / p95", "LLM prefill ms p50 / p95",
                               "Partition ms p50 / p95", "Decode ms/token", "Peak MiB",
                               "Mean downstream KV", "Mean all-layer KV sum"),
                      line(*(["---"] * 10))]
            for name, stat in values["methods"].items():
                timings = [" / ".join(f"{stat[key][p]:.3f}" for p in ("p50", "p95"))
                           for key in ("ttft_ms", "ttft_ratio_to_full", "ttft_ratio_to_hawk",
                                       "llm_prefill_ms", "partition_ms")]
                lines.append(line(name, *timings, f"{stat['decode_ms_per_token']:.3f}",
                                  f"{stat['peak_cuda_allocated_mib']:.1f}",
                                  f"{stat['mean_downstream_visual_kv']:.2f}",
                                  f"{stat['mean_all_layer_visual_kv_sum']:.2f}"))
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASETS))
    args = parser.parse_args()
    if args.dataset:
        analyze(args.dataset)
        return
    results, manifests = {}, {}
    for name in DATASETS:
        results[name], manifests[name] = analyze(name)
        if name in ("ChartQA", "DocVQA"):
            pilot_name = f"{name.lower()}_val64_ids.json"
            phases = ("quadmass_pilot", "quadmass_pilot_v2", "quadmass_pilot_v3")
            pilot_paths = [Path("results") / phase / pilot_name for phase in phases
                           if name == "ChartQA" or phase != "quadmass_pilot"]
            digests = {str(path): checksum(path) for path in pilot_paths}
            assert len(set(digests.values())) == 1
            manifests[name]["phase4_pilot_manifests_sha256"] = digests
        manifests[name]["prediction_log_sha256"] = {
            path.name: checksum(path)
            for retention, method in CELLS for shard in range(2)
            for path in (rows_path(name, retention, method, shard),)}
    sanity = load(OUT / "TextVQA_sanity_50.json")
    assert sanity["passed"] and sanity["rows"] == 50
    summary = {"status": "COMPLETE", "questions": sum(item["dataset_rows"] for item in results.values()),
               "prediction_rows": sum(item["prediction_rows"] for item in results.values()),
               "protocol": load(OUT / "run_provenance.json"), "textvqa_sanity": sanity,
               "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES,
               "analysis_sha256": checksum(Path(__file__)),
               "datasets": results}
    initial = OUT / "run_provenance_before_sanity_gate_fix.json"
    if initial.exists():
        summary["sanity_gate_correction"] = {
            "previous_run_provenance": load(initial),
            "previous_sanity_check": load(OUT / "TextVQA_sanity_50_before_gate_fix.json"),
        }
    assert summary["questions"] == 12849 and summary["prediction_rows"] == 141339
    write_json(OUT / "dataset_manifests_sha256.json", manifests)
    report = OUT / "main_7b_report.md"
    temp = report.with_suffix(".tmp")
    temp.write_text(render(summary), encoding="utf-8")
    temp.replace(report)
    write_json(OUT / "main_7b_summary.json", summary)
    for path in (OUT / "main_7b_summary.json", report, OUT / "dataset_manifests_sha256.json"):
        print(f"{checksum(path)}  {path.name}", flush=True)


if __name__ == "__main__":
    main()
