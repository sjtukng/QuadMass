"""Measure final-trigger attention and extract verified Stage 5B-1 figure inputs."""

import argparse
from collections import Counter
from dataclasses import replace
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from math import fsum
import os
import random
import subprocess
import sys

from PIL import Image
import torch

from run_stage_5b1 import (BASE, OUT, PRIMARY, RETENTIONS, SUFFIX, gpu_preflight, load,
                           log_rows, make_benchmark, official_index, plan, read_examples,
                           shard_path, write_json)
from quadmass_qwen import ALL_ATTENTION_FUNCTIONS, METHODS, pilot_attention, repeat_kv
from report_main_7b import assert_score, subsets
from run_main_7b import docvqa_score, rows_path

LAYERS = (0, 7, 14, 21, 27)
MASS_METHODS = ("Full", PRIMARY, "no_mass_bias", "HAWK", "FastV", "DivPrune")
ERROR_METHODS = (PRIMARY, "no_mass_bias", "anchors_only_no_merge", "HAWK", "UniformPool+LogMass",
                 "FastV", "DivPrune")


def sample_chartqa():
    index, _ = official_index("ChartQA")
    rng = random.Random(42)
    seen, selected = set(), []
    for subset in ("human", "augmented"):
        candidates = [item for item in index if item["subset"] == subset]
        rng.shuffle(candidates)
        count = 0
        for item in candidates:
            if item["cluster"] in seen:
                continue
            selected.append(item)
            seen.add(item["cluster"])
            count += 1
            if count == 64:
                break
        assert count == 64
    assert len(selected) == len(seen) == 128
    return selected


class AttentionProbe:
    def __init__(self, bench):
        self.pilot = bench.pilot
        self.layers = {id(layer.self_attn): i for i, layer in enumerate(self.pilot.lm.layers)}
        ALL_ATTENTION_FUNCTIONS.register("stage_5b1_probe", self.attention)
        self.pilot.lm.config._attn_implementation = "stage_5b1_probe"

    def attention(self, module, query, key, value, attention_mask, scaling=None, mass_bias=None, **kwargs):
        output, attention = pilot_attention(module, query, key, value, attention_mask,
                                            scaling=scaling, mass_bias=mass_bias, **kwargs)
        layer = self.layers[id(module)]
        if layer in LAYERS:
            assert attention_mask is None and scaling is not None
            visual = self.n if self.method.selector == "full" or layer < self.method.cut else self.budget
            final_query = query[0, :, -1:, :].float()
            keys = repeat_kv(key, module.num_key_value_groups)[0].float()
            values = repeat_kv(value, module.num_key_value_groups)[0].float()
            scores = (final_query @ keys.transpose(-2, -1)).squeeze(1) * scaling
            if mass_bias is not None:
                scores = scores + mass_bias
            probabilities = scores.softmax(dim=-1)
            mass = probabilities[:, self.start:self.start + visual].sum(1)
            vector = output[0, -1].float().clone()
            check = (probabilities[:, None, :] @ values).squeeze(1)
            self.records[str(layer)] = (mass, vector, (check - vector).norm() / vector.norm())
            if layer == 0 and self.method.selector == "full":
                self.full_l0 = (scores[:, self.start:self.start + self.n].clone(),
                                values[:, self.start:self.start + self.n].clone())
        return output, attention

    def prefill(self, data, method):
        self.method = method
        self.start, h, w = data[2:5]
        self.n = h * w
        self.budget = (method.retention * self.n + 99) // 100
        self.records = {}
        result = self.pilot.prefill(*data[:6], method, image=data[6], clean_queries=data[7])
        keys = [layer.keys.shape[-2] for layer in result.cache.layers]
        values = [layer.values.shape[-2] for layer in result.cache.layers]
        visual = [self.n if method.selector == "full" or layer < method.cut else self.budget for layer in range(28)]
        text = data[0].shape[1] - self.n
        assert keys == values == [text + m for m in visual]
        assert len(self.records) == len(LAYERS)
        return self.records


def groups_from_packets(h, w, packets):
    anchors = sorted(packets.raster_ids[packets.anchors].tolist())
    mask = set(anchors)
    groups, rectangles = [], []
    for a, b, c, d in packets.rectangles.tolist():
        members = [y * w + x for y in range(a, b) for x in range(c, d) if y * w + x not in mask]
        assert 0 <= a < b <= h and 0 <= c < d <= w and members
        groups.append(members)
        rectangles.append([a, b, c, d, len(members)])
    covered = anchors + [i for group in groups for i in group]
    assert len(covered) == len(set(covered)) == int(packets.masses.sum())
    assert sorted(len(group) for group in groups) == sorted(packets.masses[~packets.anchors].tolist())
    return anchors, groups, rectangles


def theorem_bounds(scores, values, groups):
    """Check Theorem 1 for actual Full L0 logits/values on QuadMass residual groups."""
    max_mass, max_value = [], []
    excess_mass, excess_value = [], []
    for group in groups:
        scaled = scores[:, group].double()
        vals = values[:, group].double()
        centered = scaled - scaled.mean(1, keepdim=True)
        kappa = centered.abs().amax(1)
        log_gap = centered.logsumexp(1) - scaled.new_tensor(len(group)).log()
        deviations = vals - vals.mean(1, keepdim=True)
        value_error = (scaled.softmax(1)[:, :, None] * deviations).sum(1).norm(dim=1)
        value_bound = deviations.norm(dim=2).amax(1) * (2 * kappa).expm1()
        max_mass.append(log_gap.max())
        max_value.append(value_error.max())
        excess_mass.append(torch.maximum(-log_gap, log_gap - kappa.square() / 2).max())
        excess_value.append((value_error - value_bound).max())
    metrics = [float(torch.stack(series).max().clamp_min(0)) if series else 0.0
               for series in (max_mass, max_value, excess_mass, excess_value)]
    assert metrics[2] < 1e-10 and metrics[3] < 1e-10, metrics
    return dict(zip(("max_log_mass_gap", "max_value_moment_error", "max_log_bound_violation",
                     "max_value_bound_violation"), metrics)) | {"group_head_pairs": len(groups) * scores.shape[0]}


@torch.inference_mode()
def diagnose(shard):
    bench = make_benchmark()
    bench.prompt_suffix = SUFFIX["ChartQA"]
    probe = AttentionProbe(bench)
    selected = sample_chartqa()[shard::2]
    path = OUT / f"mechanistic_shard{shard}.jsonl"
    done = set()
    for row in log_rows(path, recover=True):
        assert row["id"] not in done and row["id"] in {item["id"] for item in selected}
        done.add(row["id"])
    pending = [item for item in selected if item["id"] not in done]
    if not pending:
        return
    with path.open("a", encoding="utf-8", newline="\n") as log:
        for item, row in read_examples("ChartQA", pending):
            data = bench.prepare(item, row, clean=True)
            full = probe.prefill(data, METHODS["Full"])
            budgets = {}
            for retention in RETENTIONS:
                methods = {}
                for name in dict.fromkeys((*MASS_METHODS, *ERROR_METHODS)):
                    if name == "Full":
                        captured = full
                    else:
                        method = (replace(METHODS[name], retention=retention) if name in METHODS else
                                  plan(name, item["visual_tokens"], retention)[0])
                        bench.pilot.capture_partition = name in {PRIMARY, "no_mass_bias"}
                        captured = probe.prefill(data, method)
                    metrics = {}
                    for layer, (mass, vector, reconstruction) in captured.items():
                        full_mass, full_vector, _ = full[layer]
                        metrics[layer] = {"visual_mass": float(mass.mean()),
                                          "absolute_mass_drift": float((mass.mean() - full_mass.mean()).abs()),
                                          "mean_headwise_absolute_mass_drift": float((mass - full_mass).abs().mean()),
                                          "relative_l2": float((vector - full_vector).norm() / full_vector.norm()),
                                          "relative_kernel_reconstruction_l2": float(reconstruction)}
                        assert 0 <= metrics[layer]["visual_mass"] <= 1.000001
                        assert metrics[layer]["relative_kernel_reconstruction_l2"] < 0.025, (name, layer, metrics[layer])
                    methods[name] = metrics
                    if name == PRIMARY:
                        _, h, w, packets = bench.pilot.last_partition
                        anchors, groups, rectangles = groups_from_packets(h, w, packets)
                        bounds = theorem_bounds(*probe.full_l0, groups)
                        bench.pilot.last_partition = None
                    elif name == "no_mass_bias":
                        _, h, w, packets = bench.pilot.last_partition
                        off_anchors, _, off_rectangles = groups_from_packets(h, w, packets)
                        assert anchors == off_anchors and rectangles == off_rectangles
                        bench.pilot.last_partition = None
                budgets[str(retention)] = {"methods": methods, "theorem1_bounds": bounds}
            result = {"id": item["id"], "image_cluster": item["cluster"], "subset": item["subset"],
                      "budgets": budgets}
            log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
            done.add(item["id"])
            if len(done) % 16 == 0:
                print(f"Mechanistic shard {shard}: {len(done)}/64", flush=True)


def read_predictions(dataset, retention, name, stage=False):
    paths = shard_path if stage else rows_path
    predictions = {row["id"]: row for shard in range(2)
                   for row in log_rows(paths(dataset, retention, name, shard))}
    assert len(predictions) == len(official_index(dataset)[0])
    return predictions


@torch.inference_mode()
def extract_qualitative(bench):
    output = OUT / "qualitative"
    output.mkdir(exist_ok=True)
    bench.pilot.lm.config._attn_implementation = "quadmass_pilot"
    bench.pilot.capture_partition = True
    assets = []
    for dataset, needed in (("ChartQA", 2), ("DocVQA", 1)):
        bench.prompt_suffix = SUFFIX[dataset]
        index, manifest = official_index(dataset)
        views = subsets(dataset, index, manifest)
        heldout = (views["Source-document-held-out 5,057"] if dataset == "DocVQA" else
                   views["Pilot-image-held-out 2,498"])
        methods = {name: read_predictions(dataset, 100 if name == "Full" else 20, name, name == PRIMARY)
                   for name in ("Full", "HAWK", "FastV", "DivPrune", PRIMARY)}
        candidates = []
        for i in heldout:
            item = index[i]
            if dataset == "ChartQA" and item["subset"] != "human":
                continue
            qid = item["id"]
            if plan(PRIMARY, item["visual_tokens"], 20)[2] == 0:
                continue
            rows = {name: found[qid] for name, found in methods.items()}
            scores = {name: assert_score(dataset, value) for name, value in rows.items()}
            if (scores["Full"] != 1 or scores[PRIMARY] != 1 or scores["HAWK"] != 0 or scores["FastV"] != 0):
                continue
            primary = rows[PRIMARY]
            exact = primary["prediction"].casefold().strip() in {label.casefold().strip() for label in primary["labels"]}
            rank = (not exact, min(item["image_width"], item["image_height"]) < 320,
                    len(primary["query"]) > 95, len(primary["prediction"]) > 24,
                    -min(item["image_width"], item["image_height"], 700), item["parquet_row_index"])
            candidates.append((rank, item, rows, scores))
        picked, clusters = [], set()
        for _, item, rows, scores in sorted(candidates, key=lambda candidate: candidate[0]):
            if item["cluster"] not in clusters:
                picked.append((item, rows, scores))
                clusters.add(item["cluster"])
            if len(picked) == needed:
                break
        assert len(picked) == needed, (dataset, len(candidates), len(picked))
        raw_rows = {item["id"]: row for item, row in read_examples(dataset, [p[0] for p in picked])}
        for number, (item, rows, scores) in enumerate(picked, 1):
            qid = item["id"]
            method, k, kb = plan(PRIMARY, item["visual_tokens"], 20)
            raw = raw_rows[qid]
            result = bench.run(PRIMARY, method, item, raw, measure=True,
                               scorer=docvqa_score if dataset == "DocVQA" else None)
            assert result["generated_ids"] == rows[PRIMARY]["generated_ids"]
            _, h, w, packets = bench.pilot.last_partition
            anchors, _, rectangles = groups_from_packets(h, w, packets)
            assert len(anchors) == k - kb and len(rectangles) == kb
            assert len(anchors) + sum(rect[-1] for rect in rectangles) == h * w
            bench.pilot.last_partition = None
            stem = f"{dataset.lower()}_{number}"
            image_path = output / f"{stem}.png"
            with Image.open(BytesIO(raw["image"]["bytes"])) as source:
                source.convert("RGB").save(image_path)
            with Image.open(image_path) as saved:
                assert sha256(f"{saved.height}x{saved.width}:".encode() + saved.tobytes()).hexdigest() == item["pixel_sha256"]
            metadata = {"dataset": dataset, "id": qid, "split": "test" if dataset == "ChartQA" else "val",
                        "subset": item["subset"], "retention_pct": 20, "grid_hw": [h, w],
                        "anchor_indices": anchors, "ward_residual_rectangles": rectangles,
                        "indexing": "zero-based row-major anchors; half-open [y0,y1,x0,x1,mass] rectangles; exclude anchors",
                        "image": image_path.name, "original_pixel_sha256": item["pixel_sha256"],
                        "question": raw["query"], "ground_truth": raw["label"], "scores": scores,
                        "predictions": {name: row["prediction"] for name, row in rows.items()},
                        "docvqa_source_document_held_out": dataset == "DocVQA"}
            metadata_path = output / f"{stem}.json"
            write_json(metadata_path, metadata)
            assets.append({"dataset": dataset, "id": qid, "image": image_path.name, "metadata": metadata_path.name})
    return assets


def summarize(assets):
    samples = sample_chartqa()
    expected = {item["id"]: item for item in samples}
    rows = [row for shard in range(2) for row in log_rows(OUT / f"mechanistic_shard{shard}.jsonl")]
    assert len(rows) == len(expected) == len({row["id"] for row in rows}) == 128
    assert all(row["subset"] == expected[row["id"]]["subset"] and
               row["image_cluster"] == expected[row["id"]]["cluster"] for row in rows)
    budgets = {}
    for retention in map(str, RETENTIONS):
        values = [row["budgets"][retention] for row in rows]
        metrics = {}
        for name in dict.fromkeys((*MASS_METHODS, *ERROR_METHODS)):
            metrics[name] = {}
            for layer in map(str, LAYERS):
                records = [sample["methods"][name][layer] for sample in values]
                metrics[name][layer] = {"mean_" + key: fsum(rec[key] for rec in records) / len(records)
                                        for key in records[0]}
                metrics[name][layer]["max_relative_kernel_reconstruction_l2"] = max(
                    rec["relative_kernel_reconstruction_l2"] for rec in records)
        bounds = [sample["theorem1_bounds"] for sample in values]
        budgets[retention] = {"methods": metrics,
                              "theorem1_bounds": {key: max(row[key] for row in bounds) for key in bounds[0]
                                                  if key != "group_head_pairs"} |
                              {"group_head_pairs": sum(row["group_head_pairs"] for row in bounds)}}
    return {"seed": 42, "images": len(rows), "subsets": dict(Counter(row["subset"] for row in rows)),
            "question_ids": [item["id"] for item in samples], "layers": LAYERS,
            "attention_mass": "FP32 softmax of actual post-RoPE final-trigger QK scores with applied log mass; mean across heads",
            "attention_output": "actual concatenated attention heads before o_proj; relative L2 to matched Full",
            "theorem1_bounds": "FP64 on real Full L0 logits and values, grouped using QuadMass residual rectangles",
            "identical_bias_on_off_partitions_verified_per_retention": len(rows),
            "budgets": budgets, "qualitative_assets": assets}


def launch():
    gpu_preflight()
    processes = []
    try:
        for shard in range(2):
            with (OUT / f"block_C_shard{shard}.log").open("a", encoding="utf-8") as log:
                processes.append(subprocess.Popen([sys.executable, "-u", __file__, "--shard", str(shard)],
                                                  stdout=log, stderr=subprocess.STDOUT,
                                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(shard)}))
        assert [process.wait() for process in processes] == [0, 0]
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    assets = extract_qualitative(make_benchmark())
    write_json(OUT / "mechanistic_diag.json", summarize(assets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.shard is None:
        with (OUT / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch()
    else:
        diagnose(args.shard)
