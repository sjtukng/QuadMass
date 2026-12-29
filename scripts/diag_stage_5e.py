"""Stage 5E mechanistic probe (128 ChartQA images) and qualitative asset extraction for gated QuadMass (eta >= 0.18)."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from math import fsum
import os
from pathlib import Path
import sys

from PIL import Image
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR / "scripts"), str(ROOT_DIR / "src")]

import diag_stage_5b1 as diag_old
import run_stage_5b1 as stage1
from run_stage_5e import GATE_TAU, GatedPilot, NO_BIAS, OUT, PRIMARY, make_gated_bench, shard_file
from quadmass_qwen import ALL_ATTENTION_FUNCTIONS, METHODS, pilot_attention, repeat_kv
from report_main_7b import assert_score, subsets
from run_main_7b import docvqa_score, log_rows, rows_path as stage5a_rows_path
from stage_main_7b import load
from quadmass_chartqa import write_json

LAYERS = diag_old.LAYERS
RETENTIONS = (20, 10)


class GatedAttentionProbe:
    def __init__(self, bench):
        self.pilot = bench.pilot
        self.layers = {id(layer.self_attn): i for i, layer in enumerate(self.pilot.lm.layers)}
        ALL_ATTENTION_FUNCTIONS.register("stage_5e_probe", self.attention)
        self.pilot.lm.config._attn_implementation = "stage_5e_probe"

    def attention(self, module, query, key, value, attention_mask, scaling=None, mass_bias=None, **kwargs):
        output, attention = pilot_attention(
            module, query, key, value, attention_mask,
            scaling=scaling, mass_bias=mass_bias, **kwargs
        )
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
                self.full_l0 = (
                    scores[:, self.start:self.start + self.n].clone(),
                    values[:, self.start:self.start + self.n].clone(),
                )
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


def read_predictions_5e(dataset, retention, name, source):
    if source == "5e":
        paths = lambda sh: shard_file("A", dataset, retention, name, sh)
    elif source == "5b1":
        paths = lambda sh: stage1.shard_path(dataset, retention, name, sh)
    else:
        paths = lambda sh: stage5a_rows_path(dataset, retention, name, sh)
    predictions = {row["id"]: row for shard in range(2) for row in log_rows(paths(shard))}
    assert len(predictions) == len(stage1.official_index(dataset)[0])
    return predictions


@torch.inference_mode()
def run_mechanistic(bench):
    bench.prompt_suffix = stage1.SUFFIX["ChartQA"]
    probe = GatedAttentionProbe(bench)
    selected = diag_old.sample_chartqa()
    path = OUT / "mechanistic_5e_rows.jsonl"
    done = set()
    for row in log_rows(path, recover=True):
        assert row["id"] not in done and row["id"] in {item["id"] for item in selected}
        done.add(row["id"])
    pending = [item for item in selected if item["id"] not in done]
    print(f"Mechanistic probe: {len(done)}/128 done, {len(pending)} pending", flush=True)
    if pending:
        with path.open("a", encoding="utf-8", newline="\n") as log:
            for item, row in stage1.read_examples("ChartQA", pending):
                data = bench.prepare(item, row, clean=True)
                full = probe.prefill(data, METHODS["Full"])
                budgets = {}
                for retention in RETENTIONS:
                    methods = {}
                    for name in ("Full", PRIMARY, "no_mass_bias"):
                        if name == "Full":
                            captured = full
                        else:
                            method = replace(stage1.CONFIG, retention=retention, mass=(name == PRIMARY))
                            bench.pilot.capture_partition = True
                            captured = probe.prefill(data, method)
                        metrics = {}
                        for layer, (mass, vector, reconstruction) in captured.items():
                            full_mass, full_vector, _ = full[layer]
                            metrics[layer] = {
                                "visual_mass": float(mass.mean()),
                                "absolute_mass_drift": float((mass.mean() - full_mass.mean()).abs()),
                                "mean_headwise_absolute_mass_drift": float((mass - full_mass).abs().mean()),
                                "relative_l2": float((vector - full_vector).norm() / full_vector.norm()),
                                "relative_kernel_reconstruction_l2": float(reconstruction),
                            }
                            assert 0 <= metrics[layer]["visual_mass"] <= 1.000001
                            assert metrics[layer]["relative_kernel_reconstruction_l2"] < 0.025, (name, layer, metrics[layer])
                        methods[name] = metrics
                        if name == PRIMARY:
                            _, h, w, packets = bench.pilot.last_partition
                            anchors, groups, rectangles = diag_old.groups_from_packets(h, w, packets)
                            bounds = diag_old.theorem_bounds(*probe.full_l0, groups)
                            gate = dict(bench.pilot.last_gate)
                            bench.pilot.last_partition = None
                        elif name == "no_mass_bias":
                            _, h, w, packets = bench.pilot.last_partition
                            off_anchors, _, off_rectangles = diag_old.groups_from_packets(h, w, packets)
                            assert anchors == off_anchors and rectangles == off_rectangles
                            assert bench.pilot.last_gate["active"] == gate["active"]
                            bench.pilot.last_partition = None
                    budgets[str(retention)] = {
                        "methods": methods,
                        "theorem1_bounds": bounds,
                        "gate": gate,
                    }
                result = {
                    "id": item["id"],
                    "image_cluster": item["cluster"],
                    "subset": item["subset"],
                    "budgets": budgets,
                }
                log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                os.fsync(log.fileno())
                done.add(item["id"])
                if len(done) % 32 == 0 or len(done) == len(selected):
                    print(f"Mechanistic probe: {len(done)}/128", flush=True)
    return selected, path


@torch.inference_mode()
def extract_qualitative_5e(bench):
    output = OUT / "qualitative"
    output.mkdir(parents=True, exist_ok=True)
    bench.pilot.lm.config._attn_implementation = "quadmass_pilot"
    bench.pilot.capture_partition = True
    assets = []

    for dataset, needed in (("ChartQA", 2), ("DocVQA", 1)):
        bench.prompt_suffix = stage1.SUFFIX[dataset]
        index, manifest = stage1.official_index(dataset)
        views = subsets(dataset, index, manifest)
        heldout = (
            views["Source-document-held-out 5,057"]
            if dataset == "DocVQA"
            else views["Pilot-image-held-out 2,498"]
        )
        methods = {
            "Full": read_predictions_5e(dataset, 100, "Full", "5a"),
            "HAWK": read_predictions_5e(dataset, 20, "HAWK", "5a"),
            "FastV": read_predictions_5e(dataset, 20, "FastV", "5a"),
            "DivPrune": read_predictions_5e(dataset, 20, "DivPrune", "5a"),
            "Ungated": read_predictions_5e(dataset, 20, "QuadMass", "5b1"),
            PRIMARY: read_predictions_5e(dataset, 20, PRIMARY, "5e"),
        }
        anchors_only = (
            read_predictions_5e(dataset, 20, "anchors_only_no_merge", "5b1")
            if dataset == "ChartQA"
            else None
        )

        candidates = []
        for i in heldout:
            item = index[i]
            if dataset == "ChartQA" and item["subset"] != "human":
                continue
            qid = item["id"]
            rows = {name: found[qid] for name, found in methods.items()}
            primary = rows[PRIMARY]
            if dataset == "ChartQA" and not primary["gate_active"]:
                continue
            if dataset == "DocVQA" and primary["gate_active"]:
                continue
            scores = {name: assert_score(dataset, value) for name, value in rows.items()}
            if scores["Full"] != 1 or scores[PRIMARY] != 1 or scores["HAWK"] != 0 or scores["FastV"] != 0:
                continue
            exact = primary["prediction"].casefold().strip() in {
                label.casefold().strip() for label in primary["labels"]
            }
            if dataset == "ChartQA":
                # Keep test:72 first for continuity; for second pick prefer clean aspect ratio & anchors_only miss
                prefer_72 = 0 if qid == "test:72" else 1
                ao_miss = 0 if (anchors_only is not None and assert_score(dataset, anchors_only[qid]) == 0) else 1
                div_miss = 0 if scores["DivPrune"] == 0 else 1
                rank = (
                    prefer_72,
                    not exact,
                    min(item["image_width"], item["image_height"]) < 320,
                    len(primary["query"]) > 90,
                    len(primary["prediction"]) > 20,
                    ao_miss,
                    div_miss,
                    -min(item["image_width"], item["image_height"], 700),
                    item["parquet_row_index"],
                )
            else:
                # For DocVQA exact-anchor showcase, prioritize examples where Ungated (cap24) failed too!
                ungated_miss = 0 if scores["Ungated"] == 0 else (1 if scores["Ungated"] < 0.5 else 2)
                aspect = item["image_width"] / item["image_height"]
                bad_aspect = 1 if (aspect < 0.65 or aspect > 1.25) else 0
                rank = (
                    ungated_miss,
                    not exact,
                    bad_aspect,
                    len(primary["query"]) > 85,
                    len(primary["prediction"]) > 24,
                    scores["DivPrune"] > 0.5,
                    item["parquet_row_index"],
                )
            candidates.append((rank, item, rows, scores))

        picked, clusters = [], set()
        for _, item, rows, scores in sorted(candidates, key=lambda c: c[0]):
            if item["cluster"] not in clusters:
                picked.append((item, rows, scores))
                clusters.add(item["cluster"])
            if len(picked) == needed:
                break
        assert len(picked) == needed, (dataset, len(candidates), len(picked))

        raw_rows = {item["id"]: row for item, row in stage1.read_examples(dataset, [p[0] for p in picked])}
        for number, (item, rows, scores) in enumerate(picked, 1):
            qid = item["id"]
            method = replace(stage1.CONFIG, retention=20, mass=True)
            raw = raw_rows[qid]
            result = bench.run(
                PRIMARY, method, item, raw, measure=True,
                scorer=docvqa_score if dataset == "DocVQA" else None,
            )
            assert result["generated_ids"] == rows[PRIMARY]["generated_ids"], (qid, result["prediction"], rows[PRIMARY]["prediction"])
            gate = dict(bench.pilot.last_gate)
            _, h, w, packets = bench.pilot.last_partition
            anchors, _, rectangles = diag_old.groups_from_packets(h, w, packets)
            k = (20 * h * w + 99) // 100
            assert len(anchors) == gate["ka"] and len(rectangles) == gate["kb"]
            if gate["active"]:
                assert len(anchors) + sum(r[-1] for r in rectangles) == h * w
            else:
                assert len(anchors) == k and rectangles == []
            bench.pilot.last_partition = None

            stem = f"{dataset.lower()}_{number}"
            image_path = output / f"{stem}.png"
            with Image.open(BytesIO(raw["image"]["bytes"])) as source:
                source.convert("RGB").save(image_path)
            with Image.open(image_path) as saved:
                assert sha256(f"{saved.height}x{saved.width}:".encode() + saved.tobytes()).hexdigest() == item["pixel_sha256"]

            metadata = {
                "dataset": dataset,
                "id": qid,
                "split": "test" if dataset == "ChartQA" else "val",
                "subset": item["subset"],
                "retention_pct": 20,
                "grid_hw": [h, w],
                "gate": gate,
                "anchor_indices": anchors,
                "ward_residual_rectangles": rectangles,
                "indexing": "zero-based row-major anchors; half-open [y0,y1,x0,x1,mass] rectangles; exclude anchors",
                "image": image_path.name,
                "original_pixel_sha256": item["pixel_sha256"],
                "question": raw["query"],
                "ground_truth": raw["label"],
                "scores": scores,
                "predictions": {name: row["prediction"] for name, row in rows.items()},
                "docvqa_source_document_held_out": dataset == "DocVQA",
            }
            metadata_path = output / f"{stem}.json"
            write_json(metadata_path, metadata)
            assets.append({"dataset": dataset, "id": qid, "image": image_path.name, "metadata": metadata_path.name})
            print(
                f"Qualitative {stem}: id={qid} active={gate['active']} eta={gate['eta']:.4f} "
                f"ka={gate['ka']} kb={gate['kb']} pred={rows[PRIMARY]['prediction']!r} "
                f"ungated={rows['Ungated']['prediction']!r}({scores['Ungated']}) "
                f"hawk={rows['HAWK']['prediction']!r} fastv={rows['FastV']['prediction']!r}",
                flush=True,
            )
    return assets


def summarize_5e(selected, rows_file, assets):
    old_diag = load(stage1.OUT / "mechanistic_diag.json")
    expected = {item["id"]: item for item in selected}
    rows = list(log_rows(rows_file))
    assert len(rows) == len(expected) == len({r["id"] for r in rows}) == 128
    assert all(
        r["subset"] == expected[r["id"]]["subset"] and r["image_cluster"] == expected[r["id"]]["cluster"]
        for r in rows
    )

    budgets = {}
    for retention in map(str, RETENTIONS):
        values = [r["budgets"][retention] for r in rows]
        # Start from verified Stage 5B-1 baseline curves, verify Full matches, and overwrite QuadMass & no_mass_bias
        metrics = {}
        old_methods = old_diag["budgets"][retention]["methods"]
        for name in old_methods:
            if name in ("Full", PRIMARY, "no_mass_bias"):
                metrics[name] = {}
                for layer in map(str, LAYERS):
                    records = [sample["methods"][name][layer] for sample in values]
                    metrics[name][layer] = {
                        "mean_" + k: fsum(rec[k] for rec in records) / len(records)
                        for k in records[0]
                    }
                    metrics[name][layer]["max_relative_kernel_reconstruction_l2"] = max(
                        rec["relative_kernel_reconstruction_l2"] for rec in records
                    )
                if name == "Full":
                    for layer in map(str, LAYERS):
                        diff = abs(metrics["Full"][layer]["mean_visual_mass"] - old_methods["Full"][layer]["mean_visual_mass"])
                        assert diff < 1e-4, (retention, layer, diff)
            else:
                metrics[name] = old_methods[name]

        bounds = [sample["theorem1_bounds"] for sample in values]
        active_count = sum(1 for sample in values if sample["gate"]["active"])
        budgets[retention] = {
            "methods": metrics,
            "theorem1_bounds": {
                key: max(b[key] for b in bounds) for key in bounds[0] if key != "group_head_pairs"
            } | {
                "group_head_pairs": sum(b["group_head_pairs"] for b in bounds),
                "active_images": active_count,
                "exact_anchor_images": len(values) - active_count,
            },
        }
        print(f"--- Mechanistic Summary ({retention}%, active={active_count}/128) ---", flush=True)
        for name in ("Full", PRIMARY, "no_mass_bias", "anchors_only_no_merge", "HAWK", "FastV", "DivPrune", "UniformPool+LogMass"):
            m = metrics[name]
            drifts = " ".join(f"L{l}:{m[str(l)]['mean_absolute_mass_drift']:.4f}" for l in LAYERS)
            print(f"  {name:22s} {drifts} | L0_L2={m['0']['mean_relative_l2']:.4f}", flush=True)

    return {
        "seed": 42,
        "gate_tau": GATE_TAU,
        "images": len(rows),
        "subsets": dict(Counter(r["subset"] for r in rows)),
        "question_ids": [item["id"] for item in selected],
        "layers": list(LAYERS),
        "attention_mass": old_diag["attention_mass"],
        "attention_output": old_diag["attention_output"],
        "theorem1_bounds": "FP64 on real Full L0 logits and values, grouped using active gated QuadMass residual rectangles",
        "identical_bias_on_off_partitions_verified_per_retention": len(rows),
        "budgets": budgets,
        "qualitative_assets": assets,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bench, _ = make_gated_bench("7B")
    selected, rows_file = run_mechanistic(bench)
    assets = extract_qualitative_5e(bench)
    diag = summarize_5e(selected, rows_file, assets)
    write_json(OUT / "mechanistic_diag_5e.json", diag)
    print(f"WROTE {OUT / 'mechanistic_diag_5e.json'}", flush=True)


if __name__ == "__main__":
    main()
