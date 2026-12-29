"""Run the Stage 5B-2 matched, resumable batch-one evaluation for Block D and Block E."""

import argparse
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_stage_5b1 as stage1  # Installs the pinned Stage 5B-1 AP implementation.
from quadmass_chartqa import MAX_NEW_TOKENS, MAX_PIXELS, MIN_PIXELS, MODEL, write_json
from quadmass_qwen import METHODS
from quadmass_run import Benchmark
from run_main_7b import SUFFIX, log_rows, textvqa_scores
from stage_main_7b import OUT as BASE, checksum, load
from torch._dynamo.utils import counters
from transformers.utils.hub import cached_file
import torch
import transformers
import triton

OUT = Path("results/stage_5b2")
DATASETS = ("ChartQA", "TextVQA")
CONTROL = "L0-Uniform-TopK"
BASELINES = ("FastV", "DivPrune", "S2Prune")
CELLS = {
    "D": [(50, name) for name in (*BASELINES, "HAWK", "QuadMass")],
    "E": [(100, "Full")] + [(r, name) for r in (20, 10)
                             for name in (*BASELINES, CONTROL, "QuadMass")],
}
MODELS = {"D": (MODEL, 28, 28), "E": ("Qwen/Qwen2.5-VL-3B-Instruct", 36, 16)}
E_PREFILL_FLEX_OPTIONS = {"BLOCK_M": 64}
INITIAL_RUNNER_SHA256 = "01d0b0bb7301a0d1aecfe0b2d963ff8b11445770d170dd78760dff74c830ea21"


def planned_method(name, retention, n):
    if name in ("QuadMass", CONTROL):
        return stage1.plan("anchors_only_no_merge" if name == CONTROL else name, n, retention)
    return replace(METHODS[name], retention=retention), (retention * n + 99) // 100, 0


def rows_path(block, dataset, retention, name, shard):
    return OUT / f"{block}_{dataset}_{retention}_{name}_shard{shard}.jsonl"


def verify_row(row, item, dataset, shard, retention, name, layers):
    assert row["id"] == item["id"] and row["cluster"] == item["cluster"]
    assert row["subset"] == item["subset"] and row["dataset"] == dataset
    assert row["shard"] == row["gpu"] == shard and row["retention_pct"] == retention
    assert row["method"] == name and row["input_visual_tokens"] == item["visual_tokens"]
    hw, text, steps = item["visual_tokens"], row["text_tokens"], row["decode_steps"]
    k = (retention * hw + 99) // 100
    visual = [hw] * 2 + [k] * (layers - 2) if name == "FastV" else [k] * layers
    hidden = [hw] + [k] * (layers - 1) if name == "S2Prune" else visual
    prefill = [text + n for n in visual]
    assert row["cache_visual_by_layer"] == visual and row["visual_tokens_downstream"] == k
    assert row["hidden_length_by_layer"] == [text + n for n in hidden]
    for tensor in ("key", "value"):
        assert row[f"prefill_{tensor}_lengths"] == prefill
        assert row[f"final_{tensor}_lengths"] == [n + steps for n in prefill]
    if name in ("QuadMass", CONTROL):
        _, _, kb = planned_method(name, retention, hw)
        assert row["planned_anchor_tokens"] == k - kb and row["planned_residual_tokens"] == kb
        assert row["visual_mass_sum"] == (hw if kb else k)
    assert 1 <= len(row["generated_ids"]) <= MAX_NEW_TOKENS
    assert steps == len(row["generated_ids"]) - 1
    assert row["ttft_ms"] >= row["llm_prefill_ms"] > 0 and row["peak_cuda_allocated_mib"] > 0
    assert row["partition_ms"] >= 0 and row["decode_ms"] >= 0
    assert row["decode_ms_per_token"] == (row["decode_ms"] / steps if steps else 0.0)


def run_cell(bench, block, dataset, examples, shard, retention, name, layers):
    path = rows_path(block, dataset, retention, name, shard)
    expected = {item["id"]: item for item, _ in examples}
    done = set()
    for row in log_rows(path, recover=True):
        qid = row["id"]
        assert qid not in done
        verify_row(row, expected[qid], dataset, shard, retention, name, layers)
        done.add(qid)
    pending = [(item, row) for item, row in examples if item["id"] not in done]
    if not pending:
        return
    ranked = sorted(examples, key=lambda pair: pair[0]["visual_tokens"])
    for item, row in (ranked[0], ranked[len(ranked) // 2], ranked[-1]):
        method, _, _ = planned_method(name, retention, item["visual_tokens"])
        bench.run(name, method, item, row, measure=False)
    scorer = (lambda pred, refs: textvqa_scores(pred, refs)[0]) if dataset == "TextVQA" else None
    start = time.monotonic()
    print(f"{dataset} {retention}% {name}: {len(pending)} pending", flush=True)
    with path.open("a", encoding="utf-8", newline="\n") as log:
        for i, (item, row) in enumerate(pending, 1):
            method, k, kb = planned_method(name, retention, item["visual_tokens"])
            compiled = counters["stats"]["unique_graphs"]
            result = bench.run(name, method, item, row, measure=True, scorer=scorer)
            retimed = counters["stats"]["unique_graphs"] != compiled
            if retimed:
                compiled = counters["stats"]["unique_graphs"]
                tokens = result["generated_ids"]
                result = bench.run(name, method, item, row, measure=True, scorer=scorer)
                assert tokens == result["generated_ids"] and compiled == counters["stats"]["unique_graphs"]
            steps = result["decode_steps"]
            result.update(dataset=dataset, cluster=item["cluster"], retention_pct=retention, shard=shard,
                          flex_recompiled_and_retimed=retimed,
                          decode_ms_per_token=result["decode_ms"] / steps if steps else 0.0)
            if dataset == "TextVQA":
                result["score_count_over_3"] = textvqa_scores(result["prediction"], result["labels"])[1]
            if name in ("QuadMass", CONTROL):
                result.update(planned_anchor_tokens=k - kb, planned_residual_tokens=kb)
            verify_row(result, item, dataset, shard, retention, name, layers)
            log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
            if i % 200 == 0 or i == len(pending):
                print(f"{dataset} {retention}% {name}: {i}/{len(pending)} new; "
                      f"{time.monotonic() - start:.1f}s", flush=True)


def worker(block, shard):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    model, layers, heads = MODELS[block]
    if block == "E":
        configure_3b_flex()
    bench = Benchmark(torch.device("cuda:0"), model_id=model, expected_layers=layers,
                      expected_heads=heads, verify_physical=True)
    for dataset in DATASETS:
        index, _ = stage1.official_index(dataset)
        examples = stage1.read_examples(dataset, index[shard::2])
        bench.prompt_suffix = SUFFIX[dataset]
        print(f"{dataset} shard {shard}: native Full max logit delta "
              f"{bench.check_native(*examples[0]):g}", flush=True)
        for retention, name in CELLS[block]:
            run_cell(bench, block, dataset, examples, shard, retention, name, layers)
        del examples


def configure_3b_flex():
    # The default short-query GQA kernel selected BLOCK_M=512 on 3B and
    # exceeded the RTX 4090 shared-memory limit before recording any rows.
    flex = stage1.quadmass_qwen._flex

    def bounded_prefill(query, key, value, **kwargs):
        if query.shape[-2] > 1:
            kwargs["kernel_options"] = E_PREFILL_FLEX_OPTIONS
        return flex(query, key, value, **kwargs)

    stage1.quadmass_qwen._flex = bounded_prefill


def provenance():
    old = load(BASE / "run_provenance.json")
    prior = load(stage1.OUT / "run_provenance.json")
    assert prior["stage_5a_protocol_sha256"] == checksum(BASE / "run_provenance.json")
    for path, expected in old["code_sha256"].items():
        assert checksum(Path(path)) == expected, path
    for module in (stage1, stage1.quadmass_qwen, stage1.quadmass_ap):
        path = Path(module.__file__)
        assert checksum(path) == prior["code_sha256"][path.name], path
    assert json.loads(json.dumps(asdict(stage1.CONFIG))) == prior["config_template"]
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "triton": triton.__version__}
    assert all(value == old[key] for key, value in versions.items())
    models = {block: {"model": model, "layers": layers, "heads": heads,
                      "snapshot": Path(cached_file(model, "config.json", local_files_only=True)).parent.name}
              for block, (model, layers, heads) in MODELS.items()}
    assert models["D"]["snapshot"] == old["model_snapshot"] == prior["model_snapshot"]
    values = {"stage_5a_protocol_sha256": prior["stage_5a_protocol_sha256"],
              "stage_5b1_protocol_sha256": checksum(stage1.OUT / "run_provenance.json"),
              "runner_sha256": checksum(Path(__file__)), "models": models, "cells": CELLS,
              "gpus": [0, 1], "dtype": "bfloat16", "local_files_only": True, "use_kernels": False,
              "max_new_tokens": MAX_NEW_TOKENS, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
              "prompt_suffix": {dataset: SUFFIX[dataset] for dataset in DATASETS}, "batch_size": 1,
              "attention": old["attention"], "quadmass_budget": prior["budget"],
              "quadmass_config": prior["config_template"], "topk_control": "Stage 5B-1 anchors_only_no_merge",
              "baseline_configs": {name: asdict(METHODS[name]) for name in ("Full", *BASELINES, "HAWK")},
              "versions": versions}
    path = OUT / "run_provenance.json"
    values = json.loads(json.dumps(values))
    legacy = dict(values, runner_sha256=INITIAL_RUNNER_SHA256)
    values["block_E_prefill_flex_kernel_options"] = E_PREFILL_FLEX_OPTIONS
    if path.exists():
        previous = load(path)
        if previous == legacy:
            assert not any(p.stat().st_size for p in OUT.glob("E_*_QuadMass_shard*.jsonl"))
            values["initial_runner_sha256"] = INITIAL_RUNNER_SHA256
        else:
            if previous.get("initial_runner_sha256") == INITIAL_RUNNER_SHA256:
                values["initial_runner_sha256"] = INITIAL_RUNNER_SHA256
            assert previous == values, "Stage 5B-2 protocol changed"
            return
    write_json(path, values)


def launch(block):
    processes = []
    try:
        for shard in range(2):
            with (OUT / f"block_{block}_shard{shard}.log").open("a", encoding="utf-8") as log:
                processes.append(subprocess.Popen([sys.executable, "-u", __file__, block, "--shard", str(shard)],
                                                  stdout=log, stderr=subprocess.STDOUT,
                                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(shard)}))
        while all(p.poll() in (None, 0) for p in processes) and any(p.poll() is None for p in processes):
            time.sleep(1)
        assert all(p.poll() == 0 for p in processes), [p.poll() for p in processes]
        print(f"Block {block} complete", flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=(*CELLS, "all"))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.shard is not None:
        worker(args.block, args.shard)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            provenance()
            for block in (CELLS if args.block == "all" else (args.block,)):
                launch(block)
