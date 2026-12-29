"""Run paired, restartable Stage 5A shards on two RTX 4090s."""

import argparse
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
from math import fsum
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from stage_main_7b import DATASETS, OUT, checksum, evaluation_row, load, parquet_rows
from quadmass_chartqa import MAX_NEW_TOKENS, MAX_PIXELS, MIN_PIXELS, MODEL, PROMPT_SUFFIX, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main_7b_vqa_normalization import EvalAIAnswerProcessor

METHODS = ("Full", "FastV", "DivPrune", "S2Prune", "HAWK", "QuadMass")
CELLS = [(100, "Full")] + [(retention, method)
                           for retention in (20, 10) for method in METHODS[1:]]
SUFFIX = {name: (PROMPT_SUFFIX if name == "ChartQA" else
                 "\nAnswer the question using a single word or phrase.") for name in DATASETS}
SANITY = OUT / "TextVQA_sanity_50.json"
LOCK_FILE = Path("results/quadmass_lock/locked_config.json")
LOCK_FIELDS = dict(cut=0, selector="ap", l0_mode="moran", query_mode="clean_q_trigger",
                   gamma=0.8, beta=0.5, uniform_pool=True, mass=True, mass_power=0)
ROOT = Path(__file__).resolve().parents[1]
NORMALIZE = EvalAIAnswerProcessor()


def rows_path(dataset, retention, method, shard):
    return OUT / f"{dataset}_{retention}_{method}_shard{shard}.jsonl"


def log_rows(path, recover=False):
    """Commit each row with a newline. Only an interrupted final write is repairable."""
    if not path.exists():
        return
    with path.open("r+b" if recover else "rb") as handle:
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if not recover:
                    raise ValueError(f"Uncommitted row at byte {start} in {path}")
                handle.truncate(start)
                handle.flush()
                os.fsync(handle.fileno())
                break
            yield json.loads(line)


def textvqa_scores(prediction, labels):
    pred = NORMALIZE(prediction.split("ASSISTANT:", 1)[0])
    count = sum(NORMALIZE(answer) == pred for answer in labels)
    official = sum(min(sum(NORMALIZE(answer) == pred for j, answer in enumerate(labels)
                           if i != j) / 3, 1) for i in range(len(labels))) / len(labels)
    return official, min(count / 3, 1)


def docvqa_score(prediction, labels):
    """Match lmms-eval's ANLS preprocessing, denominator and inclusive cutoff."""
    pred = " ".join(prediction.lower().split())
    best = 0.0
    for answer in labels:
        gold = " ".join(answer.lower().split())
        previous = list(range(len(gold) + 1))
        for i, char in enumerate(pred, 1):
            current = [i]
            for j, ref in enumerate(gold, 1):
                current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (char != ref)))
            previous = current
        length = max(len(prediction.upper()), len(answer.upper()))
        result = 1 - previous[-1] / length if length else 1.0
        if result >= 0.5:
            best = max(best, result)
    return best


def sanity_ids(index):
    return {index[i]["id"] for i in random.Random(42).sample(range(len(index)), 50)}


def sanity_summary(index):
    expected = sanity_ids(index)
    rows = [row for shard in range(2)
            for row in log_rows(rows_path("TextVQA", 100, "Full", shard)) if row["id"] in expected]
    assert len(rows) == len(expected) and {row["id"] for row in rows} == expected
    score = fsum(row["score"] for row in rows) / len(rows)
    direct = fsum(row["score_count_over_3"] for row in rows) / len(rows)
    result = {"seed": 42, "ids": sorted(expected), "rows": 50, "upstream_vqa": score,
              "requested_count_over_3": direct, "target": [0.80, 0.86],
              "gate_metric": "requested_count_over_3", "passed": 0.80 <= direct <= 0.86}
    write_json(SANITY, result)
    print(f"TextVQA Full sanity (50) lmms-eval {score:.2%}, count/3 {direct:.2%}", flush=True)
    if not result["passed"]:
        raise RuntimeError("TextVQA Full sanity is outside the requested count/3 80–86% band")


def verify_kv(result, retention, name):
    hw = result["input_visual_tokens"]
    k = (retention * hw + 99) // 100
    text = result["text_tokens"]
    visual = [hw] * 2 + [k] * 26 if name == "FastV" else [k] * 28
    hidden = [hw] + [k] * 27 if name == "S2Prune" else visual
    assert result["cache_visual_by_layer"] == visual and result["visual_tokens_downstream"] == k
    assert result["hidden_length_by_layer"] == [text + n for n in hidden]
    for tensor in ("key", "value"):
        assert result[f"prefill_{tensor}_lengths"] == [text + n for n in visual]
        assert result[f"final_{tensor}_lengths"] == [text + n + result["decode_steps"] for n in visual]
    if name == "QuadMass":
        assert result["visual_mass_sum"] == hw


def worker(dataset, shard, sanity):
    import torch
    from torch._dynamo.utils import counters
    from quadmass_run import Benchmark
    from quadmass_qwen import METHODS as BASELINES, Method

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    index = load(OUT / f"{dataset}_index.json")
    manifest = load(OUT / f"{dataset}_manifest.json")
    assert checksum(OUT / f"{dataset}_index.json") == manifest["index_sha256"]
    selected = index[shard::2]
    if sanity:
        wanted = sanity_ids(index)
        selected = [item for item in selected if item["id"] in wanted]
    by_address = {(item["parquet"], item["parquet_row_index"]): item for item in selected}
    examples = []
    for name, offset, row in parquet_rows(dataset):
        if (name, offset) in by_address:
            item = by_address.pop((name, offset))
            data = evaluation_row(dataset, row)
            assert hashlib.sha256(data["image"]["bytes"]).hexdigest() == item["image_file_sha256"]
            examples.append((item, data))
    assert not by_address and len(examples) == len(selected)
    locked = load(LOCK_FILE)["winner"]["config"]
    method = Method(**{**locked, "schedule": tuple(locked["schedule"])})
    assert method == Method(**LOCK_FIELDS)
    config = {name: BASELINES[name] for name in METHODS[:-1]} | {"QuadMass": method}
    bench = Benchmark(torch.device("cuda:0"), expected_heads=28,
                      prompt_suffix=SUFFIX[dataset], verify_physical=True)
    print(f"{dataset} shard {shard}: {len(examples)} rows, native Full logit delta "
          f"{bench.check_native(*examples[0]):g}", flush=True)
    ranked = sorted(examples, key=lambda pair: pair[0]["visual_tokens"])
    warmups = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    scorer = {"ChartQA": None, "TextVQA": lambda pred, refs: textvqa_scores(pred, refs)[0],
              "DocVQA": docvqa_score}[dataset]
    for retention, name in ([(100, "Full")] if sanity else CELLS):
        path = rows_path(dataset, retention, name, shard)
        done = {}
        for row in log_rows(path, recover=True):
            assert row["id"] not in done and row["method"] == name and row["retention_pct"] == retention
            done[row["id"]] = row
        remaining = [(item, row) for item, row in examples if item["id"] not in done]
        if not remaining:
            continue
        method = replace(config[name], retention=retention)
        for item, row in warmups:
            bench.run(name, method, item, row, measure=False)
        print(f"{dataset} shard {shard} {retention}% {name}: warmed n="
              f"{[item['visual_tokens'] for item, _ in warmups]}, pending {len(remaining)}", flush=True)
        start = time.monotonic()
        with path.open("a", encoding="utf-8", newline="\n") as log:
            for count, (item, row) in enumerate(remaining, 1):
                compiled_before = counters["stats"]["unique_graphs"]
                result = bench.run(name, method, item, row, measure=True, scorer=scorer)
                retried = counters["stats"]["unique_graphs"] != compiled_before
                if retried:
                    warm_result = result
                    compiled_before = counters["stats"]["unique_graphs"]
                    result = bench.run(name, method, item, row, measure=True, scorer=scorer)
                    assert result["generated_ids"] == warm_result["generated_ids"]
                    assert counters["stats"]["unique_graphs"] == compiled_before
                result.update(dataset=dataset, cluster=item["cluster"], retention_pct=retention,
                              shard=shard, flex_recompiled_and_retimed=retried)
                if dataset == "TextVQA":
                    result["score_count_over_3"] = textvqa_scores(result["prediction"], result["labels"])[1]
                result["decode_ms_per_token"] = (result["decode_ms"] / result["decode_steps"]
                                                 if result["decode_steps"] else 0.0)
                verify_kv(result, retention, name)
                log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                os.fsync(log.fileno())
                if count % 100 == 0 or count == len(remaining):
                    print(f"{dataset} shard {shard} {retention}% {name}: {count}/{len(remaining)} new "
                          f"in {time.monotonic() - start:.1f}s", flush=True)


def launch(dataset, gpus, sanity=False):
    workers = []
    try:
        for shard, gpu in enumerate(gpus):
            with (OUT / f"{dataset}_shard{shard}.log").open("a", encoding="utf-8") as log:
                command = [sys.executable, "-u", __file__, dataset, "--shard", str(shard)]
                if sanity:
                    command.append("--sanity")
                workers.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
        while any(process.poll() is None for process in workers):
            if any(process.poll() not in (None, 0) for process in workers):
                break
            time.sleep(1)
        if any(process.poll() != 0 for process in workers):
            raise RuntimeError(f"{dataset} worker statuses {[process.poll() for process in workers]}")
    finally:
        for process in workers:
            if process.poll() is None:
                process.terminate()
        for process in workers:
            process.wait()


def provenance(gpus):
    import torch
    import transformers
    import triton
    from transformers.utils.hub import cached_file
    from quadmass_qwen import METHODS as BASELINES, Method

    modules = ("scripts/run_main_7b.py", "scripts/stage_main_7b.py", "scripts/quadmass_run.py",
               "scripts/quadmass_chartqa.py", "scripts/quadmass_docvqa.py", "src/main_7b_vqa_normalization.py",
               "src/quadmass_qwen.py", "src/quadmass_ap.py", "src/quadmass.py", "src/quadmass_baselines.py")
    model_config = Path(cached_file(MODEL, "config.json", local_files_only=True))
    result = {"model": MODEL, "model_snapshot": model_config.parent.name, "dtype": "bfloat16",
              "use_kernels": False, "attention": "SDPA, or FlexAttention with FP32 log-mass score modifier",
              "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS, "max_new_tokens": MAX_NEW_TOKENS,
              "do_sample": False, "layers": 28, "gpus": gpus, "prompt_suffix": SUFFIX, "external_ocr": False,
              "torch": torch.__version__, "transformers": transformers.__version__, "triton": triton.__version__,
              "phase4_lock_sha256": checksum(LOCK_FILE),
              "lmms_eval_revision": "efdc891e7acf651a0d6ae2a8440173f73599ea58",
              "code_sha256": {name: checksum(ROOT / name) for name in modules},
              "cells": [{"retention_pct": retention, "method": name, "config": asdict(replace(
                  Method(**LOCK_FIELDS) if name == "QuadMass" else BASELINES[name], retention=retention))}
                  for retention, name in CELLS]}
    path = OUT / "run_provenance.json"
    if path.exists():
        assert load(path) == json.loads(json.dumps(result)), "Stage 5A protocol changed across runs"
    else:
        write_json(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(DATASETS))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--gpus", type=int, nargs=2, default=[0, 1])
    args = parser.parse_args()
    assert not args.sanity or args.dataset == "TextVQA"
    if args.shard is not None:
        worker(args.dataset, args.shard, args.sanity)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            provenance(args.gpus)
            if args.dataset == "TextVQA" and not args.sanity:
                assert load(SANITY)["passed"]
            launch(args.dataset, args.gpus, args.sanity)
            if args.sanity:
                sanity_summary(load(OUT / "TextVQA_index.json"))
