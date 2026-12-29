"""Run Stage 5B-1 against the immutable Stage 5A indexes and protocol."""

import argparse
from dataclasses import asdict, replace
import fcntl
from fractions import Fraction
import hashlib
import heapq
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch._dynamo.utils import counters

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "stage_5b1"), str(SRC)]
import quadmass_ap
import quadmass_qwen
from quadmass import rectangle_sums, residual_coherence, summed_area
from quadmass_qwen import Method, QwenPilot
from quadmass_run import Benchmark
from quadmass_chartqa import write_json
from run_main_7b import SUFFIX, docvqa_score, log_rows, textvqa_scores, verify_kv
from stage_main_7b import DATASETS, OUT as BASE, checksum, evaluation_row, load, parquet_rows

OUT = Path("results/stage_5b1")
PRIMARY = "QuadMass"
PLUGIN = "HAWKScore+QuadMass(cap24)"
ABLATIONS = ("no_mass_bias", "anchors_only_no_merge", "pure_ward_no_anchors",
             "uniform_grid_residual", "unbounded_g0.8", PLUGIN)
RETENTIONS = (20, 10)
CONFIG = Method(cut=0, selector="ap", l0_mode="uniform", query_mode="clean_q_trigger",
                beta=0.5, uniform_pool=True, mass=True)


def plan(name, n, retention):
    k = (retention * n + 99) // 100
    kb = min(k // 5, 24, max(0, k - 1))
    if name == "anchors_only_no_merge":
        kb = 0
    elif name == "pure_ward_no_anchors":
        kb = k
    elif name == "unbounded_g0.8":
        kb = k - 4 * k // 5
    method = replace(CONFIG, retention=retention, gamma=Fraction(k - kb, k),
                     mass=name not in {"no_mass_bias", "anchors_only_no_merge"})
    if name == PLUGIN:
        method = replace(method, l0_mode="hawk", query_mode="hawk_slice")
    return method, k, kb


def residual_midpoint(visual, h, w, budget, weights, counts):
    """Split the largest eligible rectangle on its geometric midpoint."""
    area = counts[:, :, 0].cpu().tolist()

    def occupied(a, b, c, d):
        return area[b][d] - area[a][d] - area[b][c] + area[a][c]

    splittable = [(-h * w, 0, h, 0, w)]
    singletons = []
    while len(splittable) + len(singletons) < budget:
        _, a, b, c, d = heapq.heappop(splittable)
        if b - a >= d - c:
            m = (a + b) // 2
            children = [(a, m, c, d), (m, b, c, d)]
        else:
            m = (c + d) // 2
            children = [(a, b, c, m), (a, b, m, d)]
        for y0, y1, x0, x1 in children:
            size = occupied(y0, y1, x0, x1)
            if size > 1:
                heapq.heappush(splittable, (-(y1 - y0) * (x1 - x0), y0, y1, x0, x1))
            elif size == 1:
                singletons.append((y0, y1, x0, x1))
    rectangles = sorted(singletons + [cell[1:] for cell in splittable])
    # AP recomputes all pooling statistics with unit residual weights.
    return torch.tensor(rectangles, device=visual.device), None, None, None


class StagePilot(QwenPilot):
    def merge_packets(self, visual, positions, h, w, *args, **kwargs):
        if self.grid:
            kwargs["partitioner"] = residual_midpoint
        packets = super().merge_packets(visual, positions, h, w, *args, **kwargs)
        if self.capture_partition:
            self.last_partition = (visual, h, w, packets)
        return packets


def make_benchmark():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    bench = Benchmark(torch.device("cuda:0"), expected_heads=28, verify_physical=True)
    bench.pilot = StagePilot(bench.model, exact_bias=True)
    bench.pilot.grid = bench.pilot.capture_partition = False
    return bench


@torch.inference_mode()
def partition_stats(visual, h, w, packets):
    masses = packets.masses
    kb = len(packets.rectangles)
    result = {"groups": masses.numel(), "residual_groups": kb,
              "total_mass": int(masses.sum()), "singletons": int((masses == 1).sum()),
              "max_mass": int(masses.max()), "residual_variance_sum": 0.0,
              "residual_coherence_sum": 0.0, "residual_mass": 0, "max_residual_mass": 0}
    if kb == 0:
        return result
    loc = torch.arange(h * w, device=visual.device)
    y, x = loc // w, loc % w
    a, b, c, d = packets.rectangles.long().T[:, :, None]
    membership = (a <= y) & (y < b) & (c <= x) & (x < d)
    membership[:, packets.raster_ids[packets.anchors]] = False
    sizes = membership.sum(1)
    reps = membership.int().argmax(1)
    groups = membership.int().argmax(0).masked_fill(~membership.any(0), kb)
    coherence = residual_coherence(visual, groups, reps, sizes)
    residual = (visual.float() - visual[reps[groups.clamp_max(kb - 1)]].float())
    residual = residual.masked_fill((groups == kb)[:, None], 0)
    means = torch.zeros_like(visual[:kb], dtype=torch.float32)
    means.index_add_(0, groups.clamp_max(kb - 1), residual)
    means /= sizes[:, None]
    squared = (residual - means[groups.clamp_max(kb - 1)]).square().mean(1)
    squared.masked_fill_(groups == kb, 0)
    variance = squared.new_zeros(kb).index_add_(0, groups.clamp_max(kb - 1), squared) / sizes
    result.update(residual_variance_sum=float(variance.sum()), residual_coherence_sum=float(coherence.sum()),
                  residual_mass=int(sizes.sum()), max_residual_mass=int(sizes.max()))
    assert result["residual_mass"] + int(packets.anchors.sum()) == h * w
    return result


def shard_path(dataset, retention, name, shard):
    return OUT / f"{dataset}_{retention}_{name}_shard{shard}.jsonl"


def read_examples(dataset, items):
    by_address = {(item["parquet"], item["parquet_row_index"]): item for item in items}
    examples = []
    for name, offset, original in parquet_rows(dataset):
        if (name, offset) in by_address:
            item = by_address.pop((name, offset))
            row = evaluation_row(dataset, original)
            assert hashlib.sha256(row["image"]["bytes"]).hexdigest() == item["image_file_sha256"]
            examples.append((item, row))
            if not by_address:
                break
    assert len(examples) == len(items)
    return examples


def official_index(dataset):
    path = BASE / f"{dataset}_index.json"
    manifest = load(BASE / f"{dataset}_manifest.json")
    assert checksum(path) == manifest["index_sha256"]
    index = load(path)
    assert len(index) == manifest["rows"] == DATASETS[dataset][2]
    return index, manifest


def verify_stage_row(row, item, dataset, shard, retention, name):
    n = item["visual_tokens"]
    _, k, kb = plan(name, n, retention)
    assert row["id"] == item["id"] and row["cluster"] == item["cluster"] and row["subset"] == item["subset"]
    assert row["dataset"] == dataset and row["shard"] == shard and row["method"] == name
    assert row["retention_pct"] == retention and row["input_visual_tokens"] == n
    assert row["planned_anchor_tokens"] == k - kb and row["planned_residual_tokens"] == kb
    assert row["visual_mass_sum"] == (n if kb else k)
    verify_kv(row, retention, name if name != PRIMARY else "Uniform L0")
    assert 1 <= len(row["generated_ids"]) <= 16 and row["decode_steps"] == len(row["generated_ids"]) - 1
    assert row["ttft_ms"] >= row["llm_prefill_ms"] > 0 and row["peak_cuda_allocated_mib"] > 0
    assert row["partition_ms"] >= 0 and row["decode_ms"] >= 0
    assert row["decode_ms_per_token"] == (row["decode_ms"] / row["decode_steps"] if row["decode_steps"] else 0)
    if name == PRIMARY:
        stats = row["partition_stats"]
        assert stats["groups"] == k and stats["residual_groups"] == kb
        assert stats["total_mass"] == row["visual_mass_sum"] and 1 <= stats["max_mass"] <= n
        assert k - kb <= stats["singletons"] <= k
    json.dumps(row, allow_nan=False)


def run_cell(bench, dataset, examples, shard, retention, name):
    path = shard_path(dataset, retention, name, shard)
    expected = {item["id"]: item for item, _ in examples}
    done = set()
    for row in log_rows(path, recover=True):
        assert row["id"] not in done
        verify_stage_row(row, expected[row["id"]], dataset, shard, retention, name)
        done.add(row["id"])
    remaining = [(item, row) for item, row in examples if item["id"] not in done]
    if not remaining:
        return
    bench.pilot.grid = name == "uniform_grid_residual"
    bench.pilot.capture_partition = False
    ranked = sorted(examples, key=lambda pair: pair[0]["visual_tokens"])
    for item, row in (ranked[0], ranked[len(ranked) // 2], ranked[-1]):
        method, _, _ = plan(name, item["visual_tokens"], retention)
        bench.run(name, method, item, row, measure=False)
    bench.pilot.capture_partition = name == PRIMARY
    scorer = {"ChartQA": None, "TextVQA": lambda pred, refs: textvqa_scores(pred, refs)[0],
              "DocVQA": docvqa_score}[dataset]
    start = time.monotonic()
    print(f"{dataset} {retention}% {name}: {len(remaining)} pending", flush=True)
    with path.open("a", encoding="utf-8", newline="\n") as log:
        for count, (item, row) in enumerate(remaining, 1):
            method, k, kb = plan(name, item["visual_tokens"], retention)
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
                          planned_anchor_tokens=k - kb, planned_residual_tokens=kb,
                          flex_recompiled_and_retimed=retimed,
                          decode_ms_per_token=result["decode_ms"] / steps if steps else 0.0)
            if dataset == "TextVQA":
                result["score_count_over_3"] = textvqa_scores(result["prediction"], result["labels"])[1]
            if name == PRIMARY:
                result["partition_stats"] = partition_stats(*bench.pilot.last_partition)
                bench.pilot.last_partition = None
            verify_stage_row(result, item, dataset, shard, retention, name)
            log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
            if count % 200 == 0 or count == len(remaining):
                print(f"{dataset} {retention}% {name}: {count}/{len(remaining)} new; "
                      f"{time.monotonic() - start:.1f}s", flush=True)


def worker(shard, block):
    bench = make_benchmark()
    for dataset in DATASETS:
        if block == "B" and dataset != "ChartQA":
            continue
        bench.prompt_suffix = SUFFIX[dataset]
        index, _ = official_index(dataset)
        examples = read_examples(dataset, index[shard::2])
        print(f"{dataset} shard {shard}: native Full max logit delta "
              f"{bench.check_native(*examples[0]):g}", flush=True)
        for name in ((PRIMARY,) if block == "A" else ABLATIONS):
            for retention in RETENTIONS:
                run_cell(bench, dataset, examples, shard, retention, name)


def gpu_preflight():
    lines = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True).splitlines()
    gpus = []
    for line in lines:
        i, name, memory, util = [value.strip() for value in line.split(",")]
        gpus.append({"index": int(i), "name": name, "memory_mib": int(memory), "util_pct": int(util)})
    idle = len(gpus) == 2 and all("RTX 4090" in row["name"] and row["memory_mib"] < 2000
                                  and row["util_pct"] < 15 for row in gpus)
    write_json(OUT / "gpu_status.json", {"status": "GPU_IDLE" if idle else "GPU_BUSY",
                                        "server": os.environ.get("QUADMASS_HOST", "localhost"), "gpus": gpus})
    assert idle, gpus


def launch(block):
    gpu_preflight()
    baseline = load(BASE / "run_provenance.json")
    from transformers.utils.hub import cached_file
    from quadmass_chartqa import MODEL
    import transformers
    import triton

    snapshot = Path(cached_file(MODEL, "config.json", local_files_only=True)).parent.name
    assert (snapshot, torch.__version__, transformers.__version__, triton.__version__) == (
        baseline["model_snapshot"], baseline["torch"], baseline["transformers"], baseline["triton"])
    code = [Path(__file__), Path(quadmass_ap.__file__), Path(quadmass_qwen.__file__)]
    for name, expected in baseline["code_sha256"].items():
        assert checksum(Path(name)) == expected, name
    prov = {"stage_5a_protocol_sha256": checksum(BASE / "run_provenance.json"),
            "model_snapshot": snapshot, "code_sha256": {path.name: checksum(path) for path in code},
            "config_template": asdict(CONFIG), "retentions": RETENTIONS,
            "budget": "K=ceil(retention*N/100); Kb=min(K//5,24,max(0,K-1)); Ka=K-Kb"}
    output = OUT / "run_provenance.json"
    if output.exists():
        assert load(output) == json.loads(json.dumps(prov)), "Stage 5B-1 protocol changed"
    else:
        write_json(output, prov)
    processes = []
    try:
        for shard in range(2):
            with (OUT / f"block_{block}_shard{shard}.log").open("a", encoding="utf-8") as log:
                processes.append(subprocess.Popen([sys.executable, "-u", __file__, block, "--shard", str(shard)],
                                                  stdout=log, stderr=subprocess.STDOUT,
                                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(shard)}))
        while all(p.poll() in (0, None) for p in processes) and any(p.poll() is None for p in processes):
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
    parser.add_argument("block", choices=("A", "B"))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.shard is not None:
        worker(args.shard, args.block)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(args.block)
