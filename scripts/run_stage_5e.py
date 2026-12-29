"""Stage 5E: Full official synchronized evaluation of Coherence-Contrast Gated QuadMass (eta >= 0.18)."""

import argparse
from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR / "scripts"), str(ROOT_DIR / "src")]

import run_stage_5b1 as stage1
import run_stage_5b2 as block_e
from quadmass import effective_log_mass
from quadmass_qwen import PilotCache, Prefill, QwenPilot, l0_importance
from quadmass_run import Benchmark
from run_main_7b import SUFFIX, docvqa_score, log_rows, textvqa_scores, verify_kv
from stage_main_7b import DATASETS, checksum, load

OUT = Path("results/stage_5e")
GATE_TAU = 0.18
PRIMARY = "QuadMass"
NO_BIAS = "no_mass_bias_gated"


class GatedPilot(QwenPilot):
    """QwenPilot with online Layer-0 coherence-contrast adaptive Kb gate inside timed prefill."""

    def __init__(self, model, exact_bias=True, gate_tau=GATE_TAU):
        super().__init__(model, exact_bias=exact_bias)
        self.gate_tau = gate_tau
        self.capture_partition = False
        self.last_partition = None
        self.last_gate = None

    def prefill_ap(self, hidden, positions, start, h, w, query_slice, clean_queries, method, measure):
        assert self.exact_bias
        original_size = h * w
        text_length = hidden.shape[1] - original_size
        cache = PilotCache(self.lm.config)
        rotary = self.lm.rotary_emb(hidden, positions)
        lengths, layer_biases, events = [], [], []
        l0_score, head_weights = None, None
        packets = None
        bias = None
        size = original_size

        for index, layer in enumerate(self.lm.layers):
            if index == 0:
                queries = query_slice if method.query_mode == "hawk_slice" else clean_queries
                l0_score, head_weights = l0_importance(
                    layer, hidden, queries, slice(start, start + original_size), h, w, method.l0_mode
                )
                if measure:
                    events.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
                    events[-1][0].record()

                stop = start + size
                budget = (method.retention * original_size + 99) // 100
                visual = hidden[0, start:stop]

                # Online coherence-contrast gate (timed inside partition_ms and ttft_ms)
                v_norm = F.normalize(visual.float(), dim=-1).view(h, w, -1)
                h_cos = (v_norm[:, :-1] * v_norm[:, 1:]).sum(dim=-1).reshape(-1) if w > 1 else visual.new_ones(1)
                v_cos = (v_norm[:-1, :] * v_norm[1:, :]).sum(dim=-1).reshape(-1) if h > 1 else visual.new_ones(1)
                adj_cos = float(torch.cat((h_cos, v_cos)).mean().item())
                a = l0_score.float() - l0_score.float().amin()
                score_cv = float((a.std() / (a.mean() + 1e-8)).item())
                eta = adj_cos * score_cv

                kb_max = min(budget // 5, 24, max(0, budget - 1))
                kb = kb_max if eta >= self.gate_tau else 0
                gamma = Fraction(budget - kb, budget)
                self.last_gate = {
                    "adj_cos": adj_cos,
                    "score_cv": score_cv,
                    "eta": eta,
                    "kb_max": kb_max,
                    "kb": kb,
                    "ka": budget - kb,
                    "active": kb > 0,
                }

                packets = self.merge_packets(
                    visual, positions[:, 0, start:stop], h, w,
                    budget, l0_score, gamma, method.beta,
                    source_raster=None, source_masses=None,
                    signed_attention=True, uniform_pool=method.uniform_pool,
                    mass_power=0,
                )
                if self.capture_partition:
                    self.last_partition = (visual, h, w, packets)

                if measure:
                    events[-1][1].record()

                hidden = torch.cat((hidden[:, :start], packets.hidden[None], hidden[:, stop:]), dim=1)
                positions = torch.cat((positions[:, :, :start], packets.positions[:, None], positions[:, :, stop:]), dim=2)
                rotary = self.lm.rotary_emb(hidden, positions)

                # Native SDPA fast path whenever kb == 0 or mass bias is disabled!
                if kb > 0 and method.mass:
                    bias = hidden.new_zeros(text_length + budget, dtype=torch.float32)
                    bias[start:start + budget] = effective_log_mass(packets.masses, None, 0)
                else:
                    bias = None
                size = budget

            lengths.append(text_length + size)
            layer_biases.append(bias)
            hidden = self.run_layer(index, hidden, rotary, cache, None, bias)

        cache_lengths = [cache.get_seq_length(i) for i in range(len(lengths))]
        assert cache_lengths == lengths
        return Prefill(
            self.logits(hidden), cache, positions, bias, lengths, cache_lengths,
            None, layer_biases, tuple(events), head_weights, packets.masses,
        )


def make_gated_bench(model_tag):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    if model_tag == "3B":
        block_e.configure_3b_flex()
        model_id, layers, heads = block_e.MODELS["E"]
    else:
        model_id, layers, heads = block_e.MODELS["D"]
    bench = Benchmark(
        torch.device("cuda:0"),
        model_id=model_id,
        expected_layers=layers,
        expected_heads=heads,
        verify_physical=True,
    )
    bench.pilot = GatedPilot(bench.model, exact_bias=True, gate_tau=GATE_TAU)
    return bench, layers


def shard_file(block, dataset, retention, name, shard):
    return OUT / f"{block}_{dataset}_{retention}_{name}_shard{shard}.jsonl"


def verify_row_5e(row, item, dataset, shard, retention, name, layers):
    n = item["visual_tokens"]
    k = (retention * n + 99) // 100
    kb = row["planned_residual_tokens"]
    assert row["id"] == item["id"] and row["cluster"] == item["cluster"] and row["subset"] == item["subset"]
    assert row["dataset"] == dataset and row["shard"] == shard and row["method"] == name
    assert row["retention_pct"] == retention and row["input_visual_tokens"] == n
    assert row["planned_anchor_tokens"] == k - kb
    assert kb in (0, min(k // 5, 24, max(0, k - 1)))
    assert row["gate_active"] == (kb > 0)
    assert row["visual_mass_sum"] == (n if kb > 0 else k)
    text = row["text_tokens"]
    steps = row["decode_steps"]
    assert row["cache_visual_by_layer"] == [k] * layers
    assert row["hidden_length_by_layer"] == [text + k] * layers
    assert row["prefill_key_lengths"] == row["prefill_value_lengths"] == [text + k] * layers
    assert row["final_key_lengths"] == row["final_value_lengths"] == [text + k + steps] * layers
    assert 1 <= len(row["generated_ids"]) <= 16 and steps == len(row["generated_ids"]) - 1
    assert row["ttft_ms"] >= row["llm_prefill_ms"] > 0 and row["peak_cuda_allocated_mib"] > 0
    assert row["partition_ms"] >= 0 and row["decode_ms"] >= 0
    if name == PRIMARY and "partition_stats" in row:
        st = row["partition_stats"]
        assert st["groups"] == k and st["residual_groups"] == kb
        assert st["total_mass"] == row["visual_mass_sum"]
    json.dumps(row, allow_nan=False)


def run_cell(bench, block, dataset, examples, shard, retention, name, layers):
    path = shard_file(block, dataset, retention, name, shard)
    expected = {item["id"]: item for item, _ in examples}
    done = set()
    for row in log_rows(path, recover=True):
        assert row["id"] not in done
        verify_row_5e(row, expected[row["id"]], dataset, shard, retention, name, layers)
        done.add(row["id"])
    pending = [(item, row) for item, row in examples if item["id"] not in done]
    if not pending:
        print(f"[{block}] {dataset} {retention}% {name} shard {shard}: already complete ({len(done)})", flush=True)
        return

    method = replace(stage1.CONFIG, retention=retention, mass=(name != NO_BIAS))
    bench.pilot.capture_partition = False
    ranked = sorted(examples, key=lambda pair: pair[0]["visual_tokens"])
    for item, row in (ranked[0], ranked[len(ranked) // 2], ranked[-1]):
        bench.run(name, method, item, row, measure=False)

    bench.pilot.capture_partition = (name == PRIMARY)
    scorer = {
        "ChartQA": None,
        "TextVQA": lambda pred, refs: textvqa_scores(pred, refs)[0],
        "DocVQA": docvqa_score,
    }[dataset]

    t0 = time.monotonic()
    print(f"[{block}] {dataset} {retention}% {name} shard {shard}: {len(pending)} pending", flush=True)
    with path.open("a", encoding="utf-8", newline="\n") as log:
        for i, (item, row) in enumerate(pending, 1):
            compiled = counters["stats"]["unique_graphs"]
            result = bench.run(name, method, item, row, measure=True, scorer=scorer)
            retimed = counters["stats"]["unique_graphs"] != compiled
            if retimed:
                compiled = counters["stats"]["unique_graphs"]
                tokens = result["generated_ids"]
                result = bench.run(name, method, item, row, measure=True, scorer=scorer)
                assert tokens == result["generated_ids"] and compiled == counters["stats"]["unique_graphs"]
            gate = bench.pilot.last_gate
            steps = result["decode_steps"]
            result.update(
                dataset=dataset,
                cluster=item["cluster"],
                retention_pct=retention,
                shard=shard,
                planned_anchor_tokens=gate["ka"],
                planned_residual_tokens=gate["kb"],
                gate_active=gate["active"],
                gate_eta=gate["eta"],
                gate_adj_cos=gate["adj_cos"],
                gate_score_cv=gate["score_cv"],
                flex_recompiled_and_retimed=retimed,
                decode_ms_per_token=result["decode_ms"] / steps if steps else 0.0,
            )
            if dataset == "TextVQA":
                result["score_count_over_3"] = textvqa_scores(result["prediction"], result["labels"])[1]
            if name == PRIMARY:
                result["partition_stats"] = stage1.partition_stats(*bench.pilot.last_partition)
                bench.pilot.last_partition = None
            verify_row_5e(result, item, dataset, shard, retention, name, layers)
            log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
            if i % 250 == 0 or i == len(pending):
                print(f"[{block}] {dataset} {retention}% {name} s{shard}: {i}/{len(pending)} ({time.monotonic()-t0:.1f}s)", flush=True)


def run_worker(block, shard):
    OUT.mkdir(parents=True, exist_ok=True)
    if block == "E":
        bench, layers = make_gated_bench("3B")
        for dataset in ("ChartQA", "TextVQA"):
            index, _ = stage1.official_index(dataset)
            examples = stage1.read_examples(dataset, index[shard::2])
            bench.prompt_suffix = SUFFIX[dataset]
            for ret in (20, 10):
                run_cell(bench, "E", dataset, examples, shard, ret, PRIMARY, layers)
            del examples
    elif block == "A":
        bench, layers = make_gated_bench("7B")
        for dataset in ("ChartQA", "TextVQA", "DocVQA"):
            index, _ = stage1.official_index(dataset)
            examples = stage1.read_examples(dataset, index[shard::2])
            bench.prompt_suffix = SUFFIX[dataset]
            for ret in (20, 10):
                run_cell(bench, "A", dataset, examples, shard, ret, PRIMARY, layers)
            del examples
    elif block == "BD":
        bench, layers = make_gated_bench("7B")
        # 1. ChartQA 2,500 gated no_mass_bias (20% & 10%) + 50% Pareto (QuadMass)
        index, _ = stage1.official_index("ChartQA")
        examples = stage1.read_examples("ChartQA", index[shard::2])
        bench.prompt_suffix = SUFFIX["ChartQA"]
        for ret in (20, 10):
            run_cell(bench, "B", "ChartQA", examples, shard, ret, NO_BIAS, layers)
        run_cell(bench, "D", "ChartQA", examples, shard, 50, PRIMARY, layers)
        del examples
        # 2. TextVQA 5,000 50% Pareto (QuadMass)
        index, _ = stage1.official_index("TextVQA")
        examples = stage1.read_examples("TextVQA", index[shard::2])
        bench.prompt_suffix = SUFFIX["TextVQA"]
        run_cell(bench, "D", "TextVQA", examples, shard, 50, PRIMARY, layers)
        del examples
    else:
        raise ValueError(block)


def launch_all():
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    for block in ("E", "A", "BD"):
        t_blk = time.monotonic()
        print(f"=== Launching Block {block} on GPU 0 and GPU 1 ===", flush=True)
        procs = []
        for shard in (0, 1):
            log_path = OUT / f"block_{block}_gpu{shard}.log"
            fh = log_path.open("a", encoding="utf-8")
            procs.append((fh, subprocess.Popen(
                [sys.executable, "-u", __file__, "worker", "--block", block, "--shard", str(shard)],
                stdout=fh, stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(shard)},
            )))
        codes = []
        for fh, p in procs:
            codes.append(p.wait())
            fh.close()
        assert all(c == 0 for c in codes), f"Block {block} failed with {codes}"
        print(f"=== Block {block} COMPLETE in {time.monotonic()-t_blk:.1f}s (total {time.monotonic()-t_all:.1f}s) ===", flush=True)
    (OUT / "STAGE_5E_COMPLETE.txt").write_text(f"DONE in {time.monotonic()-t_all:.1f}s\n", encoding="utf-8")
    print(f"ALL STAGE 5E BLOCKS COMPLETE in {time.monotonic()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("all")
    w = sub.add_parser("worker")
    w.add_argument("--block", choices=("E", "A", "BD"), required=True)
    w.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = p.parse_args()
    if args.cmd == "all":
        launch_all()
    else:
        run_worker(args.block, args.shard)
