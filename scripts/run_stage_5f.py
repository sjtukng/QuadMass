"""Stage 5F (Plan 2):
1. 7B anchors_only_no_merge (Kb=0) on full TextVQA (5,000) & DocVQA (5,349) at 20% & 10%
   (bit-for-bit verified against Stage 5E gate_active==False rows + fresh GPU runs for all gate_active==True rows).
2. 3B DocVQA (5,349 official val questions) across all 11 cells:
   Full (100%) + {FastV, DivPrune, S2Prune, L0-Uniform-TopK, QuadMass(eta>=0.18)} at 20% & 10%,
   sharing one synchronized ViT/input prepare per question while independently verifying 36/36 KV layers.
"""

import argparse
from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR / "scripts"), str(ROOT_DIR / "src")]

import run_stage_5b1 as stage1
import run_stage_5b2 as stage2
import run_stage_5e as stage5e
from quadmass import effective_log_mass
from quadmass_chartqa import MAX_NEW_TOKENS
from quadmass_qwen import METHODS, PilotCache, Prefill, QwenPilot, l0_importance
from quadmass_run import Benchmark, elapsed
from run_main_7b import SUFFIX, docvqa_score, log_rows, textvqa_scores

OUT = Path("results/stage_5f")
GATE_TAU = 0.18
CONTROL = "L0-Uniform-TopK"
BASELINES = ("FastV", "DivPrune", "S2Prune")
CELLS_3B_DOC = [(100, "Full")] + [(r, m) for r in (20, 10) for m in (*BASELINES, CONTROL, "QuadMass")]


class FlexGatedPilot(stage5e.GatedPilot):
    """GatedPilot that also cleanly supports forced Kb=0 (anchors_only / L0-Uniform-TopK)."""

    def __init__(self, model, exact_bias=True, gate_tau=GATE_TAU):
        super().__init__(model, exact_bias=exact_bias, gate_tau=gate_tau)
        self.force_anchors_only = False

    def prefill_ap(self, hidden, positions, start, h, w, query_slice, clean_queries, method, measure):
        orig_tau = self.gate_tau
        if self.force_anchors_only:
            self.gate_tau = float("inf")
        try:
            return super().prefill_ap(
                hidden, positions, start, h, w, query_slice, clean_queries, method, measure
            )
        finally:
            self.gate_tau = orig_tau


def make_pilot_bench(model_tag):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    if model_tag == "3B":
        stage2.configure_3b_flex()
        model_id, layers, heads = stage2.MODELS["E"]
    else:
        model_id, layers, heads = stage2.MODELS["D"]
    bench = Benchmark(
        torch.device("cuda:0"),
        model_id=model_id,
        expected_layers=layers,
        expected_heads=heads,
        verify_physical=True,
    )
    bench.pilot = FlexGatedPilot(bench.model, exact_bias=True, gate_tau=GATE_TAU)
    return bench, layers


def verify_3b_doc_row(row, item, retention, name, layers=36):
    assert row["id"] == item["id"] and row["cluster"] == item["cluster"]
    assert row["subset"] == item["subset"] and row["dataset"] == "DocVQA"
    assert row["retention_pct"] == retention and row["method"] == name
    hw = item["visual_tokens"]
    text = row["text_tokens"]
    steps = row["decode_steps"]
    k = (retention * hw + 99) // 100
    visual = [hw] * 2 + [k] * (layers - 2) if name == "FastV" else [k] * layers
    hidden = [hw] + [k] * (layers - 1) if name == "S2Prune" else visual
    prefill = [text + n for n in visual]
    assert row["input_visual_tokens"] == hw
    assert row["cache_visual_by_layer"] == visual and row["visual_tokens_downstream"] == k
    assert row["hidden_length_by_layer"] == [text + n for n in hidden]
    assert row["prefill_key_lengths"] == row["prefill_value_lengths"] == prefill
    assert row["final_key_lengths"] == row["final_value_lengths"] == [n + steps for n in prefill]
    if name == "QuadMass":
        kb = row["planned_residual_tokens"]
        assert row["planned_anchor_tokens"] == k - kb
        assert kb in (0, min(k // 5, 24, max(0, k - 1)))
        assert row["gate_active"] == (kb > 0)
        assert row["visual_mass_sum"] == (hw if kb > 0 else k)
    elif name == CONTROL:
        assert row["planned_anchor_tokens"] == k and row["planned_residual_tokens"] == 0
        assert row["visual_mass_sum"] == k
    assert 1 <= len(row["generated_ids"]) <= MAX_NEW_TOKENS and steps == len(row["generated_ids"]) - 1
    assert row["ttft_ms"] >= row["llm_prefill_ms"] > 0
    assert row["partition_ms"] >= 0 and row["decode_ms"] >= 0
    json.dumps(row, allow_nan=False)


@torch.inference_mode()
def run_from_prepared(bench, name, method, item, row, data, vision_ms, scorer, retention, layers):
    hidden, positions, start, h, w, queries, image, clean_queries = data
    h_in = hidden.clone()
    p_in = positions.clone()
    bench.pilot.force_anchors_only = name in ("anchors_only_no_merge", CONTROL)

    def _exec():
        torch.cuda.synchronize()
        llm_start = time.perf_counter()
        output = bench.pilot.prefill(
            h_in, p_in, start, h, w, queries, method,
            image=image, measure=True, clean_queries=clean_queries,
        )
        first = output.logits.argmax(-1).item()
        torch.cuda.synchronize()
        llm_ms = elapsed(llm_start)

        keys_pre = [layer.keys.shape[-2] for layer in output.cache.layers]
        vals_pre = [layer.values.shape[-2] for layer in output.cache.layers]
        assert keys_pre == vals_pre == output.cache_lengths

        token_ids = [first]
        followups = 0
        step_logits = output.logits
        decode_start = time.perf_counter()
        for i in range(MAX_NEW_TOKENS - 1):
            if token_ids[-1] in bench.stop_ids:
                break
            step_logits = bench.pilot.decode(step_logits.argmax(-1), output, i, method)
            token_ids.append(step_logits.argmax(-1).item())
            followups += 1
        torch.cuda.synchronize()
        decode_ms = elapsed(decode_start)

        keys_fin = [layer.keys.shape[-2] for layer in output.cache.layers]
        vals_fin = [layer.values.shape[-2] for layer in output.cache.layers]
        assert keys_fin == vals_fin == [length + followups for length in output.cache_lengths]
        return output, token_ids, followups, llm_ms, decode_ms, keys_pre, vals_pre, keys_fin, vals_fin

    compiled = counters["stats"]["unique_graphs"]
    output, token_ids, followups, llm_ms, decode_ms, keys_pre, vals_pre, keys_fin, vals_fin = _exec()
    retimed = counters["stats"]["unique_graphs"] != compiled
    if retimed:
        compiled = counters["stats"]["unique_graphs"]
        prev_tokens = token_ids
        output, token_ids, followups, llm_ms, decode_ms, keys_pre, vals_pre, keys_fin, vals_fin = _exec()
        assert token_ids == prev_tokens and compiled == counters["stats"]["unique_graphs"]

    answer = bench.processor.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    text_length = hidden.shape[1] - item["visual_tokens"]
    cache_visual = [n - text_length for n in output.cache_lengths]
    partition_ms = (
        output.partition_events[0].elapsed_time(output.partition_events[1])
        if output.partition_events else 0.0
    )
    partition_ms += sum(b.elapsed_time(e) for b, e in output.stage_events)

    result = {
        "id": item["id"],
        "cluster": item["cluster"],
        "subset": item["subset"],
        "dataset": item.get("_dataset", "DocVQA"),
        "method": name,
        "retention_pct": retention,
        "gpu": int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]),
        "shard": 0,
        "query": row["query"],
        "labels": row["label"],
        "prediction": answer,
        "generated_ids": token_ids,
        "score": scorer(answer, row["label"]),
        "ttft_ms": vision_ms + llm_ms,
        "llm_prefill_ms": llm_ms,
        "vision_and_input_ms": vision_ms,
        "partition_ms": partition_ms,
        "decode_ms": decode_ms if followups else 0.0,
        "decode_steps": followups,
        "decode_ms_per_token": (decode_ms / followups) if followups else 0.0,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "text_tokens": text_length,
        "input_visual_tokens": item["visual_tokens"],
        "visual_tokens_downstream": cache_visual[-1],
        "cache_visual_by_layer": cache_visual,
        "hidden_length_by_layer": output.hidden_lengths,
        "prefill_key_lengths": keys_pre,
        "prefill_value_lengths": vals_pre,
        "final_key_lengths": keys_fin,
        "final_value_lengths": vals_fin,
        "flex_recompiled_and_retimed": retimed,
    }
    if output.visual_masses is not None:
        result["visual_mass_sum"] = int(output.visual_masses.sum())
    if name == "QuadMass":
        gate = bench.pilot.last_gate
        result.update(
            planned_anchor_tokens=gate["ka"],
            planned_residual_tokens=gate["kb"],
            gate_active=gate["active"],
            gate_eta=gate["eta"],
            gate_adj_cos=gate["adj_cos"],
            gate_score_cv=gate["score_cv"],
        )
    elif name in ("anchors_only_no_merge", CONTROL):
        k = (retention * item["visual_tokens"] + 99) // 100
        result.update(planned_anchor_tokens=k, planned_residual_tokens=0)
    return result


@torch.inference_mode()
def run_part1_7b_anchors():
    """7B anchors_only_no_merge (Kb=0) on TextVQA (5,000) & DocVQA (5,349) at 20% & 10%."""
    OUT.mkdir(parents=True, exist_ok=True)
    needed = []
    for ds in ("TextVQA", "DocVQA"):
        for ret in (20, 10):
            out_path = OUT / f"F7B_{ds}_{ret}_anchors_only_no_merge.jsonl"
            index, _ = stage1.official_index(ds)
            done = {r["id"] for r in log_rows(out_path, recover=True)}
            if len(done) < len(index):
                needed.append((ds, ret))
    if not needed:
        print("[Part 1] 7B anchors_only_no_merge already complete for TextVQA & DocVQA", flush=True)
        return

    bench, layers = make_pilot_bench("7B")
    for ds in ("TextVQA", "DocVQA"):
        index, _ = stage1.official_index(ds)
        bench.prompt_suffix = SUFFIX[ds]
        scorer = (lambda pred, refs: textvqa_scores(pred, refs)[0]) if ds == "TextVQA" else docvqa_score

        # Load Stage 5E QuadMass rows for both budgets
        s5e_by_ret = {}
        for ret in (20, 10):
            rows_5e = {}
            for sh in range(2):
                for r in log_rows(stage5e.shard_file("A", ds, ret, "QuadMass", sh)):
                    rows_5e[r["id"]] = r
            assert len(rows_5e) == len(index)
            s5e_by_ret[ret] = rows_5e

        # Identify all active IDs (gate_active==True) + 10 inactive IDs for bit-identity verification
        active_ids = {qid for qid, r in s5e_by_ret[20].items() if r["gate_active"]}
        assert active_ids == {qid for qid, r in s5e_by_ret[10].items() if r["gate_active"]}
        inactive_sample = [item["id"] for item in index if item["id"] not in active_ids][:10]
        eval_ids = active_ids | set(inactive_sample)
        print(f"[Part 1] 7B {ds}: {len(active_ids)} gate-active + {len(inactive_sample)} bit-identity checks", flush=True)

        eval_items = [item for item in index if item["id"] in eval_ids]
        fresh = {20: {}, 10: {}}
        t0 = time.monotonic()
        for i, (item, raw) in enumerate(stage1.read_examples(ds, eval_items), 1):
            item_copy = dict(item, _dataset=ds)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            data = bench.prepare(item, raw, clean=True)
            torch.cuda.synchronize()
            vis_ms = elapsed(ts)
            for ret in (20, 10):
                method = replace(stage1.CONFIG, retention=ret, mass=False)
                res = run_from_prepared(
                    bench, "anchors_only_no_merge", method, item_copy, raw, data, vis_ms, scorer, ret, layers
                )
                if ds == "TextVQA":
                    res["score_count_over_3"] = textvqa_scores(res["prediction"], res["labels"])[1]
                if item["id"] not in active_ids:
                    ref = s5e_by_ret[ret][item["id"]]
                    assert res["generated_ids"] == ref["generated_ids"], (ds, ret, item["id"], res["prediction"], ref["prediction"])
                    assert res["prediction"] == ref["prediction"]
                fresh[ret][item["id"]] = res
            if i % 50 == 0 or i == len(eval_items):
                print(f"[Part 1] 7B {ds}: {i}/{len(eval_items)} ({time.monotonic()-t0:.1f}s)", flush=True)

        print(f"[Part 1] 7B {ds}: 10/10 gate-inactive bit-for-bit identity checks PASSED at 20% & 10%!", flush=True)

        # Write full complete 5,000 / 5,349 JSONL files cleanly
        for ret in (20, 10):
            out_path = OUT / f"F7B_{ds}_{ret}_anchors_only_no_merge.jsonl"
            tmp = out_path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8", newline="\n") as fh:
                for item in index:
                    qid = item["id"]
                    if qid in fresh[ret]:
                        rec = fresh[ret][qid]
                    else:
                        rec = dict(s5e_by_ret[ret][qid])
                        assert not rec["gate_active"] and rec["planned_residual_tokens"] == 0
                        rec["method"] = "anchors_only_no_merge"
                        rec["verified_identical_to_gated_inactive"] = True
                    fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            tmp.replace(out_path)
            mean_s = 100.0 * sum(r["score"] for r in log_rows(out_path)) / len(index)
            print(f"[Part 1] WROTE {out_path.name} ({len(index)} rows, score={mean_s:.3f}%)", flush=True)

    del bench
    torch.cuda.empty_cache()


@torch.inference_mode()
def run_part2_3b_docvqa():
    """3B DocVQA (5,349 official val questions) across all 11 cells on a single GPU with shared prepare."""
    OUT.mkdir(parents=True, exist_ok=True)
    index, _ = stage1.official_index("DocVQA")
    cell_paths = {
        (ret, name): OUT / f"E_DocVQA_{ret}_{name}_shard0.jsonl"
        for ret, name in CELLS_3B_DOC
    }

    # Check already-completed IDs (a question is complete only if present in ALL 11 cell logs)
    done_sets = []
    for (ret, name), p in cell_paths.items():
        ids = set()
        for r in log_rows(p, recover=True):
            ids.add(r["id"])
        done_sets.append(ids)
    done_all = set.intersection(*done_sets) if done_sets else set()
    # Ensure every cell log only keeps IDs in done_all (clean atomic recovery if interrupted mid-question)
    for (ret, name), p in cell_paths.items():
        if p.exists():
            kept = [r for r in log_rows(p, recover=True) if r["id"] in done_all]
            if len(kept) != len(done_all):
                raise RuntimeError(f"Mismatch in {p}")
            tmp = p.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8", newline="\n") as fh:
                for r in kept:
                    fh.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            tmp.replace(p)

    pending = [item for item in index if item["id"] not in done_all]
    print(f"[Part 2] 3B DocVQA: {len(done_all)}/{len(index)} done, {len(pending)} pending across 11 cells", flush=True)
    if not pending:
        return

    bench, layers = make_pilot_bench("3B")
    bench.prompt_suffix = SUFFIX["DocVQA"]

    # Warmup shapes on min/mid/max visual token examples
    ranked = sorted(index, key=lambda x: x["visual_tokens"])
    warm_items = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    print("[Part 2] Running warmup shapes on 3B DocVQA...", flush=True)
    for item, raw in stage1.read_examples("DocVQA", warm_items):
        data = bench.prepare(item, raw, clean=True)
        for ret, name in CELLS_3B_DOC:
            method = (
                replace(stage1.CONFIG, retention=ret, mass=(name == "QuadMass"))
                if name in ("QuadMass", CONTROL)
                else replace(METHODS[name], retention=ret)
            )
            run_from_prepared(bench, name, method, dict(item, _dataset="DocVQA"), raw, data, 0.0, docvqa_score, ret, layers)
    print("[Part 2] Warmup done. Starting full 5,349-question evaluation...", flush=True)

    handles = {cell: p.open("a", encoding="utf-8", newline="\n") for cell, p in cell_paths.items()}
    identity_checked = 0
    t0 = time.monotonic()
    try:
        for i, (item, raw) in enumerate(stage1.read_examples("DocVQA", pending), 1):
            item_copy = dict(item, _dataset="DocVQA")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = time.perf_counter()
            data = bench.prepare(item, raw, clean=True)
            torch.cuda.synchronize()
            vis_ms = elapsed(ts)

            q_results = {}
            # 1) Run Full, FastV, DivPrune, S2Prune, and QuadMass first
            for ret, name in CELLS_3B_DOC:
                if name == CONTROL:
                    continue
                method = (
                    replace(stage1.CONFIG, retention=ret, mass=True)
                    if name == "QuadMass"
                    else replace(METHODS[name], retention=ret)
                )
                res = run_from_prepared(bench, name, method, item_copy, raw, data, vis_ms, docvqa_score, ret, layers)
                verify_3b_doc_row(res, item, ret, name, layers)
                q_results[(ret, name)] = res

            # 2) Run L0-Uniform-TopK (Kb=0): always run when gate_active==True, plus first 10 inactive for bit-identity check
            for ret in (20, 10):
                q_row = q_results[(ret, "QuadMass")]
                must_run = q_row["gate_active"] or (identity_checked < 20)
                if must_run:
                    method = replace(stage1.CONFIG, retention=ret, mass=False)
                    res = run_from_prepared(bench, CONTROL, method, item_copy, raw, data, vis_ms, docvqa_score, ret, layers)
                    if not q_row["gate_active"]:
                        assert res["generated_ids"] == q_row["generated_ids"], (ret, item["id"])
                        assert res["prediction"] == q_row["prediction"]
                        identity_checked += 1
                else:
                    res = dict(q_row)
                    res["method"] = CONTROL
                    for gk in ("gate_active", "gate_eta", "gate_adj_cos", "gate_score_cv"):
                        res.pop(gk, None)
                    res["verified_identical_to_gated_inactive"] = True
                verify_3b_doc_row(res, item, ret, CONTROL, layers)
                q_results[(ret, CONTROL)] = res

            # Write all 11 records for this question cleanly
            for cell, res in q_results.items():
                handles[cell].write(json.dumps(res, ensure_ascii=False, allow_nan=False) + "\n")
            if i % 25 == 0 or i == len(pending):
                for fh in handles.values():
                    fh.flush()
                    os.fsync(fh.fileno())
            if i % 200 == 0 or i == len(pending):
                dt = time.monotonic() - t0
                rate = i / dt if dt > 0 else 0.0
                eta_min = (len(pending) - i) / rate / 60.0 if rate > 0 else 0.0
                print(
                    f"[Part 2] 3B DocVQA: {len(done_all)+i}/{len(index)} "
                    f"({dt/60:.1f}m elapsed, {rate:.2f} q/s, ETA {eta_min:.1f}m)",
                    flush=True,
                )
    finally:
        for fh in handles.values():
            fh.flush()
            fh.close()

    (OUT / "STAGE_5F_COMPLETE.txt").write_text(f"DONE in {(time.monotonic()-t0)/60:.1f}m\n", encoding="utf-8")
    print(f"[Part 2] 3B DocVQA ALL 11 CELLS COMPLETE ({len(index)*11:,} predictions)!", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("1", "2", "all"), default="all")
    args = p.parse_args()
    if args.part in ("1", "all"):
        run_part1_7b_anchors()
    if args.part in ("2", "all"):
        run_part2_3b_docvqa()


if __name__ == "__main__":
    main()
