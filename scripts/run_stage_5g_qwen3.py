"""Stage 5G: Full official zero-calibration cross-generation transfer on Qwen3-VL-8B-Instruct
(36 layers, 32 Q / 8 KV heads, QK-Norm, interleaved M-RoPE, DeepStack [8,16,24]).

Uses the matched Post-DeepStack compression boundary (cut=3, right after DeepStack visual
feature injection finishes at layers 0, 1, 2; 33/36 = 91.7% of decoder layers compressed).
Evaluates ALL 12,849 official questions (ChartQA 2,500 + TextVQA 5,000 + DocVQA 5,349)
at 20% retention across both idle RTX 4090s (shard 0 on GPU 0, shard 1 on GPU 1) for:
  Full (100%), FastV (20%), DivPrune (20%), S2Prune (20%), L3-Uniform-TopK (20%, Kb=0), QuadMass (20%, cap24)
with exact physical K & V length verification on all 36 layers for every prediction.
"""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import torch
from torch._dynamo.utils import counters
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from quadmass_baselines import divprune_indices, s2prune_indices, topk
from quadmass_chartqa import MAX_NEW_TOKENS, relaxed_correct
from quadmass_gated import coherence_contrast_gate
from quadmass_qwen3 import (
    Qwen3Pilot,
    merge_ap_with_deepstack,
    prompt_attention_qwen3,
)
import run_stage_5b1 as stage1
from run_main_7b import SUFFIX, docvqa_score, log_rows, textvqa_scores

MODEL_DIR = os.environ.get("QWEN3_MODEL_DIR", "Qwen/Qwen3-VL-8B-Instruct")
MIN_PIXELS = 4 * 32 * 32
MAX_PIXELS = 1605632  # Matches Qwen2.5-VL exact max pixel budget (2048 * 28 * 28)
OUT = Path("results/stage_5g_qwen3")
DATASETS = ("ChartQA", "TextVQA", "DocVQA")
METHOD_NAMES = ("Full", "FastV", "DivPrune", "S2Prune", "L3-Uniform-TopK", "QuadMass")
CUT = 3  # Earliest post-DeepStack boundary (layers 0,1,2 inject DeepStack features; 3..35 compressed)
LAYERS = 36


def cell_path(dataset, retention, name, shard):
    return OUT / f"Q3_cut3_{dataset}_{retention}_{name}_shard{shard}.jsonl"


def relaxed_chartqa(pred, labels):
    return 1.0 if any(relaxed_correct(pred, l) for l in labels) else 0.0


def prepare_example(processor, model, pilot, raw, suffix, device):
    with Image.open(io.BytesIO(raw["image"]["bytes"])) as im:
        image = im.convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": raw["query"] + suffix},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    features = processor(text=[text], images=[image], return_tensors="pt")
    ids = features["input_ids"]
    _, hp, wp = features["image_grid_thw"][0].tolist()
    h, w = hp // 2, wp // 2
    is_image = ids == model.config.image_token_id
    indices = torch.where(is_image[0])[0]
    assert indices.numel() == h * w and int(indices[-1]) - int(indices[0]) == h * w - 1
    start = int(indices[0])

    q_start = text.rindex(raw["query"] + suffix)
    q_end = q_start + len(raw["query"])
    compact = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    picked = []
    for i, (left, right) in enumerate(compact["offset_mapping"]):
        if right > q_start and left < q_end:
            assert not text[max(left, q_end):right].strip()
            expanded = i + h * w - 1
            assert ids[0, expanded].item() == compact["input_ids"][i]
            picked.append(expanded)
    assert picked
    picked.append(ids.shape[1] - 1)
    clean_queries = torch.tensor(picked, device=device)

    mm_types = features.get("mm_token_type_ids")
    if mm_types is None:
        mm_types = is_image.int()
    positions, _ = pilot.inner.get_rope_index(
        ids, mm_token_type_ids=mm_types, image_grid_thw=features["image_grid_thw"]
    )
    ids_d, pos_d = ids.to(device), positions.to(device)
    enc = pilot.inner.get_image_features(
        features["pixel_values"].to(device),
        features["image_grid_thw"].to(device),
        return_dict=True,
    )
    vis = enc.pooler_output[0]
    ds = [feat[0] for feat in enc.deepstack_features]
    hidden = pilot.lm.embed_tokens(ids_d)
    hidden[0, start:start + h * w] = vis.to(hidden.dtype)
    return hidden, pos_d, start, h, w, ds, clean_queries, image


def verify_row_q3(row, item, dataset, retention, name, layers=LAYERS):
    assert row["id"] == item["id"] and row["cluster"] == item["cluster"]
    assert row["subset"] == item["subset"] and row["dataset"] == dataset
    assert row["retention_pct"] == retention and row["method"] == name
    hw = row["input_visual_tokens"]
    text = row["text_tokens"]
    steps = row["decode_steps"]
    k = hw if name == "Full" else (retention * hw + 99) // 100
    visual = [hw] * layers if name == "Full" else [hw] * CUT + [k] * (layers - CUT)
    prefill = [text + n for n in visual]
    assert row["cache_visual_by_layer"] == visual and row["visual_tokens_downstream"] == k
    assert row["hidden_length_by_layer"] == prefill
    assert row["prefill_key_lengths"] == row["prefill_value_lengths"] == prefill
    assert row["final_key_lengths"] == row["final_value_lengths"] == [n + steps for n in prefill]
    if name == "QuadMass":
        kb = row["planned_residual_tokens"]
        assert row["planned_anchor_tokens"] == k - kb
        assert kb in (0, min(k // 5, 24, max(0, k - 1)))
        assert row["gate_active"] == (kb > 0)
        assert row["visual_mass_sum"] == (hw if kb > 0 else k)
    elif name == "L3-Uniform-TopK":
        assert row["planned_anchor_tokens"] == k and row["planned_residual_tokens"] == 0
        assert row["visual_mass_sum"] == k
    assert 1 <= len(row["generated_ids"]) <= MAX_NEW_TOKENS and steps == len(row["generated_ids"]) - 1
    assert row["ttft_ms"] >= row["llm_prefill_ms"] > 0
    json.dumps(row, allow_nan=False)


@torch.inference_mode()
def run_cut3_method(pilot, processor, stop_ids, item, raw, ds_name, retention, name, prepared, vis_ms, scorer, shard, measure=True):
    hidden, pos, start, h, w, ds, cq, image = prepared
    n = h * w
    stop_v = start + n
    text_len = hidden.shape[1] - n
    vision = slice(start, stop_v)
    budget = n if name == "Full" else (retention * n + 99) // 100
    cut = 0 if name == "Full" else CUT

    def _exec():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cache = DynamicCache(config=pilot.lm.config)
        rotary = pilot.lm.rotary_emb(hidden, pos)
        h_cur = hidden.clone()
        bias = None
        masses = None
        gate = None
        part_ev = None
        hidden_lengths = []

        if name == "Full":
            for li in range(LAYERS):
                hidden_lengths.append(h_cur.shape[1])
                h_cur = pilot._run_layer(li, h_cur, rotary, cache, None, ds[li] if li < 3 else None, start, n)
            p_new = pos
        else:
            h_l2 = None
            for li in range(CUT):
                if li == CUT - 1:
                    h_l2 = h_cur[0, vision].clone()
                hidden_lengths.append(h_cur.shape[1])
                h_cur = pilot._run_layer(li, h_cur, rotary, cache, None, ds[li], start, n)
            vis = h_cur[0, vision]
            if measure:
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev0.record()
            if name == "FastV":
                sc = prompt_attention_qwen3(pilot.lm.layers[CUT], h_cur, rotary, slice(-1, None), vision)
                idx = topk(sc, budget)
                v_out, p_out = vis[idx], pos[:, 0, start + idx]
            elif name == "DivPrune":
                idx = divprune_indices(vis, budget)
                v_out, p_out = vis[idx], pos[:, 0, start + idx]
            elif name == "S2Prune":
                erc = (vis - h_l2).float().norm(dim=-1)
                idx = s2prune_indices(erc, image, h, w, budget)
                v_out, p_out = vis[idx], pos[:, 0, start + idx]
            else:
                sc = prompt_attention_qwen3(pilot.lm.layers[CUT], h_cur, rotary, cq, vision)
                if name == "L3-Uniform-TopK":
                    kb = 0
                    gate = {"ka": budget, "kb": 0, "active": False, "eta": 0.0, "adj_cos": 0.0, "score_cv": 0.0}
                else:
                    gate = coherence_contrast_gate(vis, sc, h, w, budget, tau=0.18, residual_cap=24)
                    kb = gate["kb"]
                v_out, _, p_out, masses, _, _, _, _, _ = merge_ap_with_deepstack(
                    vis, [], pos[:, 0, vision], h, w, budget, sc, kb, beta=0.5
                )
                if kb > 0:
                    bias = h_cur.new_zeros(text_len + budget, dtype=torch.float32)
                    bias[start:start + budget] = masses.float().log()
            if measure:
                ev1.record()
                part_ev = (ev0, ev1)
            h_new = torch.cat((h_cur[:, :start], v_out[None], h_cur[:, stop_v:]), dim=1)
            p_new = torch.cat((pos[:, :, :start], p_out[:, None], pos[:, :, stop_v:]), dim=2)
            r_new = pilot.lm.rotary_emb(h_new, p_new)
            for li in range(CUT, LAYERS):
                hidden_lengths.append(h_new.shape[1])
                h_new = pilot._run_layer(li, h_new, r_new, cache, bias)
            h_cur = h_new

        logits = pilot._logits(h_cur)
        first = logits.argmax(-1).item()
        torch.cuda.synchronize()
        llm_ms = (time.perf_counter() - t0) * 1000.0

        cache_lengths = [cache.get_seq_length(i) for i in range(LAYERS)]
        k_pre = [l.keys.shape[-2] for l in cache.layers]
        v_pre = [l.values.shape[-2] for l in cache.layers]
        assert k_pre == v_pre == cache_lengths

        toks = [first]
        sl = logits
        followups = 0
        td = time.perf_counter()
        for step in range(MAX_NEW_TOKENS - 1):
            if toks[-1] in stop_ids:
                break
            h_d = pilot.lm.embed_tokens(sl.argmax(-1).reshape(1, 1))
            p_d = p_new[:, :, -1:] + 1 + step
            r_d = pilot.lm.rotary_emb(h_d, p_d)
            b_ext = None if bias is None else torch.cat((bias, bias.new_zeros(step + 1)))
            for li in range(LAYERS):
                h_d = pilot._run_layer(li, h_d, r_d, cache, b_ext if li >= cut else None)
            sl = pilot._logits(h_d)
            toks.append(sl.argmax(-1).item())
            followups += 1
        torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - td) * 1000.0

        k_fin = [l.keys.shape[-2] for l in cache.layers]
        v_fin = [l.values.shape[-2] for l in cache.layers]
        assert k_fin == v_fin == [x + followups for x in cache_lengths]
        part_ms = part_ev[0].elapsed_time(part_ev[1]) if part_ev else 0.0
        del cache
        return toks, followups, llm_ms, dec_ms, part_ms, hidden_lengths, cache_lengths, k_pre, v_pre, k_fin, v_fin, masses, gate

    if not measure:
        _exec()
        return None

    compiled = counters["stats"]["unique_graphs"]
    out = _exec()
    retimed = counters["stats"]["unique_graphs"] != compiled
    if retimed:
        compiled = counters["stats"]["unique_graphs"]
        prev_toks = out[0]
        out = _exec()
        assert out[0] == prev_toks and compiled == counters["stats"]["unique_graphs"]

    toks, followups, llm_ms, dec_ms, part_ms, hidden_lengths, cache_lengths, k_pre, v_pre, k_fin, v_fin, masses, gate = out
    ans = processor.tokenizer.decode(toks, skip_special_tokens=True).strip()
    rec = {
        "id": item["id"],
        "cluster": item["cluster"],
        "subset": item["subset"],
        "dataset": ds_name,
        "method": name,
        "cut": cut,
        "retention_pct": retention,
        "shard": shard,
        "gpu": int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]),
        "query": raw["query"],
        "labels": raw["label"],
        "prediction": ans,
        "generated_ids": toks,
        "score": scorer(ans, raw["label"]),
        "ttft_ms": vis_ms + llm_ms,
        "llm_prefill_ms": llm_ms,
        "vision_and_input_ms": vis_ms,
        "partition_ms": part_ms,
        "decode_ms": dec_ms if followups else 0.0,
        "decode_steps": followups,
        "decode_ms_per_token": (dec_ms / followups) if followups else 0.0,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "text_tokens": text_len,
        "input_visual_tokens": n,
        "visual_tokens_downstream": cache_lengths[-1] - text_len,
        "cache_visual_by_layer": [x - text_len for x in cache_lengths],
        "hidden_length_by_layer": hidden_lengths,
        "prefill_key_lengths": k_pre,
        "prefill_value_lengths": v_pre,
        "final_key_lengths": k_fin,
        "final_value_lengths": v_fin,
        "flex_recompiled_and_retimed": retimed,
    }
    if ds_name == "TextVQA":
        rec["score_count_over_3"] = textvqa_scores(ans, raw["label"])[1]
    if masses is not None:
        rec["visual_mass_sum"] = int(masses.sum())
    if gate is not None:
        rec.update(
            planned_anchor_tokens=gate["ka"],
            planned_residual_tokens=gate["kb"],
            gate_active=gate["active"],
            gate_eta=gate["eta"],
            gate_adj_cos=gate["adj_cos"],
            gate_score_cv=gate["score_cv"],
        )
    verify_row_q3(rec, item, ds_name, retention, name, layers=LAYERS)
    return rec


@torch.inference_mode()
def run_worker(shard, datasets, retention):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    processor = AutoProcessor.from_pretrained(
        MODEL_DIR, local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, local_files_only=True,
        device_map={"": "cuda:0"}, attn_implementation="sdpa", use_kernels=False,
    ).eval()
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    pilot = Qwen3Pilot(model)

    cells = [(100, "Full")] + [(retention, m) for m in METHOD_NAMES if m != "Full"]

    for ds_name in datasets:
        index, _ = stage1.official_index(ds_name)
        my_items = index[shard::2]
        scorer = {
            "ChartQA": relaxed_chartqa,
            "TextVQA": lambda p, refs: textvqa_scores(p, refs)[0],
            "DocVQA": docvqa_score,
        }[ds_name]

        paths = {cell: cell_path(ds_name, cell[0], cell[1], shard) for cell in cells}
        done_sets = [{r["id"] for r in log_rows(p, recover=True)} for p in paths.values()]
        done_all = set.intersection(*done_sets) if done_sets else set()
        for cell, p in paths.items():
            if p.exists():
                kept = [r for r in log_rows(p, recover=True) if r["id"] in done_all]
                tmp = p.with_suffix(".tmp")
                with tmp.open("w", encoding="utf-8", newline="\n") as fh:
                    for r in kept:
                        fh.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
                tmp.replace(p)

        pending = [it for it in my_items if it["id"] not in done_all]
        print(f"[Q3 cut=3 s{shard}] {ds_name}: {len(done_all)}/{len(my_items)} done, {len(pending)} pending x {len(cells)} cells", flush=True)
        if not pending:
            continue

        ranked = sorted(my_items, key=lambda x: x["visual_tokens"])
        for it, raw in stage1.read_examples(ds_name, [ranked[0], ranked[len(ranked) // 2], ranked[-1]]):
            prep = prepare_example(processor, model, pilot, raw, SUFFIX[ds_name], device)
            for ret, name in cells:
                run_cut3_method(pilot, processor, stop_ids, it, raw, ds_name, ret, name, prep, 0.0, scorer, shard, measure=False)
            del prep

        handles = {cell: p.open("a", encoding="utf-8", newline="\n") for cell, p in paths.items()}
        t0 = time.monotonic()
        try:
            for i, (item, raw) in enumerate(stage1.read_examples(ds_name, pending), 1):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                ts = time.perf_counter()
                prep = prepare_example(processor, model, pilot, raw, SUFFIX[ds_name], device)
                torch.cuda.synchronize()
                vis_ms = (time.perf_counter() - ts) * 1000.0

                for ret, name in cells:
                    rec = run_cut3_method(pilot, processor, stop_ids, item, raw, ds_name, ret, name, prep, vis_ms, scorer, shard, measure=True)
                    handles[(ret, name)].write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                del prep

                if i % 25 == 0 or i == len(pending):
                    for fh in handles.values():
                        fh.flush()
                        os.fsync(fh.fileno())
                if i % 150 == 0 or i == len(pending):
                    dt = time.monotonic() - t0
                    rate = i / dt if dt > 0 else 0.0
                    eta = (len(pending) - i) / rate / 60.0 if rate > 0 else 0.0
                    print(f"[Q3 cut=3 s{shard}] {ds_name}: {len(done_all)+i}/{len(my_items)} ({dt/60:.1f}m, {rate:.2f} q/s, ETA {eta:.1f}m)", flush=True)
        finally:
            for fh in handles.values():
                fh.flush()
                fh.close()
        print(f"[Q3 cut=3 s{shard}] {ds_name} COMPLETE!", flush=True)


def launch(datasets, retention):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    procs = []
    for sh in (0, 1):
        lp = OUT / f"qwen3_cut3_gpu{sh}.log"
        fh = lp.open("a", encoding="utf-8")
        procs.append((fh, subprocess.Popen(
            [
                sys.executable, "-u", __file__, "worker",
                "--shard", str(sh),
                "--datasets", ",".join(datasets),
                "--retention", str(retention),
            ],
            stdout=fh, stderr=subprocess.STDOUT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(sh)},
        )))
    codes = []
    for fh, p in procs:
        codes.append(p.wait())
        fh.close()
    assert all(c == 0 for c in codes), f"Failed with codes {codes}"
    (OUT / "STAGE_5G_COMPLETE.txt").write_text(f"DONE in {(time.monotonic()-t0)/60:.1f}m\n", encoding="utf-8")
    print(f"ALL STAGE 5G QWEN3-VL-8B COMPLETE in {(time.monotonic()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--datasets", default="ChartQA,TextVQA,DocVQA")
    la.add_argument("--retention", type=int, default=20)
    wk = sub.add_parser("worker")
    wk.add_argument("--shard", type=int, choices=(0, 1), required=True)
    wk.add_argument("--datasets", default="ChartQA,TextVQA,DocVQA")
    wk.add_argument("--retention", type=int, default=20)
    args = p.parse_args()
    ds_list = [s for s in args.datasets.split(",") if s]
    if args.cmd == "launch":
        launch(ds_list, args.retention)
    else:
        run_worker(args.shard, ds_list, args.retention)
