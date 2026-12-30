"""Comprehensive unit & real-model verification for QuadMass on Qwen3-VL-8B-Instruct (DeepStack + QK-Norm)."""

import io
import os
from pathlib import Path
import sys
import time

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from quadmass_qwen3 import (
    QWEN3_METHODS,
    Qwen3Pilot,
    merge_ap_with_deepstack,
)
import run_stage_5b1 as stage1

MODEL_DIR = os.environ.get("QWEN3_MODEL_DIR", "Qwen/Qwen3-VL-8B-Instruct")
MIN_PIXELS = 4 * 32 * 32
MAX_PIXELS = 1605632  # Matches Qwen2.5-VL max pixel budget (2048 * 28 * 28 = 1,605,632)


def test_deepstack_pooling_exactness():
    torch.manual_seed(7)
    h, w, d, budget, kb = 12, 15, 64, 36, 7
    n = h * w
    visual = torch.randn(n, d, device="cuda", dtype=torch.float32)
    deepstack = [torch.randn(n, d, device="cuda", dtype=torch.float32) for _ in range(3)]
    score = torch.randn(n, device="cuda", dtype=torch.float32)
    ys = torch.arange(h, device="cuda").repeat_interleave(w)
    xs = torch.arange(w, device="cuda").repeat(h)
    ts = torch.zeros_like(ys)
    positions = torch.stack((ts, ys, xs), dim=0)

    vis_out, ds_out, pos_out, masses, is_anchor, anchors, rects, reps, order = merge_ap_with_deepstack(
        visual, deepstack, positions, h, w, budget, score, kb, beta=0.5
    )
    assert vis_out.shape == (budget, d)
    assert all(x.shape == (budget, d) for x in ds_out)
    assert int(masses.sum()) == n
    assert int(is_anchor.sum()) == budget - kb

    # Manual reference pooling over identical anchors & Ward rectangles
    anchor_set = set(anchors.tolist())
    covered = set(anchor_set)
    ref_vis = [visual[a] for a in anchors.tolist()]
    ref_ds = [[feat[a] for a in anchors.tolist()] for feat in deepstack]
    for a, b, c, dd in rects.tolist():
        members = [y * w + x for y in range(a, b) for x in range(c, dd) if (y * w + x) not in anchor_set]
        assert members
        assert not (covered & set(members))
        covered.update(members)
        idx = torch.tensor(members, device="cuda")
        ref_vis.append(visual[idx].mean(0))
        for li, feat in enumerate(deepstack):
            ref_ds[li].append(feat[idx].mean(0))
    assert len(covered) == n
    ref_vis_t = torch.stack(ref_vis)[order]
    assert (vis_out - ref_vis_t).abs().max().item() < 1e-4, (vis_out - ref_vis_t).abs().max().item()
    for li in range(3):
        ref_ds_t = torch.stack(ref_ds[li])[order]
        err = (ds_out[li] - ref_ds_t).abs().max().item()
        assert err < 1e-4, (li, err)
    print(f"PASS test_deepstack_pooling_exactness (n={n}, K={budget}, Kb={kb}, max_err < 1e-4)")


def prepare_qwen3(processor, model, pilot, image, question, suffix, device):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question + suffix},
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
    # Clean question + assistant trigger indices
    q_start = text.rindex(question + suffix)
    q_end = q_start + len(question)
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
    pv = features["pixel_values"].to(device)
    grid = features["image_grid_thw"].to(device)
    enc = pilot.inner.get_image_features(pv, grid, return_dict=True)
    vis = enc.pooler_output[0]
    ds = [feat[0] for feat in enc.deepstack_features]
    hidden = pilot.lm.embed_tokens(ids_d)
    hidden[0, start:start + h * w] = vis.to(hidden.dtype)
    return features, hidden, pos_d, start, h, w, ds, clean_queries


@torch.inference_mode()
def main():
    test_deepstack_pooling_exactness()
    device = torch.device("cuda:0")
    print(f"Loading {MODEL_DIR} on {device}...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        MODEL_DIR, local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, local_files_only=True,
        device_map={"": "cuda:0"}, attn_implementation="sdpa", use_kernels=False,
    ).eval()
    print(f"Loaded in {time.time()-t0:.1f}s | layers={model.model.language_model.config.num_hidden_layers} "
          f"heads={model.model.language_model.config.num_attention_heads} "
          f"kv_heads={model.model.language_model.config.num_key_value_heads}")

    # Load 1 ChartQA example and 1 large DocVQA example
    c_idx, _ = stage1.official_index("ChartQA")
    c_item, c_raw = stage1.read_examples("ChartQA", [c_idx[0]])[0]
    with Image.open(io.BytesIO(c_raw["image"]["bytes"])) as im:
        c_img = im.convert("RGB")

    d_idx, _ = stage1.official_index("DocVQA")
    d_max = max(d_idx, key=lambda x: x["visual_tokens"])
    d_item, d_raw = stage1.read_examples("DocVQA", [d_max])[0]
    with Image.open(io.BytesIO(d_raw["image"]["bytes"])) as im:
        d_img = im.convert("RGB")

    # 1. Native HF forward check (BEFORE wrapping attention impl)
    pilot_tmp_inner = model.model
    mm_args = processor(
        text=[processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image", "image": c_img},
                {"type": "text", "text": c_raw["query"] + stage1.SUFFIX["ChartQA"]},
            ]}],
            tokenize=False, add_generation_prompt=True
        )],
        images=[c_img], return_tensors="pt"
    )
    mm_args_dev = {k: v.to(device) for k, v in mm_args.items()}
    native_out = model(**mm_args_dev, use_cache=True)
    native_logits = native_out.logits[:, -1:]
    native_gen = model.generate(**mm_args_dev, max_new_tokens=16, do_sample=False)
    native_ids = native_gen[0, mm_args_dev["input_ids"].shape[1]:].tolist()
    native_ans = processor.tokenizer.decode(native_ids, skip_special_tokens=True).strip()
    print(f"Native HF ChartQA[0]: ans={native_ans!r} ids={native_ids}")

    # 2. Wrap in Qwen3Pilot & verify exact Full prefill + decode match
    pilot = Qwen3Pilot(model)
    _, h_c, p_c, st_c, hc, wc, ds_c, cq_c = prepare_qwen3(
        processor, model, pilot, c_img, c_raw["query"], stage1.SUFFIX["ChartQA"], device
    )
    full_c = pilot.prefill(h_c.clone(), p_c.clone(), st_c, hc, wc, ds_c, cq_c, QWEN3_METHODS["Full"], image=c_img)
    diff = (full_c.logits.float() - native_logits.float()).abs().max().item()
    print(f"PASS Full prefill vs native HF max logit delta = {diff:.6g} (grid={hc}x{wc}, N={hc*wc})")
    assert diff < 0.25, diff

    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    toks = [full_c.logits.argmax(-1).item()]
    step_l = full_c.logits
    for step in range(15):
        if toks[-1] in stop_ids:
            break
        step_l = pilot.decode(step_l.argmax(-1), full_c, step)
        toks.append(step_l.argmax(-1).item())
    ans = processor.tokenizer.decode(toks, skip_special_tokens=True).strip()
    print(f"Pilot Full decode: ans={ans!r} ids={toks}")
    assert toks == native_ids, (toks, native_ids)
    print("PASS Exact token-for-token decode parity with HF model.generate!")

    # 3. Verify all methods & 36/36 physical KV lengths on ChartQA[0] AND largest DocVQA!
    for tag, img, raw in (("ChartQA[0]", c_img, c_raw), ("DocVQA_MAX", d_img, d_raw)):
        ds_name = "ChartQA" if "ChartQA" in tag else "DocVQA"
        torch.cuda.reset_peak_memory_stats()
        _, h_in, p_in, st, hh, ww, ds_in, cq = prepare_qwen3(
            processor, model, pilot, img, raw["query"], stage1.SUFFIX[ds_name], device
        )
        n = hh * ww
        text_len = h_in.shape[1] - n
        print(f"\n=== {tag} grid={hh}x{ww} (N={n}, text={text_len}) ===")
        for name, meth in QWEN3_METHODS.items():
            t_s = time.perf_counter()
            pf = pilot.prefill(h_in.clone(), p_in.clone(), st, hh, ww, ds_in, cq, meth, image=img, measure=True)
            first = pf.logits.argmax(-1).item()
            k_pre = [l.keys.shape[-2] for l in pf.cache.layers]
            v_pre = [l.values.shape[-2] for l in pf.cache.layers]
            assert k_pre == v_pre == pf.cache_lengths and len(k_pre) == 36
            out_toks = [first]
            sl = pf.logits
            for step in range(15):
                if out_toks[-1] in stop_ids:
                    break
                sl = pilot.decode(sl.argmax(-1), pf, step)
                out_toks.append(sl.argmax(-1).item())
            steps = len(out_toks) - 1
            k_fin = [l.keys.shape[-2] for l in pf.cache.layers]
            v_fin = [l.values.shape[-2] for l in pf.cache.layers]
            assert k_fin == v_fin == [x + steps for x in pf.cache_lengths]
            pred = processor.tokenizer.decode(out_toks, skip_special_tokens=True).strip()
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"  {name:16s} pred={pred!r:20s} vis_kv[-1]={k_pre[-1]-text_len:4d} "
                  f"gate={pf.gate['eta']:.3f}({'ON' if pf.gate['active'] else 'OFF'}) " if pf.gate else
                  f"  {name:16s} pred={pred!r:20s} vis_kv[-1]={k_pre[-1]-text_len:4d} ",
                  f"peak={peak:.0f}MiB {(time.perf_counter()-t_s)*1000:.0f}ms")

    print("\nALL QWEN3-VL UNIT & REAL-MODEL TESTS PASSED!")


if __name__ == "__main__":
    main()
