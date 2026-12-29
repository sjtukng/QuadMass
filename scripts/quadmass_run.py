"""Run paired ChartQA validation workers and record every measured example."""

import argparse
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from quadmass_chartqa import (
    DATA, MAX_NEW_TOKENS, MAX_PIXELS, MIN_PIXELS, MODEL, PROMPT_SUFFIX,
    relaxed_correct, validation_rows,
)
from quadmass_qwen import METHODS, QwenPilot

OUTPUT = Path("results/quadmass_pilot")


def elapsed(start):
    return (time.perf_counter() - start) * 1000


class Benchmark:
    def __init__(self, device, model_id=MODEL, expected_layers=28, expected_heads=None,
                 prompt_suffix=PROMPT_SUFFIX, verify_physical=False):
        self.device = device
        self.prompt_suffix = prompt_suffix
        self.verify_physical = verify_physical
        self.processor = AutoProcessor.from_pretrained(
            model_id, local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        assert self.processor.image_processor.size == {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, local_files_only=True, device_map={"": str(device)},
            attn_implementation="sdpa", use_kernels=False).eval()
        self.pilot = QwenPilot(self.model, exact_bias=True)
        assert self.pilot.lm.config.num_hidden_layers == expected_layers
        if expected_heads is not None:
            assert self.pilot.lm.config.num_attention_heads == expected_heads
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])

    def prepare(self, record, row, clean=False):
        with Image.open(io.BytesIO(row["image"]["bytes"])) as raw:
            image = raw.convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": row["query"] + self.prompt_suffix},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        features = self.processor(text=[text], images=[image], return_tensors="pt")
        ids = features["input_ids"]
        _, hp, wp = features["image_grid_thw"][0].tolist()
        h, w = hp // 2, wp // 2
        assert [h, w] == record["post_merger_grid_hw"] and record["image_width"] == image.width
        is_image = ids == self.model.config.image_token_id
        indices = torch.where(is_image[0])[0]
        assert indices.numel() == h * w and int(indices[-1]) - int(indices[0]) == h*w - 1
        start = int(indices[0])
        end = int(torch.where(ids[0] == 151645)[0][-1])
        queries = slice(start + h * w + 1, end)
        assert end > queries.start
        positions, _ = self.pilot.inner.get_rope_index(
            ids, is_image.long(), image_grid_thw=features["image_grid_thw"])
        cpu_ids = ids
        ids, positions = ids.to(self.device), positions.to(self.device)
        visual = self.pilot.inner.get_image_features(
            features["pixel_values"].to(self.device), features["image_grid_thw"].to(self.device)
        ).pooler_output[0]
        hidden = self.pilot.lm.embed_tokens(ids)
        hidden[0, start:start + h*w] = visual
        clean_queries = None
        if clean:
            question_start = text.rindex(row["query"] + self.prompt_suffix)
            question_end = question_start + len(row["query"])
            compact = self.processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            picked = []
            for i, (left, right) in enumerate(compact["offset_mapping"]):
                if right > question_start and left < question_end:
                    assert not text[max(left, question_end):right].strip()
                    expanded = i + h*w - 1
                    assert queries.start <= expanded < queries.stop
                    assert cpu_ids[0, expanded].item() == compact["input_ids"][i]
                    picked.append(expanded)
            assert picked
            picked.append(ids.shape[1] - 1)
            clean_queries = torch.tensor(picked, device=self.device)
        return hidden, positions, start, h, w, queries, image, clean_queries

    @torch.inference_mode()
    def check_native(self, record, row):
        data = self.prepare(record, row)
        own = self.pilot.prefill(*data[:6], METHODS["Full"], image=data[6])
        config = self.pilot.lm.config
        config._attn_implementation = "sdpa"
        native = self.pilot.lm(inputs_embeds=data[0], position_ids=data[1], use_cache=True)
        native_logits = self.model.lm_head(native.last_hidden_state[:, -1:])
        config._attn_implementation = "quadmass_pilot"
        torch.testing.assert_close(own.logits, native_logits)
        return float((own.logits.float() - native_logits.float()).abs().max())

    @torch.inference_mode()
    def run(self, name, method, record, row, measure, scorer=None, capture_heads=False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ttft_start = time.perf_counter()
        data = self.prepare(record, row, clean=method.selector == "ap"
                            and method.query_mode not in {"trigger_only", "hawk_slice"})
        torch.cuda.synchronize()
        vision_complete_ms = elapsed(ttft_start)
        llm_start = time.perf_counter()
        output = self.pilot.prefill(*data[:6], method, image=data[6], measure=measure, clean_queries=data[7])
        first = output.logits.argmax(-1).item()
        torch.cuda.synchronize()
        llm_ms = elapsed(llm_start)
        ttft_ms = elapsed(ttft_start)
        physical = {}
        if self.verify_physical and measure:
            keys = [layer.keys.shape[-2] for layer in output.cache.layers]
            values = [layer.values.shape[-2] for layer in output.cache.layers]
            assert keys == values == output.cache_lengths
            physical = {"prefill_key_lengths": keys, "prefill_value_lengths": values}
        token_ids = [first]
        followups = 0
        step_logits = output.logits
        decode_start = time.perf_counter()
        for i in range(MAX_NEW_TOKENS - 1):
            if token_ids[-1] in self.stop_ids:
                break
            step_logits = self.pilot.decode(step_logits.argmax(-1), output, i, method)
            token_ids.append(step_logits.argmax(-1).item())
            followups += 1
        torch.cuda.synchronize()
        decode_ms = elapsed(decode_start)
        if not measure:
            return None
        if physical:
            keys = [layer.keys.shape[-2] for layer in output.cache.layers]
            values = [layer.values.shape[-2] for layer in output.cache.layers]
            assert keys == values == [length + followups for length in output.cache_lengths]
            physical.update(final_key_lengths=keys, final_value_lengths=values)
        answer = self.processor.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        text_length = data[0].shape[1] - record["visual_tokens"]
        cache_visual = [n - text_length for n in output.cache_lengths]
        partition_ms = (output.partition_events[0].elapsed_time(output.partition_events[1])
                        if output.partition_events else 0.0)
        stage_ms = [begin.elapsed_time(end) for begin, end in output.stage_events]
        partition_ms += sum(stage_ms)
        return {
            "id": record["id"], "subset": record["subset"], "method": name,
            "gpu": int(os.environ["CUDA_VISIBLE_DEVICES"]), "query": row["query"],
            "labels": row["label"], "prediction": answer, "generated_ids": token_ids,
            **({"score": scorer(answer, row["label"])} if scorer else {
                "correct": any(relaxed_correct(answer, label) for label in row["label"])}),
            "ttft_ms": ttft_ms, "llm_prefill_ms": llm_ms,
            "vision_and_input_ms": vision_complete_ms, "partition_ms": partition_ms,
            "decode_ms": decode_ms if followups else 0.0, "decode_steps": followups,
            "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / (1024**2),
            "text_tokens": text_length, "input_visual_tokens": record["visual_tokens"],
            "visual_tokens_downstream": cache_visual[-1], "cache_visual_by_layer": cache_visual,
            "hidden_length_by_layer": output.hidden_lengths,
            **physical,
            **({"visual_mass_sum": int(output.visual_masses.sum())}
               if output.visual_masses is not None else {}),
            **({"partition_stage_ms": stage_ms} if stage_ms else {}),
            **({"online_head_weights": output.head_weights.tolist()}
               if capture_heads and output.head_weights is not None else {}),
        }


def run_phase(bench, methods, selected, rows, path, deadline):
    with path.open("w", buffering=1, encoding="utf-8") as log:
        for name, method in methods.items():
            if time.time() >= deadline:
                return
            # Warm real per-question shapes for compiled selectors and FP32
            # bias. Native SDPA-only methods warm both ends of the size range.
            if method.selector in {"divprune", "ward", "uniform"}:
                warmups = selected
            else:
                warmups = (max(selected, key=lambda x: x["visual_tokens"]),
                           min(selected, key=lambda x: x["visual_tokens"]))
            for warm in warmups:
                if time.time() >= deadline:
                    return
                bench.run(name, method, warm, rows[warm["validation_row_index"]], measure=False)
            for record in selected:
                if time.time() >= deadline:
                    return
                value = bench.run(name, method, record, rows[record["validation_row_index"]], measure=True)
                log.write(json.dumps(value, allow_nan=False, ensure_ascii=False) + "\n")
            print(f"GPU {os.environ['CUDA_VISIBLE_DEVICES']}: {name} complete ({len(selected)})", flush=True)


def worker(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    rows = validation_rows(DATA)
    manifest = json.loads((OUTPUT / "chartqa_val64_ids.json").read_text(encoding="utf-8"))
    selected = manifest["examples"][args.shard::args.shards]
    for record in selected:
        raw = rows[record["validation_row_index"]]["image"]["bytes"]
        assert hashlib.sha256(raw).hexdigest() == record["image_file_sha256"]
    bench = Benchmark(torch.device("cuda:0"))
    print(f"Native Full prefill max logit delta: {bench.check_native(selected[0], rows[selected[0]['validation_row_index']]):g}", flush=True)
    run_phase(bench, METHODS, selected, rows, OUTPUT / f"core_gpu{args.shard}.jsonl", args.deadline)
    marker = OUTPUT / f"core_gpu{args.shard}.done"
    marker.touch()
    choice = OUTPUT / "ablation_choice.json"
    while not choice.is_file() and time.time() < args.deadline:
        time.sleep(0.5)
    if not choice.is_file():
        return
    base = METHODS[json.loads(choice.read_text(encoding="utf-8"))["winner"]]
    variants = {
        "no_mass_bias": replace(base, mass=False),
        "pure_vis_L2": replace(METHODS["QuadMass-L2"], beta=0.0),
        "last_raster_pos": replace(base, last_raster=True),
        "post_rope_kv_match": replace(base, match_kv=True),
    }
    if base.cut == 2:
        # Fixed cells at the same boundary, with uniform hidden averaging.
        variants["UniformPool+LogMass-L2"] = replace(METHODS["UniformPool+LogMass"], cut=2)
    run_phase(bench, variants, selected, rows, OUTPUT / f"ablations_gpu{args.shard}.jsonl", args.deadline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    worker(parser.parse_args())
