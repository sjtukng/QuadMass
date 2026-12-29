"""Select the fixed, high-resolution ChartQA validation pilot."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 2048 * 28 * 28
PROMPT_SUFFIX = "\nAnswer the question with a single word."
MAX_NEW_TOKENS = 16
PARQUET = "val-00000-of-00001-0f11003c77497969.parquet"
DATA = Path(os.environ.get("QUADMASS_DATA_DIR", "./datasets")) / "ChartQA" / PARQUET


def validation_rows(path):
    if path.name != PARQUET:
        raise ValueError("Only the pinned ChartQA validation parquet is permitted")
    return pq.read_table(path).to_pylist()


def relaxed_correct(prediction, target):
    def number(text):
        try:
            return float(text.rstrip("%")) / 100 if text.endswith("%") else float(text)
        except ValueError:
            return None

    pred, gold = number(prediction), number(target)
    if pred is not None and gold:
        return abs(pred - gold) / abs(gold) <= 0.05
    return prediction.lower() == target.lower()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def select(path):
    seen_bytes = {}
    image_indices = {}
    subsets = {"human": {}, "augmented": {}}
    for row_index, row in enumerate(validation_rows(path)):
        raw = row["image"]["bytes"]
        file_hash = hashlib.sha256(raw).hexdigest()
        if file_hash not in seen_bytes:
            with Image.open(io.BytesIO(raw)) as image:
                width, height = image.size
                pixel_hash = hashlib.sha256(
                    f"{height}x{width}:".encode() + image.convert("RGB").tobytes()
                ).hexdigest()
            resized_h, resized_w = smart_resize(height, width, factor=28,
                                               min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            seen_bytes[file_hash] = pixel_hash, height, width, resized_h // 28, resized_w // 28
        pixel_hash, height, width, h, w = seen_bytes[file_hash]
        image_index = image_indices.setdefault(pixel_hash, len(image_indices))
        subset = {0: "human", 1: "augmented"}[row["human_or_machine"]]
        subsets[subset].setdefault(pixel_hash, {
            "id": f"val:{row_index}", "validation_row_index": row_index,
            "image_index": image_index, "pixel_sha256": pixel_hash,
            "image_file_sha256": file_hash, "image_height": height, "image_width": width,
            "post_merger_grid_hw": [h, w], "visual_tokens": h * w,
            "retained_budget": (h * w + 4) // 5, "subset": subset,
        })
    selected = []
    for candidates in subsets.values():
        ranked = sorted(candidates.values(), key=lambda x: (
            -x["visual_tokens"], x["image_index"], x["validation_row_index"]))
        assert len(ranked) >= 32
        selected.extend(ranked[:32])
    return {"dataset": "HuggingFaceM4/ChartQA", "split": "val", "parquet": path.name,
            "parquet_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
            "candidate_images": {name: len(images) for name, images in subsets.items()},
            "examples": selected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, select(args.parquet))
