"""Stage and select only the pinned DocVQA single-page validation shards."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import subprocess

from PIL import Image
import pyarrow.parquet as pq
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from quadmass_chartqa import MAX_PIXELS, MIN_PIXELS, write_json

DATA = Path(os.environ.get("QUADMASS_DATA_DIR", "./datasets")) / "DocVQA"
REVISION = "539088ef8a8ada01ac8e2e6d4e372586748a265e"
MIRROR = f"https://hf-mirror.com/datasets/lmms-lab/DocVQA/resolve/{REVISION}/DocVQA"
SHARDS = {
    f"validation-{i:05d}-of-00006.parquet": checksum for i, checksum in enumerate((
        "a31507f0b700ac64f3ead52057c5dc3ccfb0baadcc62bc0d19d17159f080a4d8",
        "ce63ba45f11bfb4e17362f9c073984b4c6c84a0e966ba3d33a86fa285a1fb3dc",
        "2d580a39996ad05226ad462f2d31bad0df02f0f47f46263d96ad8df584a5667b",
        "588a587567d1548a174b83b160132d97eb2b12a7d57374675d3c45b431403354",
        "b43b8aa3e28a1b0f8728243fdf776b798a684b5baafb27d6a734edbbe3983302",
        "5bba6d5f7b8e6ee0b64df2e4c2885f93cd759c732998e4d6f9b86ce4c690fcf2",
    ))
}


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(name):
    path = DATA / name
    if path.is_file():
        assert checksum(path) == SHARDS[name], name
        return
    partial = path.with_suffix(".parquet.part")
    for attempt in range(4):
        if partial.is_file() and checksum(partial) == SHARDS[name]:
            partial.replace(path)
            print(f"Verified {name}", flush=True)
            return
        if attempt == 3:
            break
        result = subprocess.run(["curl", "-fLsS", "--connect-timeout", "15", "--max-time", "900",
                                 "-C", "-", "-o", str(partial), f"{MIRROR}/{name}?download=true"])
        if result.returncode == 0 and checksum(partial) != SHARDS[name]:
            raise RuntimeError(f"Unexpected content in {partial}")
    raise RuntimeError(f"Incomplete validation shard {name}")


def parquet_rows(name):
    assert name in SHARDS
    index = 0
    for batch in pq.ParquetFile(DATA / name).iter_batches(batch_size=24):
        for row in batch.to_pylist():
            assert row["data_split"] == "val"
            yield index, row
            index += 1


def read_selected(manifest, records):
    assert manifest["split"] == "validation" and manifest["parquet_sha256"] == SHARDS
    by_shard = defaultdict(dict)
    for j, item in enumerate(records):
        by_shard[item["parquet"]][item["parquet_row_index"]] = j, item
    selected = [None] * len(records)
    for name, wanted in by_shard.items():
        for i, row in parquet_rows(name):
            if i in wanted:
                j, item = wanted.pop(i)
                assert int(row["questionId"]) == item["question_id"] and row["docId"] == item["doc_id"]
                selected[j] = (item, {"query": row["question"], "label": row["answers"], "image": row["image"]})
                if not wanted:
                    break
        assert not wanted
    return selected


def select():
    page_features = {}
    candidates = []
    for name, expected in SHARDS.items():
        assert checksum(DATA / name) == expected, name
        for i, row in parquet_rows(name):
            data = row["image"]["bytes"]
            file_hash = hashlib.sha256(data).hexdigest()
            if file_hash not in page_features:
                with Image.open(io.BytesIO(data)) as image:
                    width, height = image.size
                    pixels = hashlib.sha256(f"{height}x{width}:".encode() + image.convert("RGB").tobytes()).hexdigest()
                rh, rw = smart_resize(height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
                page_features[file_hash] = width, height, rh // 28, rw // 28, pixels
            width, height, h, w, pixels = page_features[file_hash]
            qid = int(row["questionId"])
            candidates.append({
                "id": f"val:{qid}", "question_id": qid, "doc_id": row["docId"],
                "page_id": [row["ucsf_document_id"], row["ucsf_document_page_no"]],
                "parquet": name, "parquet_row_index": i, "image_file_sha256": file_hash,
                "pixel_sha256": pixels, "image_width": width, "image_height": height,
                "post_merger_grid_hw": [h, w], "visual_tokens": h * w,
                "retained_budget": (h * w + 4) // 5, "subset": "validation",
            })
    seen_pages, seen_pixels = set(), set()
    picked = []
    for item in sorted(candidates, key=lambda x: (-x["visual_tokens"], x["doc_id"], x["question_id"])):
        page = tuple(item["page_id"])
        pixel = item["pixel_sha256"]
        if page in seen_pages or pixel in seen_pixels:
            continue
        picked.append(item)
        seen_pages.add(page)
        seen_pixels.add(pixel)
        if len(picked) == 64:
            break
    assert len({item["id"] for item in picked}) == 64
    return {"dataset": "lmms-lab/DocVQA", "config": "DocVQA", "split": "validation",
            "revision": REVISION, "parquet_sha256": SHARDS, "validation_questions": len(candidates),
            "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS, "examples": picked}


def anls(prediction, answers):
    """RRC ANLS, with normalized edit distance strictly below 0.5."""
    pred = " ".join(prediction.lower().split())
    best = 0.0
    for answer in answers:
        gold = " ".join(answer.lower().split())
        previous = list(range(len(gold) + 1))
        for i, a in enumerate(pred, 1):
            current = [i]
            for j, b in enumerate(gold, 1):
                current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
            previous = current
        length = max(len(pred.upper()), len(gold.upper()), 1)
        if 2 * previous[-1] < length:
            best = max(best, 1 - previous[-1] / length)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.fetch:
        DATA.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(fetch, SHARDS))
    write_json(args.output, select())
