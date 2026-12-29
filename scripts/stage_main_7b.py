"""Verify the official Stage 5A parquet files and build stable sample indexes."""

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from quadmass_chartqa import MAX_PIXELS, MIN_PIXELS, write_json
from quadmass_docvqa import REVISION as DOC_REVISION, SHARDS as DOC_SHARDS, checksum

OUT = Path("results/main_7b")
ROOT = Path(os.environ.get("QUADMASS_DATA_DIR", "./datasets"))
PILOT = Path("results/quadmass_pilot_v3")
DATASETS = {
    "ChartQA": ("HuggingFaceM4/ChartQA", "test", 2500, "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5", {
        "test-00000-of-00001-e2cd0b7a0f9eb20d.parquet":
            "efcf31333368c485eb569ec7bd4cc3694bd0e8e1a06c503124b51d27c924491d",
    }),
    "TextVQA": ("lmms-lab/textvqa", "validation", 5000, "9c0699cd19768ac5ab97568f6b3cbac4c0062884", {
        f"validation-{i:05d}-of-00003.parquet": value for i, value in enumerate((
            "491649b5b8add2c5bde13a1e36707002fcd11898699255d65e2e568ac4fbddff",
            "909ad12a378217431548a7f4b66fda163a6def9d21e70844c96449e64206c2dd",
            "a770d03ec95fef58def04cda949d97669b7666caaf174af927856d75684e6fe6",
        ))
    }),
    "DocVQA": ("lmms-lab/DocVQA", "validation", 5349, DOC_REVISION, DOC_SHARDS),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parquet_rows(dataset):
    for name in DATASETS[dataset][4]:
        index = 0
        for batch in pq.ParquetFile(ROOT / dataset / name).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                yield name, index, row
                index += 1


def evaluation_row(dataset, row):
    if dataset == "ChartQA":
        return {"query": row["query"], "label": row["label"], "image": row["image"]}
    question = row["question"].capitalize() if dataset == "TextVQA" else row["question"]
    return {"query": question, "label": row["answers"], "image": row["image"]}


def stage(dataset):
    repository, split, expected, revision, files = DATASETS[dataset]
    path = ROOT / dataset
    sources = []
    resolver = "lmms-lab-encoder/textvqa" if dataset == "TextVQA" else repository
    folder = "DocVQA" if dataset == "DocVQA" else "data"
    for name, sha in files.items():
        file = path / name
        assert checksum(file) == sha, file
        sources.append({"file": name, "sha256": sha, "bytes": file.stat().st_size,
                        "rows": pq.ParquetFile(file).metadata.num_rows,
                        "source": f"https://hf-mirror.com/datasets/{resolver}/resolve/{revision}/{folder}/{name}"})
    assert sum(file["rows"] for file in sources) == expected
    examples, images, details = [], {}, {}
    for name, index, original in parquet_rows(dataset):
        row = evaluation_row(dataset, original)
        assert row["query"].strip() and row["label"] and all(isinstance(x, str) for x in row["label"])
        file_hash = hashlib.sha256(row["image"]["bytes"]).hexdigest()
        if file_hash not in images:
            with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                width, height = image.size
                pixel_hash = hashlib.sha256(
                    f"{height}x{width}:".encode() + image.convert("RGB").tobytes()).hexdigest()
            h, w = smart_resize(height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            images[file_hash] = (width, height, h // 28, w // 28, pixel_hash)
        width, height, h, w, pixels = images[file_hash]
        if dataset == "ChartQA":
            qid, cluster = index, pixels
            subset = {0: "human", 1: "augmented"}[original["human_or_machine"]]
        elif dataset == "TextVQA":
            assert len(row["label"]) == 10
            qid, cluster, subset = int(original["question_id"]), str(original["image_id"]), split
        else:
            assert original["data_split"] == "val"
            qid, cluster, subset = int(original["questionId"]), original["ucsf_document_id"], split
        record = {
            "id": f"{split}:{qid}", "question_id": qid, "cluster": cluster, "subset": subset,
            "parquet": name, "parquet_row_index": index,
            "image_file_sha256": file_hash, "pixel_sha256": pixels,
            "image_width": width, "image_height": height, "post_merger_grid_hw": [h, w],
            "visual_tokens": h * w,
        }
        if dataset == "DocVQA":
            record["page_id"] = [cluster, original["ucsf_document_page_no"]]
            record["doc_id"] = original["docId"]
        examples.append(record)
    assert len(examples) == len({item["id"] for item in examples}) == expected
    subsets = dict(Counter(item["subset"] for item in examples))
    if dataset == "ChartQA":
        assert subsets == {"human": 1250, "augmented": 1250}, subsets
        chart_pilot = load(PILOT / "chartqa_val64_ids.json")
        pilot_pixels = {item["pixel_sha256"] for item in chart_pilot["examples"]}
        details["phase4_matching_pixel_question_ids"] = [
            item["id"] for item in examples if item["pixel_sha256"] in pilot_pixels]
    if dataset == "DocVQA":
        pilot_path = PILOT / "docvqa_val64_ids.json"
        pilot_hash = checksum(pilot_path)
        assert pilot_hash == "381d02a49788a54b6768fb6d9e95f689d5d9d1d46445edc75278f689c543514d"
        pilot = load(pilot_path)["examples"]
        qids = {item["question_id"] for item in pilot}
        pages = {tuple(item["page_id"]) for item in pilot}
        pixels = {item["pixel_sha256"] for item in pilot}
        assert len(qids) == len(pages) == len(pixels) == 64
        by_id = {item["question_id"]: item for item in examples}
        for item in pilot:
            official = by_id[item["question_id"]]
            assert all(official[key] == item[key] for key in
                       ("doc_id", "page_id", "parquet", "parquet_row_index", "pixel_sha256"))
        question_overlap = [item["id"] for item in examples if item["question_id"] in qids]
        page_overlap = [item["id"] for item in examples
                        if tuple(item["page_id"]) in pages or item["pixel_sha256"] in pixels]
        assert len(question_overlap) == 64 and set(question_overlap) <= set(page_overlap)
        details.update(pilot_manifest_sha256=pilot_hash, phase4_question_overlap_ids=question_overlap,
                       phase4_page_overlap_ids=page_overlap,
                       question_held_out_count=expected - len(question_overlap),
                       page_held_out_count=expected - len(page_overlap))
    index = OUT / f"{dataset}_index.json"
    write_json(index, examples)
    manifest = {"dataset": repository, "resolver_repository": resolver, "split": split, "revision": revision,
                "rows": expected, "clusters": len({item["cluster"] for item in examples}),
                "subsets": subsets, "parquet": sources, "index_sha256": checksum(index), **details}
    write_json(OUT / f"{dataset}_manifest.json", manifest)
    print(f"{dataset} {split}: {expected} verified questions, subsets {subsets}, {manifest['clusters']} clusters",
          flush=True)
    if dataset == "DocVQA":
        print(f"DocVQA {len(question_overlap)} pilot IDs, {len(page_overlap)} pilot-page questions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=tuple(DATASETS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        stage(dataset)
