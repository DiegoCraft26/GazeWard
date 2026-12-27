"""Unit 2 Step 4: Merge labeled pilot + expansion shards into Unit 3-ready Roboflow COCO splits.

Output layout under --out-dir:
  rfdetr_coco/
    train/_annotations.coco.json + split images
    valid/_annotations.coco.json + split images
    test/_annotations.coco.json  + split images
  merged_labels.parquet
  unit2_final_stats.json
  unit2_final_audit.html + audit_samples/*.jpg

Categories are 0-based (aligned with models/manifest.schema.json & RF-DETR training):
  0: female_non_modest (standard)
  1: female_modest     (strict)
  2: male              (ignore)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from unit2_label_qwen import (  # noqa: E402
    CATEGORIES,
    LABEL_TO_ID,
    _primary_class,
    build_audit_gallery,
    load_latest_labels,
)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _stratified_split(
    rows: list[dict[str, Any]],
    label_map: dict[str, list[dict[str, Any]]],
    *,
    train_ratio: float = 0.85,
    valid_ratio: float = 0.10,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, str]:
    total_r = train_ratio + valid_ratio + test_ratio
    if abs(total_r - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_r}")
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pcls = _primary_class(label_map.get(row["image_id"], []))
        strata[(row["bucket"], pcls)].append(row)

    split_by_id: dict[str, str] = {}
    largest_train_group: list[dict[str, Any]] = []
    for _key, group in sorted(strata.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n <= 1:
            n_val, n_test = 0, 0
        elif n == 2:
            n_val, n_test = 1, 0
        else:
            n_val = max(1 if n >= 6 else 0, round(n * valid_ratio))
            n_test = max(1 if n >= 10 else 0, round(n * test_ratio))
            while n_val + n_test >= n:
                if n_test > 0:
                    n_test -= 1
                else:
                    n_val -= 1
        train_slice = shuffled[n_test + n_val :]
        if len(train_slice) > len(largest_train_group):
            largest_train_group = train_slice
        for i, item in enumerate(shuffled):
            if i < n_test:
                split_by_id[item["image_id"]] = "test"
            elif i < n_test + n_val:
                split_by_id[item["image_id"]] = "valid"
            else:
                split_by_id[item["image_id"]] = "train"
    # Small multi-stratum datasets can round to 0 test/valid per stratum; promote 1 from largest train group.
    if test_ratio > 0 and len(rows) >= 10 and not any(v == "test" for v in split_by_id.values()):
        for cand in largest_train_group:
            if split_by_id[cand["image_id"]] == "train":
                split_by_id[cand["image_id"]] = "test"
                break
    if valid_ratio > 0 and len(rows) >= 4 and not any(v == "valid" for v in split_by_id.values()):
        for cand in largest_train_group:
            if split_by_id[cand["image_id"]] == "train":
                split_by_id[cand["image_id"]] = "valid"
                break
    return split_by_id


def merge_labeled_dirs(
    input_dirs: list[Path],
    out_dir: Path,
    *,
    train_ratio: float = 0.85,
    valid_ratio: float = 0.10,
    test_ratio: float = 0.05,
    seed: int = 42,
    per_bucket_audit: int = 16,
    label_overrides: list[Path] | None = None,
) -> dict[str, Any]:
    merged_rows: list[dict[str, Any]] = []
    image_paths: dict[str, Path] = {}
    mask_map: dict[str, dict[str, Any]] = {}
    label_map: dict[str, list[dict[str, Any]]] = {}
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    dup_hashes = 0
    missing_images = 0
    mask_teachers: list[str] = []
    label_teachers: list[str] = []

    for in_dir in input_dirs:
        manifest_path = in_dir / "pilot_manifest.jsonl"
        masks_path = in_dir / "masks.jsonl"
        labels_path = in_dir / "qwen_labels.jsonl"
        images_dir = in_dir / "images"
        meta_path = in_dir / "masks_meta.json"
        stats_path = in_dir / "unit2_pilot_stats.json"

        if meta_path.exists():
            mt = json.loads(meta_path.read_text(encoding="utf-8")).get("teacher_used")
            if mt and mt not in mask_teachers:
                mask_teachers.append(str(mt))
        if stats_path.exists():
            lt = json.loads(stats_path.read_text(encoding="utf-8")).get("label_teacher")
            if lt and lt not in label_teachers:
                label_teachers.append(str(lt))

        local_masks: dict[str, dict[str, Any]] = {}
        if masks_path.exists():
            for ln in masks_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    local_masks[rec["image_id"]] = rec
        local_labels = load_latest_labels(labels_path)

        for ln in manifest_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            image_id = row["image_id"]
            digest = row.get("sha256", "")
            src_img = images_dir / row["file_name"]
            if not src_img.exists():
                missing_images += 1
                continue
            if digest and digest in seen_hashes:
                dup_hashes += 1
                continue
            if image_id in seen_ids:
                dup_hashes += 1
                continue
            if digest:
                seen_hashes.add(digest)
            seen_ids.add(image_id)
            merged_rows.append(row)
            image_paths[image_id] = src_img
            mask_map[image_id] = local_masks.get(
                image_id, {"width": row["width"], "height": row["height"], "instances": []}
            )
            if image_id in local_labels:
                label_map[image_id] = local_labels[image_id]

    for ov_path in label_overrides or []:
        for iid, lbls in load_latest_labels(ov_path).items():
            if iid in seen_ids:
                label_map[iid] = lbls

    split_by_id = _stratified_split(
        merged_rows,
        label_map,
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    coco_root = out_dir / "rfdetr_coco"
    split_dirs: dict[str, Path] = {}
    cocos: dict[str, dict[str, Any]] = {}
    for s in ("train", "valid", "test"):
        sd = coco_root / s
        sd.mkdir(parents=True, exist_ok=True)
        split_dirs[s] = sd
        cocos[s] = {"images": [], "annotations": [], "categories": CATEGORIES}

    parquet_records: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    split_img_counts: Counter[str] = Counter()
    split_ann_counts: Counter[str] = Counter()
    split_class_counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "valid", "test")}
    long_hair_male_count = 0
    dropped_other_count = 0
    bg_images = 0
    next_img_id = {"train": 1, "valid": 1, "test": 1}
    next_ann_id = {"train": 1, "valid": 1, "test": 1}

    for row in merged_rows:
        image_id = row["image_id"]
        split = split_by_id[image_id]
        src_img = image_paths[image_id]
        dst_img = split_dirs[split] / row["file_name"]
        _link_or_copy(src_img, dst_img)

        mrec = mask_map[image_id]
        lbl_by_id = {int(x["id"]): x for x in label_map.get(image_id, [])}
        coco_img_id = next_img_id[split]
        next_img_id[split] += 1
        cocos[split]["images"].append(
            {
                "id": coco_img_id,
                "file_name": row["file_name"],
                "width": int(mrec.get("width", row["width"])),
                "height": int(mrec.get("height", row["height"])),
                "bucket": row["bucket"],
                "sub_source": row.get("sub_source", ""),
            }
        )
        split_img_counts[split] += 1
        bucket_counts[row["bucket"]] += 1

        kept_here = 0
        for inst in mrec.get("instances", []):
            iid = int(inst["id"])
            lbl = lbl_by_id.get(iid)
            if not lbl:
                continue
            name = lbl["label"]
            if name not in LABEL_TO_ID:
                dropped_other_count += 1
                continue
            cat_id = LABEL_TO_ID[name]
            class_counts[name] += 1
            split_class_counts[split][name] += 1
            if lbl.get("long_hair_male"):
                long_hair_male_count += 1

            ann_id = next_ann_id[split]
            next_ann_id[split] += 1
            cocos[split]["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": coco_img_id,
                    "category_id": cat_id,
                    "bbox": inst["bbox"],
                    "segmentation": inst["segmentation"],
                    "area": inst["area"],
                    "iscrowd": 0,
                    "score": inst.get("score", 1.0),
                    "style": lbl.get("style", "real"),
                    "long_hair_male": bool(lbl.get("long_hair_male", False)),
                    "qwen_confidence": float(lbl.get("confidence", 0.5)),
                }
            )
            split_ann_counts[split] += 1
            parquet_records.append(
                {
                    "image_id": image_id,
                    "file_name": row["file_name"],
                    "split": split,
                    "bucket": row["bucket"],
                    "sub_source": row.get("sub_source", ""),
                    "instance_id": iid,
                    "category_id": cat_id,
                    "label": name,
                    "style": lbl.get("style", "real"),
                    "long_hair_male": bool(lbl.get("long_hair_male", False)),
                    "qwen_confidence": float(lbl.get("confidence", 0.5)),
                    "area": float(inst["area"]),
                    "bbox_x": float(inst["bbox"][0]),
                    "bbox_y": float(inst["bbox"][1]),
                    "bbox_w": float(inst["bbox"][2]),
                    "bbox_h": float(inst["bbox"][3]),
                }
            )
            kept_here += 1
        if kept_here == 0:
            bg_images += 1

    for s in ("train", "valid", "test"):
        (split_dirs[s] / "_annotations.coco.json").write_text(json.dumps(cocos[s]), encoding="utf-8")

    schema = pa.schema(
        [
            ("image_id", pa.string()),
            ("file_name", pa.string()),
            ("split", pa.string()),
            ("bucket", pa.string()),
            ("sub_source", pa.string()),
            ("instance_id", pa.int32()),
            ("category_id", pa.int32()),
            ("label", pa.string()),
            ("style", pa.string()),
            ("long_hair_male", pa.bool_()),
            ("qwen_confidence", pa.float32()),
            ("area", pa.float32()),
            ("bbox_x", pa.float32()),
            ("bbox_y", pa.float32()),
            ("bbox_w", pa.float32()),
            ("bbox_h", pa.float32()),
        ]
    )
    table = pa.Table.from_pylist(parquet_records, schema=schema) if parquet_records else schema.empty_table()
    pq.write_table(table, out_dir / "merged_labels.parquet")

    stats = {
        "schema_version": 1,
        "mask_teacher": ", ".join(mask_teachers) or "unknown",
        "label_teacher": ", ".join(label_teachers) or "unknown",
        "total_images": len(merged_rows),
        "deduped_skipped": dup_hashes,
        "missing_images_skipped": missing_images,
        "train_images": split_img_counts["train"],
        "valid_images": split_img_counts["valid"],
        "test_images": split_img_counts["test"],
        "train_annotations": split_ann_counts["train"],
        "valid_annotations": split_ann_counts["valid"],
        "test_annotations": split_ann_counts["test"],
        "background_images_zero_fg": bg_images,
        "dropped_other_instances": dropped_other_count,
        "long_hair_male_instances": long_hair_male_count,
        "class_counts": dict(class_counts),
        "split_class_counts": {s: dict(split_class_counts[s]) for s in ("train", "valid", "test")},
        "bucket_counts": dict(bucket_counts),
    }
    (out_dir / "unit2_final_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    build_audit_gallery(
        merged_rows,
        mask_map,
        label_map,
        image_paths,
        out_dir,
        stats,
        per_bucket=per_bucket_audit,
        max_cards=96,
        seed=seed,
        title="GazeWard Unit 2 Final — Merged Dataset Visual Audit",
        out_filename="unit2_final_audit.html",
    )
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge labeled Unit 2 dirs into RF-DETR Roboflow COCO splits")
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--label-overrides", type=Path, nargs="*", default=[])
    p.add_argument("--train-ratio", type=float, default=0.85)
    p.add_argument("--valid-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-bucket-audit", type=int, default=16)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    stats = merge_labeled_dirs(
        args.inputs,
        args.out_dir,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        per_bucket_audit=args.per_bucket_audit,
        label_overrides=args.label_overrides,
    )
    print(f"[merge_splits] DONE: {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
