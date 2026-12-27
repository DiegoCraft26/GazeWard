"""Unit 7 Wave 2 hard-negative mining and COCO train curation tool.

Collects manually flagged misses from one or more GazeWard review_queue/ folders
(deduplicated by ID, skipping corrupt JSON safely) and optionally produces a new
Wave 2 curated Roboflow COCO training manifest fixing known Unit 2 audited saree
mislabels without mutating original Unit 2 files or held-out test splits.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_KEYS = ("id", "timestamp_ms", "stream_id", "domain", "mode", "note", "frame_file")
AUDITED_SAREE_FM_TO_FNM_STEMS = frozenset({"sa_000162", "sa_000308", "sa_000833"})


def mine_review_queues(queue_dirs: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan review_queue/ directories for valid miss_*.json records and deduplicate by id."""
    seen: dict[str, dict[str, Any]] = {}
    corrupt_files: list[str] = []
    missing_dirs: list[str] = []

    for qdir in queue_dirs:
        if not qdir.exists():
            missing_dirs.append(str(qdir))
            continue
        for json_path in sorted(qdir.glob("miss_*.json")):
            try:
                raw = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                corrupt_files.append(str(json_path))
                continue
            if not isinstance(raw, dict) or any(k not in raw for k in REQUIRED_KEYS):
                corrupt_files.append(str(json_path))
                continue
            item_id = str(raw["id"]).strip()
            if not item_id:
                corrupt_files.append(str(json_path))
                continue
            frame_file = str(raw.get("frame_file") or "")
            has_frame = False
            frame_path = ""
            if frame_file:
                cand = qdir / frame_file
                if cand.is_file() and cand.stat().st_size > 0:
                    has_frame = True
                    frame_path = str(cand)
            record = {
                "id": item_id,
                "timestamp_ms": int(raw["timestamp_ms"]),
                "stream_id": str(raw["stream_id"]),
                "domain": str(raw["domain"]),
                "mode": str(raw["mode"]),
                "note": str(raw["note"]),
                "frame_file": frame_file,
                "has_frame_bytes": has_frame,
                "frame_path": frame_path,
                "source_json": str(json_path),
            }
            # Prefer a duplicate record that includes actual frame bytes.
            existing = seen.get(item_id)
            if existing is None or (not existing["has_frame_bytes"] and has_frame):
                seen[item_id] = record

    items = sorted(seen.values(), key=lambda r: (r["timestamp_ms"], r["id"]))
    by_mode = Counter(r["mode"] for r in items)
    by_domain = Counter(r["domain"] for r in items)
    stats: dict[str, Any] = {
        "total_unique_items": len(items),
        "with_frame_bytes": sum(1 for r in items if r["has_frame_bytes"]),
        "metadata_only": sum(1 for r in items if not r["has_frame_bytes"]),
        "by_mode": dict(by_mode),
        "by_domain": dict(by_domain),
        "corrupt_files_skipped": corrupt_files,
        "missing_dirs": missing_dirs,
    }
    return items, stats


def curate_train_coco(
    src_coco_path: Path,
    out_coco_path: Path,
    flip_stems: frozenset[str] = AUDITED_SAREE_FM_TO_FNM_STEMS,
) -> dict[str, Any]:
    """Produce a curated Wave 2 COCO train manifest flipping audited FM->FNM saree boxes."""
    if not src_coco_path.is_file():
        raise FileNotFoundError(f"Missing COCO file: {src_coco_path}")
    if src_coco_path.resolve() == out_coco_path.resolve():
        raise ValueError("out_coco_path must differ from src_coco_path to avoid mutating Unit 2 splits")

    data = json.loads(src_coco_path.read_text(encoding="utf-8"))
    cats = data.get("categories") or []
    cat_ids = [int(c["id"]) for c in cats]
    if cat_ids != [0, 1, 2]:
        raise ValueError(f"Expected 0-based categories [0, 1, 2], got {cat_ids}")

    id_to_stem = {int(im["id"]): Path(str(im["file_name"])).stem for im in data.get("images", [])}
    before_counts = Counter(int(a["category_id"]) for a in data.get("annotations", []))
    flipped_ids: list[str] = []

    new_anns = []
    for ann in data.get("annotations", []):
        copied = dict(ann)
        stem = id_to_stem.get(int(copied["image_id"]), "")
        if stem in flip_stems and int(copied["category_id"]) == 1:
            copied["category_id"] = 0
            flipped_ids.append(stem)
        new_anns.append(copied)

    data["annotations"] = new_anns
    after_counts = Counter(int(a["category_id"]) for a in new_anns)
    out_coco_path.parent.mkdir(parents=True, exist_ok=True)
    out_coco_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    return {
        "src_coco": str(src_coco_path),
        "out_coco": str(out_coco_path),
        "total_images": len(data.get("images", [])),
        "total_annotations": len(new_anns),
        "flipped_count": len(flipped_ids),
        "flipped_stems": sorted(flipped_ids),
        "counts_before": {str(k): v for k, v in sorted(before_counts.items())},
        "counts_after": {str(k): v for k, v in sorted(after_counts.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine GazeWard review_queue misses for Wave 2 retraining.")
    parser.add_argument("--queue-dir", action="append", default=[], help="review_queue directory to scan")
    parser.add_argument("--out-dir", required=True, help="Output directory for Wave 2 JSONL & report")
    parser.add_argument("--fix-train-coco", default="", help="Optional Unit 2 train _annotations.coco.json")
    parser.add_argument("--out-train-coco", default="", help="Optional output curated train COCO JSON path")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    queue_dirs = [Path(p) for p in args.queue_dir]
    items, queue_stats = mine_review_queues(queue_dirs)
    jsonl_path = out_dir / "wave2_queue.jsonl"
    jsonl_lines = [json.dumps(item, ensure_ascii=True) for item in items]
    jsonl_path.write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")

    report: dict[str, Any] = {
        "queue": queue_stats,
        "wave2_queue_jsonl": str(jsonl_path),
    }
    if args.fix_train_coco:
        src = Path(args.fix_train_coco)
        dst = Path(args.out_train_coco) if args.out_train_coco else (out_dir / "train_annotations_wave2.coco.json")
        report["train_curation"] = curate_train_coco(src, dst)

    report_path = out_dir / "wave2_mining_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
