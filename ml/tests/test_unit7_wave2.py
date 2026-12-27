"""Tests for Unit 7 Wave 2 mining and COCO curation pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import unit7_wave2_mine as w2  # noqa: E402


def test_mine_review_queues_dedupes_prefers_frame_and_skips_corrupt(tmp_path: Path) -> None:
    q1 = tmp_path / "q1"
    q2 = tmp_path / "q2"
    q1.mkdir()
    q2.mkdir()

    # Metadata-only miss in q1, same ID with frame bytes in q2.
    (q1 / "miss_100.json").write_text(
        json.dumps(
            {
                "id": "miss_100",
                "timestamp_ms": 100,
                "stream_id": "s1",
                "domain": "example.com",
                "mode": "Strict",
                "note": "meta only",
                "frame_file": "",
            }
        ),
        encoding="utf-8",
    )
    (q2 / "miss_100.json").write_text(
        json.dumps(
            {
                "id": "miss_100",
                "timestamp_ms": 100,
                "stream_id": "s1",
                "domain": "example.com",
                "mode": "Strict",
                "note": "with bytes",
                "frame_file": "miss_100.bin",
            }
        ),
        encoding="utf-8",
    )
    (q2 / "miss_100.bin").write_bytes(b"\x01\x02\x03")
    (q2 / "miss_200.json").write_text("{bad-json", encoding="utf-8")
    (q2 / "miss_300.json").write_text(json.dumps({"id": "miss_300"}), encoding="utf-8")

    items, stats = w2.mine_review_queues([q1, q2, tmp_path / "missing"])
    assert len(items) == 1
    assert items[0]["id"] == "miss_100"
    assert items[0]["has_frame_bytes"] is True
    assert stats["with_frame_bytes"] == 1
    assert len(stats["corrupt_files_skipped"]) == 2
    assert len(stats["missing_dirs"]) == 1


def test_curate_train_coco_flips_only_targeted_saree_fm(tmp_path: Path) -> None:
    src = tmp_path / "train.json"
    dst = tmp_path / "train_wave2.json"
    payload = {
        "categories": [
            {"id": 0, "name": "female_non_modest"},
            {"id": 1, "name": "female_modest"},
            {"id": 2, "name": "male"},
        ],
        "images": [
            {"id": 1, "file_name": "sa_000162.jpg"},
            {"id": 2, "file_name": "sa_000308.jpg"},
            {"id": 3, "file_name": "abaya_000002.jpg"},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1},
            {"id": 11, "image_id": 1, "category_id": 0},
            {"id": 12, "image_id": 2, "category_id": 1},
            {"id": 13, "image_id": 3, "category_id": 1},
        ],
    }
    src.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        w2.curate_train_coco(src, src)

    summary = w2.curate_train_coco(src, dst)
    assert summary["flipped_count"] == 2
    assert summary["flipped_stems"] == ["sa_000162", "sa_000308"]
    assert summary["counts_before"] == {"0": 1, "1": 3}
    assert summary["counts_after"] == {"0": 3, "1": 1}

    curated = json.loads(dst.read_text(encoding="utf-8"))
    by_id = {a["id"]: a["category_id"] for a in curated["annotations"]}
    assert by_id == {10: 0, 11: 0, 12: 0, 13: 1}
