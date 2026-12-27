"""Deterministic local unit tests for the Unit 2 pseudo-labeling pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import unit2_build_pilot as build_pilot  # noqa: E402
import unit2_extract_masks as extract_masks  # noqa: E402
import unit2_label_qwen as label_qwen  # noqa: E402


def test_compute_quotas_smoke_and_pilot() -> None:
    q12 = build_pilot.compute_quotas(12)
    assert sum(q12.values()) == 12
    assert all(v >= 1 for v in q12.values())

    q3k = build_pilot.compute_quotas(3000)
    assert sum(q3k.values()) == 3000
    assert q3k["coco_people"] == 850
    assert q3k["hijab_abaya"] == 600


def test_normalize_rejects_binary_mask_and_accepts_photo(tmp_path: Path) -> None:
    seen: set[str] = set()
    # 512x512 black/white binary mask (mimics corrupted hijab_dataset entries)
    bin_arr = np.zeros((512, 512, 3), dtype=np.uint8)
    bin_arr[420:, :60] = 255
    assert build_pilot.normalize_and_save_jpeg(Image.fromarray(bin_arr), tmp_path, "bad_mask", seen) is None

    # Textured multi-color synthetic photo
    rng = np.random.default_rng(7)
    photo_arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    saved = build_pilot.normalize_and_save_jpeg(Image.fromarray(photo_arr), tmp_path, "good_photo", seen)
    assert saved is not None
    assert saved["file_name"] == "good_photo.jpg"
    assert (tmp_path / "good_photo.jpg").exists()


def test_mask_to_coco_polygons_rectangle_and_tiny_noise() -> None:
    mask = np.zeros((200, 200), dtype=bool)
    mask[30:130, 40:120] = True
    polys, bbox, area = extract_masks.mask_to_coco_polygons(mask, min_area=64.0)
    assert len(polys) == 1
    assert len(polys[0]) >= 6
    assert bbox == [40.0, 30.0, 80.0, 100.0]
    assert area == 8000.0

    tiny = np.zeros((100, 100), dtype=bool)
    tiny[5:8, 5:8] = True
    polys_t, _bbox_t, area_t = extract_masks.mask_to_coco_polygons(tiny, min_area=64.0)
    assert polys_t == []
    assert area_t == 0.0


def test_dedupe_overlapping_masks() -> None:
    m1 = np.zeros((64, 64), dtype=bool)
    m1[10:40, 10:40] = True
    m2 = np.zeros((64, 64), dtype=bool)
    m2[11:41, 10:40] = True
    m3 = np.zeros((64, 64), dtype=bool)
    m3[40:60, 40:60] = True
    kept = extract_masks.dedupe_overlapping_masks(
        [{"mask": m1, "score": 0.9}, {"mask": m2, "score": 0.7}, {"mask": m3, "score": 0.8}],
        iou_thresh=0.75,
    )
    assert len(kept) == 2
    assert [k["score"] for k in kept] == [0.9, 0.8]


def test_render_som_image_valid_rgb() -> None:
    img = Image.new("RGB", (1024, 768), (40, 60, 80))
    insts = [
        {"id": 1, "bbox": [10, 20, 200, 300]},
        {"id": 2, "bbox": [850, 600, 170, 160]},
    ]
    som = label_qwen.render_som_image(img, insts, max_side=512)
    assert som.mode == "RGB"
    assert max(som.size) == 512


def test_parse_qwen_response_variants() -> None:
    clean = '[{"id": 1, "label": "female_modest", "style": "real", "long_hair_male": false, "confidence": 0.92}]'
    assert label_qwen.parse_qwen_response(clean, {1}) == [
        {"id": 1, "label": "female_modest", "style": "real", "long_hair_male": False, "confidence": 0.92}
    ]

    fenced = (
        "<think>reasoning about hijab and sleeves</think>\n"
        "```json\n"
        '[{"id": 1, "label": "male", "style": "anime", "long_hair_male": true, "confidence": 0.88},'
        ' {"id": 99, "label": "female_non_modest", "style": "real", "confidence": 0.5}]\n'
        "```"
    )
    parsed = label_qwen.parse_qwen_response(fenced, {1, 2})
    assert len(parsed) == 1
    assert parsed[0]["id"] == 1
    assert parsed[0]["label"] == "male"
    assert parsed[0]["long_hair_male"] is True

    assert label_qwen.parse_qwen_response("not json at all", {1}) == []


def test_export_coco_parquet_and_audit_gallery(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    manifest_rows = []
    mask_map = {}
    label_map = {}
    for i, (bucket, lbl, lhm) in enumerate(
        [
            ("hijab_abaya", "female_modest", False),
            ("hijab_abaya", "female_modest", False),
            ("coco_people", "female_non_modest", False),
            ("portraits_hardneg", "male", True),
            ("coco_bg_neg", None, False),
        ]
    ):
        iid = f"img_{i}"
        fname = f"{iid}.jpg"
        Image.new("RGB", (320, 240), (30 + i * 20, 80, 120)).save(images_dir / fname)
        manifest_rows.append(
            {
                "image_id": iid,
                "file_name": fname,
                "bucket": bucket,
                "sub_source": "unit_test",
                "width": 320,
                "height": 240,
                "sha256": f"hash{i}",
            }
        )
        if lbl is not None:
            mask_map[iid] = {
                "width": 320,
                "height": 240,
                "instances": [
                    {
                        "id": 1,
                        "bbox": [40.0, 30.0, 100.0, 120.0],
                        "segmentation": [[40.0, 30.0, 140.0, 30.0, 140.0, 150.0, 40.0, 150.0]],
                        "area": 12000.0,
                        "score": 0.95,
                    }
                ],
            }
            label_map[iid] = [
                {"id": 1, "label": lbl, "style": "real", "long_hair_male": lhm, "confidence": 0.9}
            ]
        else:
            mask_map[iid] = {"width": 320, "height": 240, "instances": []}
            label_map[iid] = []

    stats = label_qwen.export_coco_and_parquet(
        manifest_rows, mask_map, label_map, tmp_path, val_ratio=0.5, seed=42, teacher_used="unit_test"
    )
    assert stats["total_images"] == 5
    assert stats["background_images_zero_fg"] == 1
    assert stats["long_hair_male_instances"] == 1
    assert stats["class_counts"] == {"female_modest": 2, "female_non_modest": 1, "male": 1}

    train_coco = json.loads((tmp_path / "pilot_train_coco.json").read_text(encoding="utf-8"))
    val_coco = json.loads((tmp_path / "pilot_val_coco.json").read_text(encoding="utf-8"))
    assert len(train_coco["categories"]) == 3
    assert len(train_coco["images"]) + len(val_coco["images"]) == 5
    assert len(train_coco["annotations"]) + len(val_coco["annotations"]) == 4

    tbl = pq.read_table(tmp_path / "pilot_labels.parquet")
    assert tbl.num_rows == 4

    audit_path = label_qwen.build_audit_gallery(
        manifest_rows, mask_map, label_map, images_dir, tmp_path, stats, per_bucket=4
    )
    assert audit_path.exists()
    html_text = audit_path.read_text(encoding="utf-8")
    assert "female_modest" in html_text
    assert "long_hair_male" in html_text
    assert len(list((tmp_path / "audit_samples").glob("*.jpg"))) == 5
