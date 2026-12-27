"""Offline deterministic unit tests for Unit 3 training/eval helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import unit3_eval_local as eval_local  # noqa: E402
import unit3_train_warddet as train_wd  # noqa: E402

SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "manifest.schema.json"


def _valid_manifest() -> dict:
    return {
        "schema_version": 1,
        "model_name": "warddet-rfdetrsegsmall",
        "version": "1.0.0",
        "file": "warddet_seg_small_v1.onnx",
        "sha256": "a" * 64,
        "opset": 17,
        "precision": "fp32",
        "input": {"name": "input", "layout": "NCHW", "channel_order": "RGB", "height": 384, "width": 384},
        "normalization": {"scale": 1.0 / 255.0, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "classes": eval_local.CLASS_SPECS,
        "parity": {"reference_backend": "pytorch-cpu", "max_abs_diff": 2.5e-4, "directml_iou": 0.985, "passed": True},
    }


def test_validate_manifest_against_schema() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert eval_local.validate_manifest_against_schema(_valid_manifest(), schema) == []

    bad_extra = _valid_manifest()
    bad_extra["extra_field"] = 123
    assert any("additional property" in e for e in eval_local.validate_manifest_against_schema(bad_extra, schema))

    bad_sha = _valid_manifest()
    bad_sha["sha256"] = "not-a-sha"
    assert any("pattern" in e for e in eval_local.validate_manifest_against_schema(bad_sha, schema))

    bad_opset = _valid_manifest()
    bad_opset["opset"] = 14
    assert any("minimum" in e for e in eval_local.validate_manifest_against_schema(bad_opset, schema))


def test_decode_rfdetr_outputs_matches_by_name_not_shape() -> None:
    # Both dets and labels intentionally share shape (1, 5, 4)!
    # Put 'labels' first in dict order to ensure positional/shape guessing would fail.
    labels = np.full((1, 5, 4), -10.0, dtype=np.float32)
    labels[0, 0, 0] = 4.0   # female_non_modest high score
    labels[0, 1, 2] = 5.0   # male high score
    labels[0, 2, 3] = 8.0   # background slot -1 should be dropped!

    dets = np.zeros((1, 5, 4), dtype=np.float32)
    dets[0, 0] = [0.5, 0.5, 0.4, 0.6]
    dets[0, 1] = [0.2, 0.3, 0.2, 0.4]
    dets[0, 2] = [0.8, 0.8, 0.2, 0.2]

    masks = np.full((1, 5, 16, 16), -8.0, dtype=np.float32)
    masks[0, 0, 4:12, 4:12] = 6.0

    preds = eval_local.decode_rfdetr_outputs(
        {"labels": labels, "dets": dets, "masks": masks},
        orig_w=200,
        orig_h=100,
        threshold=0.5,
        num_classes=3,
        background_class_id=-1,
        with_masks=True,
    )
    assert len(preds) == 2
    assert {p["class_id"] for p in preds} == {0, 2}
    fnm = next(p for p in preds if p["class_id"] == 0)
    assert fnm["bbox_xyxy"] == [60.0, 20.0, 140.0, 80.0]
    assert fnm["mask"].shape == (100, 200)
    assert fnm["mask"].any()


def test_compute_unit3_metrics_policy_and_hardneg() -> None:
    gt = {
        "img_fnm.jpg": {
            "bucket": "south_asian",
            "gts": [{"class_id": 0, "bbox_xyxy": [10, 10, 110, 110], "long_hair_male": False}],
        },
        "img_fm.jpg": {
            "bucket": "hijab_abaya",
            "gts": [{"class_id": 1, "bbox_xyxy": [10, 10, 110, 110], "long_hair_male": False}],
        },
        "img_lhm.jpg": {
            "bucket": "portraits_hardneg",
            "gts": [{"class_id": 2, "bbox_xyxy": [10, 10, 110, 110], "long_hair_male": True}],
        },
        "img_bg.jpg": {"bucket": "coco_bg_neg", "gts": []},
    }
    preds = {
        "img_fnm.jpg": [{"class_id": 0, "bbox_xyxy": [12, 12, 108, 108], "score": 0.9}],
        # Over-blur female_modest as class 0 to verify metric tracks it
        "img_fm.jpg": [{"class_id": 0, "bbox_xyxy": [12, 12, 108, 108], "score": 0.8}],
        # False blur long-hair male as class 0
        "img_lhm.jpg": [{"class_id": 0, "bbox_xyxy": [10, 10, 100, 100], "score": 0.6}],
        # Background false alarm
        "img_bg.jpg": [{"class_id": 0, "bbox_xyxy": [0, 0, 50, 50], "score": 0.5}],
    }
    res = eval_local.compute_unit3_metrics(gt, preds, [0.4, 0.7])
    m04 = res["by_threshold"]["0.40"]
    assert m04["strict_recall"] == 1.0
    assert m04["standard_recall"] == 1.0
    assert m04["female_modest_overblur_rate"] == 1.0
    assert m04["male_false_blur_rate"] == 1.0
    assert m04["long_hair_male_false_blur_rate"] == 1.0
    assert m04["coco_bg_neg_false_alarm_rate"] == 1.0

    m07 = res["by_threshold"]["0.70"]
    assert m07["male_false_blur_rate"] == 0.0
    assert m07["coco_bg_neg_false_alarm_rate"] == 0.0


def test_sanitize_coco_splits(tmp_path: Path) -> None:
    for split in ("train", "valid", "test"):
        sd = tmp_path / split
        sd.mkdir()
        coco = {
            "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
            "categories": eval_local.CLASS_SPECS,
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 30, 40], "segmentation": [[10, 10, 40, 10, 40, 50]]},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [10, 10, 0, 40], "segmentation": [[10, 10, 40, 10, 40, 50]]},
                {"id": 3, "image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20], "segmentation": [[10, 10, 20]]},
            ],
        }
        (sd / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")

    rep = train_wd.sanitize_coco_splits(tmp_path)
    assert rep["train"]["annotations"] == 1
    assert rep["train"]["dropped_bbox"] == 1
    assert rep["train"]["dropped_poly"] == 1
    cleaned = json.loads((tmp_path / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    assert isinstance(cleaned["info"], dict) and isinstance(cleaned["licenses"], list)
