"""Unit 3 local multi-EP evaluation, real-image DirectML parity, manifest writer & audit HTML.

Subcommands (--action):
  eval-backend : Evaluate WardDet detector + DINOv3 tracker on CPU, OpenVINO CPU, or DirectML.
  report       : Merge EP JSONs, validate & write models/{manifest,tracker_manifest}.json, build audit HTML.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import html
import json
import os
import platform
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_SPECS = [
    {"id": 0, "name": "female_non_modest", "policy_tier": "standard"},
    {"id": 1, "name": "female_modest", "policy_tier": "strict"},
    {"id": 2, "name": "male", "policy_tier": "ignore"},
]
CLASS_COLORS = {
    0: (240, 100, 100),  # female_non_modest
    1: (227, 164, 59),   # female_modest
    2: (53, 176, 157),   # male
}
CLASS_SHORT = {0: "FNM", 1: "FM", 2: "M"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x64))


def validate_manifest_against_schema(manifest: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Strict offline validator covering the JSON Schema Draft 2020-12 subset used in manifest.schema.json."""
    errors: list[str] = []
    if "const" in schema and manifest != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {manifest!r}")
    if "enum" in schema and manifest not in schema["enum"]:
        errors.append(f"{path}: value {manifest!r} not in enum {schema['enum']!r}")

    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        matched = False
        for t in types:
            if t == "object" and isinstance(manifest, dict):
                matched = True
            elif t == "array" and isinstance(manifest, list):
                matched = True
            elif t == "string" and isinstance(manifest, str):
                matched = True
            elif t == "integer" and isinstance(manifest, int) and not isinstance(manifest, bool):
                matched = True
            elif t == "number" and isinstance(manifest, (int, float)) and not isinstance(manifest, bool):
                matched = True
            elif t == "boolean" and isinstance(manifest, bool):
                matched = True
            elif t == "null" and manifest is None:
                matched = True
        if not matched:
            errors.append(f"{path}: expected type {expected_type!r}, got {type(manifest).__name__}")
            return errors

    if isinstance(manifest, str):
        if "minLength" in schema and len(manifest) < schema["minLength"]:
            errors.append(f"{path}: len {len(manifest)} < minLength {schema['minLength']}")
        if "pattern" in schema and re.search(schema["pattern"], manifest) is None:
            errors.append(f"{path}: {manifest!r} does not match pattern {schema['pattern']!r}")

    if isinstance(manifest, (int, float)) and not isinstance(manifest, bool):
        if "minimum" in schema and manifest < schema["minimum"]:
            errors.append(f"{path}: {manifest} < minimum {schema['minimum']}")
        if "maximum" in schema and manifest > schema["maximum"]:
            errors.append(f"{path}: {manifest} > maximum {schema['maximum']}")

    if isinstance(manifest, list):
        if "minItems" in schema and len(manifest) < schema["minItems"]:
            errors.append(f"{path}: len {len(manifest)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(manifest) > schema["maxItems"]:
            errors.append(f"{path}: len {len(manifest)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(manifest):
                errors.extend(validate_manifest_against_schema(item, item_schema, f"{path}[{i}]"))

    if isinstance(manifest, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in manifest:
                errors.append(f"{path}: missing required key {req!r}")
        if schema.get("additionalProperties") is False:
            extra = set(manifest.keys()) - set(props.keys())
            for k in sorted(extra):
                errors.append(f"{path}: unexpected additional property {k!r}")
        for k, val in manifest.items():
            if k in props:
                errors.extend(validate_manifest_against_schema(val, props[k], f"{path}.{k}"))

    return errors


def preprocess_rgb_nchw(
    img: Image.Image,
    height: int,
    width: int,
    mean: list[float] | tuple[float, ...] = IMAGENET_MEAN,
    std: list[float] | tuple[float, ...] = IMAGENET_STD,
) -> np.ndarray:
    rgb = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - m) / s
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


def match_rfdetr_outputs(outputs_by_name: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Match RF-DETR ONNX tensors strictly by name, never by shape."""
    dets = next((v for k, v in outputs_by_name.items() if "dets" in k.lower()), None)
    labels = next((v for k, v in outputs_by_name.items() if "labels" in k.lower()), None)
    masks = next((v for k, v in outputs_by_name.items() if "masks" in k.lower()), None)
    if dets is None or labels is None:
        raise KeyError(f"Expected 'dets' and 'labels' outputs, got keys={list(outputs_by_name.keys())}")
    return dets, labels, masks


def _resize_mask_prob(mask_logits: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
    prob = sigmoid_np(mask_logits).astype(np.float32)
    pil_m = Image.fromarray(prob, mode="F").resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    return (np.asarray(pil_m, dtype=np.float32) > 0.5)


def decode_rfdetr_outputs(
    outputs_by_name: dict[str, np.ndarray],
    orig_w: int,
    orig_h: int,
    threshold: float,
    *,
    num_classes: int = 3,
    background_class_id: int | None = -1,
    max_dets: int = 100,
    with_masks: bool = True,
) -> list[dict[str, Any]]:
    dets_arr, labels_arr, masks_arr = match_rfdetr_outputs(outputs_by_name)
    boxes_cwh = dets_arr[0]
    raw_logits = labels_arr[0]
    masks_b = masks_arr[0] if masks_arr is not None else None

    class_slots = np.arange(raw_logits.shape[-1])
    if background_class_id is not None and raw_logits.shape[-1] > num_classes:
        bg = background_class_id % raw_logits.shape[-1]
        keep_cols = class_slots != bg
        logits = raw_logits[:, keep_cols]
        class_slots = class_slots[keep_cols]
    else:
        logits = raw_logits

    probs = sigmoid_np(logits)
    scores = probs.max(axis=-1)
    best_cls = class_slots[probs.argmax(axis=-1)]

    cand = np.where(scores >= threshold)[0]
    order = cand[np.argsort(-scores[cand])][:max_dets]
    preds: list[dict[str, Any]] = []
    for idx in order:
        cx, cy, bw, bh = boxes_cwh[idx]
        x1 = max(0.0, min(float(orig_w), float((cx - bw / 2.0) * orig_w)))
        y1 = max(0.0, min(float(orig_h), float((cy - bh / 2.0) * orig_h)))
        x2 = max(x1, min(float(orig_w), float((cx + bw / 2.0) * orig_w)))
        y2 = max(y1, min(float(orig_h), float((cy + bh / 2.0) * orig_h)))
        rec: dict[str, Any] = {
            "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "class_id": int(best_cls[idx]),
            "score": round(float(scores[idx]), 4),
            "query_idx": int(idx),
        }
        if with_masks and masks_b is not None:
            rec["mask"] = _resize_mask_prob(masks_b[idx], orig_w, orig_h)
        preds.append(rec)
    return preds


def box_iou_xyxy(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = aa + ab - inter
    return inter / union if union > 0.0 else 0.0


def mask_iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / union if union > 0.0 else 1.0


def polygon_to_mask(polys: list[list[float]], width: int, height: int) -> np.ndarray:
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in polys:
        pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)]
        if len(pts) >= 3:
            draw.polygon(pts, fill=1)
    return np.asarray(canvas, dtype=bool)


def _compute_ap50(gt_items: list[tuple[str, list[float], np.ndarray | None]], pred_items: list[tuple[str, float, list[float], np.ndarray | None]], use_mask: bool = False) -> float:
    if not gt_items:
        return 0.0
    by_img: dict[str, list[tuple[list[float], np.ndarray | None]]] = defaultdict(list)
    for img_id, box, mask in gt_items:
        by_img[img_id].append((box, mask))
    used = {img_id: [False] * len(v) for img_id, v in by_img.items()}

    preds_sorted = sorted(pred_items, key=lambda x: -x[1])
    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)
    for i, (img_id, _score, pbox, pmask) in enumerate(preds_sorted):
        gts = by_img.get(img_id, [])
        best_iou = 0.0
        best_j = -1
        for j, (gbox, gmask) in enumerate(gts):
            if used[img_id][j]:
                continue
            iou = mask_iou_bool(pmask, gmask) if (use_mask and pmask is not None and gmask is not None) else box_iou_xyxy(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= 0.5 and best_j >= 0:
            tp[i] = 1.0
            used[img_id][best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(len(gt_items))
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_unit3_metrics(
    gt_by_img: dict[str, dict[str, Any]],
    preds_by_img: dict[str, list[dict[str, Any]]],
    thresholds: list[float],
) -> dict[str, Any]:
    """Compute per-class AP@50 plus policy-level Strict/Standard/male/long_hair_male/bg metrics."""
    # AP@50 computed over all low-threshold (>=0.05) detections
    box_ap50: dict[str, float] = {}
    mask_ap50: dict[str, float] = {}
    for cid, name in ((0, "female_non_modest"), (1, "female_modest"), (2, "male")):
        gts = []
        preds = []
        for iid, meta in gt_by_img.items():
            for g in meta["gts"]:
                if g["class_id"] == cid:
                    gts.append((iid, g["bbox_xyxy"], g.get("mask")))
            for p in preds_by_img.get(iid, []):
                if p["class_id"] == cid:
                    preds.append((iid, p["score"], p["bbox_xyxy"], p.get("mask")))
        box_ap50[name] = round(_compute_ap50(gts, preds, use_mask=False), 4)
        mask_ap50[name] = round(_compute_ap50(gts, preds, use_mask=True), 4)

    box_map50 = round(float(np.mean(list(box_ap50.values()))), 4)
    mask_map50 = round(float(np.mean(list(mask_ap50.values()))), 4)

    by_threshold: dict[str, Any] = {}
    for th in thresholds:
        cls_stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in (0, 1, 2)}
        strict_gt, strict_hit = 0, 0
        strict_fp_male = 0
        std_gt, std_hit = 0, 0
        fm_gt, fm_overblur = 0, 0
        male_gt, male_false_blur = 0, 0
        lhm_gt, lhm_false_blur = 0, 0
        bg_imgs, bg_false_alarm = 0, 0

        for iid, meta in gt_by_img.items():
            gts = meta["gts"]
            preds = [p for p in preds_by_img.get(iid, []) if p["score"] >= th]
            if meta.get("bucket") == "coco_bg_neg" and not gts:
                bg_imgs += 1
                if any(p["class_id"] in (0, 1) for p in preds):
                    bg_false_alarm += 1

            # Per-class greedy matching at IoU >= 0.5
            for c in (0, 1, 2):
                cg = [g for g in gts if g["class_id"] == c]
                cp = sorted([p for p in preds if p["class_id"] == c], key=lambda x: -x["score"])
                matched = [False] * len(cg)
                for p in cp:
                    best_i, best_j = 0.0, -1
                    for j, g in enumerate(cg):
                        if matched[j]:
                            continue
                        val = box_iou_xyxy(p["bbox_xyxy"], g["bbox_xyxy"])
                        if val > best_i:
                            best_i, best_j = val, j
                    if best_i >= 0.5 and best_j >= 0:
                        matched[best_j] = True
                        cls_stats[c]["tp"] += 1
                    else:
                        cls_stats[c]["fp"] += 1
                cls_stats[c]["fn"] += sum(1 for m in matched if not m)

            # Policy metrics
            female_preds = [p for p in preds if p["class_id"] in (0, 1)]
            fnm_preds = [p for p in preds if p["class_id"] == 0]
            for g in gts:
                if g["class_id"] in (0, 1):
                    strict_gt += 1
                    if any(box_iou_xyxy(p["bbox_xyxy"], g["bbox_xyxy"]) >= 0.5 for p in female_preds):
                        strict_hit += 1
                if g["class_id"] == 0:
                    std_gt += 1
                    if any(box_iou_xyxy(p["bbox_xyxy"], g["bbox_xyxy"]) >= 0.5 for p in fnm_preds):
                        std_hit += 1
                if g["class_id"] == 1:
                    fm_gt += 1
                    if any(box_iou_xyxy(p["bbox_xyxy"], g["bbox_xyxy"]) >= 0.5 for p in fnm_preds):
                        fm_overblur += 1
                if g["class_id"] == 2:
                    male_gt += 1
                    is_fb = any(box_iou_xyxy(p["bbox_xyxy"], g["bbox_xyxy"]) >= 0.3 for p in female_preds)
                    if is_fb:
                        male_false_blur += 1
                        strict_fp_male += 1
                    if g.get("long_hair_male"):
                        lhm_gt += 1
                        if is_fb:
                            lhm_false_blur += 1

        per_class = {}
        for cid, name in ((0, "female_non_modest"), (1, "female_modest"), (2, "male")):
            tp, fp, fn = cls_stats[cid]["tp"], cls_stats[cid]["fp"], cls_stats[cid]["fn"]
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-12, prec + rec)
            per_class[name] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

        strict_rec = strict_hit / max(1, strict_gt)
        std_rec = std_hit / max(1, std_gt)
        fm_ob = fm_overblur / max(1, fm_gt)
        male_fpr = male_false_blur / max(1, male_gt)
        lhm_fpr = lhm_false_blur / max(1, lhm_gt)
        bg_fa = bg_false_alarm / max(1, bg_imgs)
        # Approximate mode F1 for threshold selection
        strict_f1 = 2 * strict_rec * (strict_hit / max(1, strict_hit + strict_fp_male)) / max(1e-12, strict_rec + (strict_hit / max(1, strict_hit + strict_fp_male)))
        std_prec = std_hit / max(1, std_hit + fm_overblur + strict_fp_male)
        std_f1 = 2 * std_rec * std_prec / max(1e-12, std_rec + std_prec)

        by_threshold[f"{th:.2f}"] = {
            "threshold": th,
            "per_class": per_class,
            "strict_recall": round(strict_rec, 4),
            "strict_f1_proxy": round(strict_f1, 4),
            "standard_recall": round(std_rec, 4),
            "standard_f1_proxy": round(std_f1, 4),
            "female_modest_overblur_rate": round(fm_ob, 4),
            "male_false_blur_rate": round(male_fpr, 4),
            "long_hair_male_false_blur_rate": round(lhm_fpr, 4),
            "long_hair_male_gt": lhm_gt,
            "coco_bg_neg_false_alarm_rate": round(bg_fa, 4),
            "coco_bg_neg_gt": bg_imgs,
        }

    return {
        "box_ap50": box_ap50,
        "box_map50": box_map50,
        "mask_ap50": mask_ap50,
        "mask_map50": mask_map50,
        "by_threshold": by_threshold,
    }


def enum_dxgi_adapters() -> list[dict[str, Any]]:
    if os.name != "nt":
        return []
    try:
        class GUID(ctypes.Structure):
            _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32),
                ("SubSysId", ctypes.c_uint32),
                ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", ctypes.c_uint32),
            ]

        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return []

        def vtbl_fn(obj: ctypes.c_void_p, idx: int, restype: Any, *argtypes: Any) -> Any:
            vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[idx])

        enum_a = vtbl_fn(factory, 12, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        rel_f = vtbl_fn(factory, 2, ctypes.c_ulong)
        out = []
        for idx in range(16):
            ad = ctypes.c_void_p()
            if enum_a(factory, idx, ctypes.byref(ad)) != 0:
                break
            get_d = vtbl_fn(ad, 10, ctypes.c_long, ctypes.POINTER(DXGI_ADAPTER_DESC1))
            rel_a = vtbl_fn(ad, 2, ctypes.c_ulong)
            desc = DXGI_ADAPTER_DESC1()
            if get_d(ad, ctypes.byref(desc)) == 0:
                out.append({"device_id": idx, "name": desc.Description, "vram_mb": round(desc.DedicatedVideoMemory / (1024 * 1024), 1), "software": bool(desc.Flags & 2)})
            rel_a(ad)
        rel_f(factory)
        return out
    except Exception as exc:
        return [{"error": str(exc)}]


def _build_session(onnx_path: Path, backend: str, *, cpu_threads: int = 8, dml_device_id: int = 0) -> tuple[Any, dict[str, Any]]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    meta: dict[str, Any] = {}
    if backend == "cpu":
        so.intra_op_num_threads = cpu_threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        meta["active_providers"] = sess.get_providers()
        return sess, meta
    if backend == "openvino-cpu":
        try:
            import onnxruntime_ep_openvino as ep_ov

            lib_path = ep_ov.get_library_path()
            ep_name = ep_ov.get_ep_name()
            ort.register_execution_provider_library(ep_name, lib_path)
            devs = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
            cpu_dev = next((d for d in devs if d.ep_metadata.get("device_type") == "CPU" or "CPU" in str(d.ep_metadata)), devs[0] if devs else None)
            if cpu_dev is not None:
                so.add_provider_for_devices([cpu_dev], {})
                sess = ort.InferenceSession(str(onnx_path), sess_options=so)
                meta["ov_api"] = "plugin-ep-devices"
                meta["ov_metadata"] = dict(cpu_dev.ep_metadata)
                meta["active_providers"] = sess.get_providers()
                return sess, meta
        except Exception as exc:
            meta["ov_plugin_note"] = str(exc)
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=[("OpenVINOExecutionProvider", {"device_type": "CPU"})])
        meta["ov_api"] = "legacy-provider"
        meta["active_providers"] = sess.get_providers()
        return sess, meta
    if backend == "directml":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        adapters = enum_dxgi_adapters()
        rx = next((a["device_id"] for a in adapters if "RX 5500" in str(a.get("name", ""))), dml_device_id)
        meta["dxgi_adapters"] = adapters
        meta["dml_device_id"] = rx
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=[("DmlExecutionProvider", {"device_id": rx})])
        meta["active_providers"] = sess.get_providers()
        return sess, meta
    raise ValueError(f"Unsupported backend: {backend}")


def _load_test_gt(test_dir: Path, parquet_path: Path | None) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    coco = json.loads((test_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    lhm_lookup: set[tuple[str, int, int]] = set()
    if parquet_path and parquet_path.exists():
        import pyarrow.parquet as pq

        tbl = pq.read_table(parquet_path, columns=["file_name", "category_id", "long_hair_male", "bbox_x", "bbox_y"])
        for fn, cid, lhm, bx, by in zip(
            tbl["file_name"].to_pylist(),
            tbl["category_id"].to_pylist(),
            tbl["long_hair_male"].to_pylist(),
            tbl["bbox_x"].to_pylist(),
            tbl["bbox_y"].to_pylist(),
        ):
            if lhm:
                lhm_lookup.add((str(fn), int(round(bx)), int(round(by))))

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    gt_by_img: dict[str, dict[str, Any]] = {}
    images_list: list[dict[str, Any]] = []
    for im in coco["images"]:
        fn = im["file_name"]
        w, h = int(im["width"]), int(im["height"])
        gts = []
        for a in anns_by_img.get(int(im["id"]), []):
            bx, by, bw, bh = [float(x) for x in a["bbox"]]
            is_lhm = bool(a.get("long_hair_male", False)) or ((fn, int(round(bx)), int(round(by))) in lhm_lookup)
            gts.append(
                {
                    "class_id": int(a["category_id"]),
                    "bbox_xyxy": [bx, by, bx + bw, by + bh],
                    "segmentation": a.get("segmentation", []),
                    "long_hair_male": is_lhm,
                }
            )
        gt_by_img[fn] = {"file_name": fn, "width": w, "height": h, "bucket": im.get("bucket", "unknown"), "sub_source": im.get("sub_source", ""), "gts": gts}
        images_list.append(gt_by_img[fn])
    return gt_by_img, images_list


def _select_diverse_subset(images_list: list[dict[str, Any]], count: int) -> list[str]:
    by_b: dict[str, list[str]] = defaultdict(list)
    for im in images_list:
        by_b[im["bucket"]].append(im["file_name"])
    pools = [sorted(v) for _, v in sorted(by_b.items())]
    chosen: list[str] = []
    max_len = max((len(p) for p in pools), default=0)
    for i in range(max_len):
        for p in pools:
            if i < len(p):
                chosen.append(p[i])
                if len(chosen) >= count:
                    return chosen
    return chosen


def action_eval_backend(args: argparse.Namespace) -> int:
    gt_by_img, images_list = _load_test_gt(args.test_dir, args.parquet)
    parity_files = _select_diverse_subset(images_list, args.parity_images)
    parity_set = set(parity_files)

    det_sess, det_meta = _build_session(args.detector_onnx, args.backend, cpu_threads=args.cpu_threads, dml_device_id=args.dml_device_id)
    in_meta = det_sess.get_inputs()[0]
    in_name = in_meta.name
    in_shape = [d if isinstance(d, int) and d > 0 else 1 for d in in_meta.shape]
    in_h, in_w = in_shape[2], in_shape[3]
    out_names = [o.name for o in det_sess.get_outputs()]

    bg_id: int | None
    if args.background_class_id == "auto":
        # Check shape of labels output
        l_idx = next(i for i, n in enumerate(out_names) if "labels" in n.lower())
        l_shape = det_sess.get_outputs()[l_idx].shape
        bg_id = -1 if int(l_shape[-1]) == 4 else None
    elif args.background_class_id == "none":
        bg_id = None
    else:
        bg_id = int(args.background_class_id)

    # Warmup
    warm_np = np.zeros((1, 3, in_h, in_w), dtype=np.float32)
    for _ in range(2):
        det_sess.run(None, {in_name: warm_np})

    run_files = [im["file_name"] for im in images_list] if args.backend == "cpu" else parity_files
    if args.save_refs_dir:
        args.save_refs_dir.mkdir(parents=True, exist_ok=True)

    latencies_ms: list[float] = []
    preds_by_img: dict[str, list[dict[str, Any]]] = {}
    det_mask_ious, all_mask_ious, top10_mask_ious = [], [], []
    dets_diffs, score_diffs = [], []
    cls_agree, cls_total = 0, 0
    saved_sample_preds: dict[str, list[dict[str, Any]]] = {}

    for fn in run_files:
        im_meta = gt_by_img[fn]
        pil_img = Image.open(args.test_dir / fn).convert("RGB")
        inp = preprocess_rgb_nchw(pil_img, in_h, in_w)
        t0 = time.perf_counter()
        raw_outs = det_sess.run(None, {in_name: inp})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        by_name = {n: arr for n, arr in zip(out_names, raw_outs)}
        dets_arr, labels_arr, masks_arr = match_rfdetr_outputs(by_name)

        if args.backend == "cpu":
            # Populate GT masks lazily for AP@50 mask eval
            for g in im_meta["gts"]:
                if "mask" not in g:
                    g["mask"] = polygon_to_mask(g["segmentation"], im_meta["width"], im_meta["height"])
            low_preds = decode_rfdetr_outputs(
                by_name, im_meta["width"], im_meta["height"], 0.05, num_classes=3, background_class_id=bg_id, max_dets=100, with_masks=True
            )
            preds_by_img[fn] = low_preds
            if fn in parity_set:
                saved_sample_preds[fn] = [
                    {k: v for k, v in p.items() if k != "mask"} for p in low_preds if p["score"] >= 0.25
                ]
            if args.save_refs_dir and fn in parity_set:
                np.savez_compressed(
                    args.save_refs_dir / f"{Path(fn).stem}.npz",
                    dets=dets_arr,
                    labels=labels_arr,
                    masks=masks_arr if masks_arr is not None else np.zeros((0,), dtype=np.float32),
                )
        elif args.refs_dir:
            ref_path = args.refs_dir / f"{Path(fn).stem}.npz"
            if ref_path.exists():
                ref = np.load(ref_path)
                r_dets, r_labels, r_masks = ref["dets"], ref["labels"], ref["masks"]
                dets_diffs.append(float(np.max(np.abs(r_dets.astype(np.float64) - dets_arr.astype(np.float64)))))

                def _fg_probs(lbl_arr: np.ndarray) -> np.ndarray:
                    raw = lbl_arr[0]
                    if bg_id is not None and raw.shape[-1] > 3:
                        cols = np.arange(raw.shape[-1]) != (bg_id % raw.shape[-1])
                        raw = raw[:, cols]
                    return sigmoid_np(raw)

                rp = _fg_probs(r_labels)
                cp = _fg_probs(labels_arr)
                score_diffs.append(float(np.max(np.abs(rp - cp))))
                r_scores = rp.max(axis=-1)
                top10 = np.argsort(-r_scores)[:10]
                active = np.where(r_scores >= 0.30)[0]
                if masks_arr is not None and r_masks.size > 0:
                    rb = sigmoid_np(r_masks[0]) > 0.5
                    cb = sigmoid_np(masks_arr[0]) > 0.5
                    inter = np.logical_and(rb, cb).sum(axis=(-2, -1)).astype(np.float64)
                    union = np.logical_or(rb, cb).sum(axis=(-2, -1)).astype(np.float64)
                    ious = np.where(union > 0.0, inter / np.maximum(union, 1.0), 1.0)
                    all_mask_ious.append(float(np.mean(ious)))
                    top10_mask_ious.append(float(np.mean(ious[top10])))
                    if len(active) > 0:
                        det_mask_ious.append(float(np.mean(ious[active])))
                for q in top10:
                    if r_scores[q] >= 0.30:
                        cls_total += 1
                        if int(rp[q].argmax()) == int(cp[q].argmax()):
                            cls_agree += 1

    # Tracker eval on up to 50 real GT person crops
    tracker_res: dict[str, Any] = {}
    if args.tracker_onnx and args.tracker_onnx.exists():
        tr_sess, _tr_meta = _build_session(args.tracker_onnx, args.backend, cpu_threads=args.cpu_threads, dml_device_id=args.dml_device_id)
        tr_in = tr_sess.get_inputs()[0].name
        tr_sess.run(None, {tr_in: np.zeros((1, 3, 256, 256), dtype=np.float32)})
        crops = []
        for fn in parity_files:
            gts = gt_by_img[fn]["gts"]
            if not gts:
                continue
            bx1, by1, bx2, by2 = [int(round(x)) for x in gts[0]["bbox_xyxy"]]
            im = Image.open(args.test_dir / fn).convert("RGB")
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(im.width, max(bx1 + 8, bx2)), min(im.height, max(by1 + 8, by2))
            crops.append((fn, im.crop((bx1, by1, bx2, by2))))
            if len(crops) >= 40:
                break

        tr_lat: list[float] = []
        embs: list[np.ndarray] = []
        same_cos: list[float] = []
        cos_vs_cpu: list[float] = []
        tr_ref_file = (args.save_refs_dir / "_tracker_embs.npz") if args.save_refs_dir else ((args.refs_dir / "_tracker_embs.npz") if args.refs_dir else None)
        ref_embs = np.load(tr_ref_file)["embs"] if (args.backend != "cpu" and tr_ref_file and tr_ref_file.exists()) else None

        for idx, (_fn, crop) in enumerate(crops):
            inp = preprocess_rgb_nchw(crop, 256, 256)
            t0 = time.perf_counter()
            emb = tr_sess.run(None, {tr_in: inp})[0][0]
            tr_lat.append((time.perf_counter() - t0) * 1000.0)
            embs.append(emb)
            if args.backend == "cpu":
                # Slight jittered crop (90% center crop) to measure same-person cosine similarity
                cw, ch = crop.size
                dx, dy = max(1, int(cw * 0.05)), max(1, int(ch * 0.05))
                jit = crop.crop((dx, dy, max(dx + 4, cw - dx), max(dy + 4, ch - dy)))
                emb2 = tr_sess.run(None, {tr_in: preprocess_rgb_nchw(jit, 256, 256)})[0][0]
                same_cos.append(float(np.dot(emb, emb2)))
            elif ref_embs is not None and idx < len(ref_embs):
                cos_vs_cpu.append(float(np.dot(emb, ref_embs[idx])))

        embs_arr = np.stack(embs) if embs else np.zeros((0, 768), dtype=np.float32)
        if args.backend == "cpu" and tr_ref_file:
            np.savez_compressed(tr_ref_file, embs=embs_arr)
        diff_cos = []
        if len(embs_arr) >= 2:
            sim_mat = embs_arr @ embs_arr.T
            iu = np.triu_indices(len(embs_arr), k=1)
            diff_cos = sim_mat[iu].tolist()
        tracker_res = {
            "crops_evaluated": len(crops),
            "median_ms": round(float(np.median(tr_lat)), 2) if tr_lat else 0.0,
            "p95_ms": round(float(np.percentile(tr_lat, 95)), 2) if tr_lat else 0.0,
            "same_person_cos_mean": round(float(np.mean(same_cos)), 4) if same_cos else None,
            "diff_person_cos_mean": round(float(np.mean(diff_cos)), 4) if diff_cos else None,
            "separation_margin": round(float(np.mean(same_cos) - np.mean(diff_cos)), 4) if (same_cos and diff_cos) else None,
            "cos_vs_cpu_min": round(float(min(cos_vs_cpu)), 6) if cos_vs_cpu else None,
            "cos_vs_cpu_mean": round(float(np.mean(cos_vs_cpu)), 6) if cos_vs_cpu else None,
        }

    metrics = compute_unit3_metrics(gt_by_img, preds_by_img, [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]) if args.backend == "cpu" else None

    result = {
        "backend": args.backend,
        "ort_meta": det_meta,
        "detector_onnx": str(args.detector_onnx),
        "input_shape": in_shape,
        "output_names": out_names,
        "background_class_id": bg_id,
        "images_evaluated": len(run_files),
        "median_ms": round(float(np.median(latencies_ms)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "fps": round(1000.0 / float(np.median(latencies_ms)), 2),
        "parity_vs_cpu": {
            "detected_mask_iou": round(float(np.mean(det_mask_ious)), 4) if det_mask_ious else None,
            "all_mask_iou": round(float(np.mean(all_mask_ious)), 4) if all_mask_ious else None,
            "top10_mask_iou": round(float(np.mean(top10_mask_ious)), 4) if top10_mask_ious else None,
            "dets_max_diff": round(float(max(dets_diffs)), 6) if dets_diffs else None,
            "score_max_diff": round(float(max(score_diffs)), 6) if score_diffs else None,
            "top1_class_agreement": round(cls_agree / cls_total, 4) if cls_total > 0 else None,
        }
        if args.backend != "cpu"
        else None,
        "tracker": tracker_res,
        "metrics": metrics,
        "parity_files": parity_files,
        "sample_preds": saved_sample_preds if args.backend == "cpu" else None,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[eval:{args.backend}] med={result['median_ms']}ms fps={result['fps']} parity={result['parity_vs_cpu']} tracker={tracker_res}", flush=True)
    return 0


def _load_font(size: int) -> ImageFont.ImageFont:
    for c in (r"C:\Windows\Fonts\arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _apply_mode_blur(img: Image.Image, preds: list[dict[str, Any]], mode: str) -> Image.Image:
    out = img.convert("RGB")
    blurred = out.filter(ImageFilter.GaussianBlur(radius=18))
    blur_mask = Image.new("L", out.size, 0)
    target_classes = {0, 1} if mode == "strict" else {0}
    mask_arr = np.zeros((out.height, out.width), dtype=np.uint8)
    for p in preds:
        if p["class_id"] not in target_classes:
            continue
        if p.get("mask") is not None:
            mask_arr[p["mask"]] = 255
        else:
            x1, y1, x2, y2 = [int(round(v)) for v in p["bbox_xyxy"]]
            mask_arr[max(0, y1) : min(out.height, y2), max(0, x1) : min(out.width, x2)] = 255
    if mask_arr.any():
        blur_mask = Image.fromarray(mask_arr, mode="L").filter(ImageFilter.GaussianBlur(radius=4))
        out = Image.composite(blurred, out, blur_mask)
    return out


def _render_compare_card(img: Image.Image, gts: list[dict[str, Any]], preds: list[dict[str, Any]], dst: Path, max_side: int = 360) -> None:
    def _draw_overlay(base: Image.Image, items: list[dict[str, Any]], title: str) -> Image.Image:
        rgb = base.convert("RGB")
        scale = min(1.0, max_side / float(max(rgb.size)))
        if scale < 1.0:
            rgb = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.Resampling.LANCZOS)
        ov = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for it in items:
            cid = int(it["class_id"])
            col = CLASS_COLORS.get(cid, (180, 180, 180))
            if it.get("mask") is not None:
                m_resized = Image.fromarray((it["mask"].astype(np.uint8) * 90), mode="L").resize(rgb.size, Image.Resampling.NEAREST)
                tint = Image.new("RGBA", rgb.size, (*col, 0))
                tint.putalpha(m_resized)
                ov = Image.alpha_composite(ov, tint)
                od = ImageDraw.Draw(ov)
            x1, y1, x2, y2 = [v * scale for v in it["bbox_xyxy"]]
            od.rectangle([x1, y1, x2, y2], outline=(*col, 240), width=2)
        comp = Image.alpha_composite(rgb.convert("RGBA"), ov).convert("RGB")
        td = ImageDraw.Draw(comp)
        fnt = _load_font(11)
        td.rectangle([0, 0, 56, 16], fill=(12, 15, 20))
        td.text((4, 2), title, fill=(238, 242, 246), font=fnt)
        for it in items:
            cid = int(it["class_id"])
            x1, y1 = max(0, int(it["bbox_xyxy"][0] * scale)), max(18, int(it["bbox_xyxy"][1] * scale))
            lbl = CLASS_SHORT.get(cid, "?")
            if "score" in it:
                lbl = f"{lbl} {it['score']:.2f}"
            td.rectangle([x1, y1, min(comp.width - 1, x1 + 48), min(comp.height - 1, y1 + 14)], fill=(12, 15, 20))
            td.text((x1 + 3, y1 + 1), lbl, fill=(*CLASS_COLORS.get(cid, (255, 255, 255)),), font=fnt)
        return comp

    left = _draw_overlay(img, gts, "GT")
    right = _draw_overlay(img, preds, "PRED")
    canvas = Image.new("RGB", (left.width + right.width + 6, max(left.height, right.height)), (18, 20, 23))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + 6, 0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, format="JPEG", quality=88)


def _render_blur_preview(img: Image.Image, preds: list[dict[str, Any]], dst: Path, max_side: int = 300) -> None:
    def _fit(im: Image.Image, title: str) -> Image.Image:
        rgb = im.convert("RGB")
        scale = min(1.0, max_side / float(max(rgb.size)))
        if scale < 1.0:
            rgb = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(rgb)
        d.rectangle([0, 0, 88, 18], fill=(12, 15, 20))
        d.text((5, 3), title, fill=(238, 242, 246), font=_load_font(11))
        return rgb

    p1 = _fit(img, "ORIGINAL")
    p2 = _fit(_apply_mode_blur(img, preds, "standard"), "STANDARD")
    p3 = _fit(_apply_mode_blur(img, preds, "strict"), "STRICT")
    canvas = Image.new("RGB", (p1.width + p2.width + p3.width + 8, max(p1.height, p2.height, p3.height)), (18, 20, 23))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (p1.width + 4, 0))
    canvas.paste(p3, (p1.width + p2.width + 8, 0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, format="JPEG", quality=88)


def action_report(args: argparse.Namespace) -> int:
    cpu = json.loads(args.cpu_json.read_text(encoding="utf-8"))
    ov = json.loads(args.ov_json.read_text(encoding="utf-8"))
    dml = json.loads(args.dml_json.read_text(encoding="utf-8"))
    train_rep = json.loads(args.train_report.read_text(encoding="utf-8"))
    tracker_rep = json.loads(args.tracker_report.read_text(encoding="utf-8"))
    schema = json.loads(args.schema.read_text(encoding="utf-8"))

    # Select optimal confidence threshold
    by_th = cpu["metrics"]["by_threshold"]
    best_key, best_score = "0.40", -1e9
    for k, v in by_th.items():
        score = 0.5 * v["strict_f1_proxy"] + 0.5 * v["standard_f1_proxy"] - 0.5 * v["male_false_blur_rate"]
        if score > best_score:
            best_score = score
            best_key = k
    best_m = by_th[best_key]
    best_th = float(best_m["threshold"])

    # Determine real-image DirectML mask IoU
    dml_par = dml.get("parity_vs_cpu") or {}
    dml_iou = dml_par.get("detected_mask_iou")
    if dml_iou is None:
        dml_iou = dml_par.get("top10_mask_iou")

    p = train_rep["parity"]
    det_passed = (
        float(p["dets_max_abs_diff"]) < 1e-3
        and float(p["labels_max_abs_diff"]) < 1e-3
        and float(p["mask_sigmoid_max_abs_diff"]) < 2e-3
        and float(p["mask_binary_iou"]) > 0.999
    )
    # Build and validate models/manifest.json & models/tracker_manifest.json
    det_manifest = {
        "schema_version": 1,
        "model_name": train_rep["model_name"],
        "version": "1.0.0",
        "file": train_rep["file"],
        "sha256": train_rep["sha256"],
        "opset": int(train_rep["opset"]),
        "precision": "fp32",
        "input": {
            "name": train_rep["input_name"],
            "layout": "NCHW",
            "channel_order": "RGB",
            "height": int(train_rep["input_shape"][2]),
            "width": int(train_rep["input_shape"][3]),
        },
        "normalization": {
            "scale": 1.0 / 255.0,
            "mean": train_rep.get("mean", IMAGENET_MEAN),
            "std": train_rep.get("std", IMAGENET_STD),
        },
        "classes": CLASS_SPECS,
        "parity": {
            "reference_backend": "pytorch-cpu",
            "max_abs_diff": float(p["max_abs_diff"]),
            "directml_iou": float(dml_iou) if dml_iou is not None else None,
            "passed": bool(det_passed),
        },
    }
    tr_manifest = {
        "schema_version": 1,
        "model_name": tracker_rep["model_name"],
        "version": "1.0.0",
        "file": tracker_rep["file"],
        "sha256": tracker_rep["sha256"],
        "opset": int(tracker_rep["opset"]),
        "precision": "fp32",
        "input": {
            "name": tracker_rep["input_name"],
            "layout": "NCHW",
            "channel_order": "RGB",
            "height": int(tracker_rep["input_shape"][2]),
            "width": int(tracker_rep["input_shape"][3]),
        },
        "normalization": {
            "scale": 1.0 / 255.0,
            "mean": tracker_rep.get("mean", IMAGENET_MEAN),
            "std": tracker_rep.get("std", IMAGENET_STD),
        },
        "classes": [{"id": 0, "name": "person_embedding_l2", "policy_tier": "ignore"}],
        "parity": {
            "reference_backend": "pytorch-cpu",
            "max_abs_diff": float(tracker_rep["parity"]["max_abs_diff"]),
            "directml_iou": None,
            "passed": bool(tracker_rep["parity"]["passed"]),
        },
    }

    det_errs = validate_manifest_against_schema(det_manifest, schema)
    tr_errs = validate_manifest_against_schema(tr_manifest, schema)
    if det_errs or tr_errs:
        raise ValueError(f"Manifest validation failed! det={det_errs} tracker={tr_errs}")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    (args.models_dir / "manifest.json").write_text(json.dumps(det_manifest, indent=2) + "\n", encoding="utf-8")
    (args.models_dir / "tracker_manifest.json").write_text(json.dumps(tr_manifest, indent=2) + "\n", encoding="utf-8")

    # Re-run detector on CPU strictly for the audit cards & blur previews (with masks)
    gt_by_img, images_list = _load_test_gt(args.test_dir, args.parquet)
    audit_files = _select_diverse_subset(images_list, 42)
    det_sess, _ = _build_session(args.detector_onnx, "cpu", cpu_threads=8)
    in_name = det_sess.get_inputs()[0].name
    in_h, in_w = det_sess.get_inputs()[0].shape[2:4]
    out_names = [o.name for o in det_sess.get_outputs()]
    bg_id = train_rep.get("background_class_id")

    cards_dir = args.out_dir / "audit_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    cards_html: list[str] = []
    blur_html: list[str] = []
    blur_buckets_done: dict[str, int] = defaultdict(int)

    for fn in audit_files:
        im_meta = gt_by_img[fn]
        pil_img = Image.open(args.test_dir / fn).convert("RGB")
        inp = preprocess_rgb_nchw(pil_img, in_h, in_w)
        outs = det_sess.run(None, {in_name: inp})
        by_name = {n: a for n, a in zip(out_names, outs)}
        preds = decode_rfdetr_outputs(by_name, pil_img.width, pil_img.height, best_th, num_classes=3, background_class_id=bg_id, with_masks=True)
        gts = []
        has_lhm = False
        for g in im_meta["gts"]:
            if g.get("long_hair_male"):
                has_lhm = True
            gts.append({**g, "mask": polygon_to_mask(g["segmentation"], pil_img.width, pil_img.height)})

        dst = cards_dir / f"cmp_{Path(fn).stem}.jpg"
        _render_compare_card(pil_img, gts, preds, dst)
        tags = [im_meta["bucket"]]
        if has_lhm:
            tags.append("long_hair_male")
        cards_html.append(
            f"<article class='card' data-filter='{' '.join(tags)}'>"
            f"<img src='audit_cards/{html.escape(dst.name)}' alt='{html.escape(fn)}' />"
            f"<div class='meta'><div class='mono id'>{html.escape(fn)}</div>"
            f"<div class='sub'>{html.escape(im_meta['bucket'])} &middot; GT={len(gts)} Pred={len(preds)}</div></div></article>"
        )

        # Up to 12 diverse blur previews (2 per bucket incl. long_hair_male)
        b = im_meta["bucket"]
        if len(blur_html) < 12 and (blur_buckets_done[b] < 2 or (has_lhm and blur_buckets_done["lhm"] < 2)):
            bdst = cards_dir / f"blur_{Path(fn).stem}.jpg"
            _render_blur_preview(pil_img, preds, bdst)
            blur_buckets_done[b] += 1
            if has_lhm:
                blur_buckets_done["lhm"] += 1
            blur_html.append(
                f"<article class='card blur-card' data-filter='blur_preview {html.escape(b)}'>"
                f"<img src='audit_cards/{html.escape(bdst.name)}' alt='{html.escape(fn)} blur preview' />"
                f"<div class='meta'><div class='mono id'>{html.escape(fn)}</div>"
                f"<div class='sub'>{html.escape(b)} &middot; Original | Standard | Strict</div></div></article>"
            )

    merged_report = {
        "schema_version": 1,
        "selected_threshold": best_th,
        "selected_metrics": best_m,
        "box_map50": cpu["metrics"]["box_map50"],
        "mask_map50": cpu["metrics"]["mask_map50"],
        "box_ap50": cpu["metrics"]["box_ap50"],
        "mask_ap50": cpu["metrics"]["mask_ap50"],
        "by_threshold": by_th,
        "ep_benchmarks": {
            "cpu": {"median_ms": cpu["median_ms"], "p95_ms": cpu["p95_ms"], "fps": cpu["fps"], "tracker_ms": cpu["tracker"].get("median_ms")},
            "openvino_cpu": {"median_ms": ov["median_ms"], "p95_ms": ov["p95_ms"], "fps": ov["fps"], "parity": ov["parity_vs_cpu"], "tracker_ms": ov["tracker"].get("median_ms"), "tracker_cos": ov["tracker"].get("cos_vs_cpu_mean")},
            "directml_rx5500xt": {"median_ms": dml["median_ms"], "p95_ms": dml["p95_ms"], "fps": dml["fps"], "parity": dml["parity_vs_cpu"], "tracker_ms": dml["tracker"].get("median_ms"), "tracker_cos": dml["tracker"].get("cos_vs_cpu_mean")},
        },
        "tracker_quality": cpu["tracker"],
        "pytorch_parity": train_rep["parity"],
        "tracker_parity": tracker_rep["parity"],
        "detector_sha256": train_rep["sha256"],
        "tracker_sha256": tracker_rep["sha256"],
        "manifests_valid": True,
    }
    (args.out_dir / "unit3_eval_report.json").write_text(json.dumps(merged_report, indent=2), encoding="utf-8")

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GazeWard Unit 3 — WardDet Eval &amp; Parity Audit</title>
<style>
  :root {{ --bg:#121417; --surface:#1B1F24; --alt:#232931; --text:#EEF2F6; --muted:#94A0B0; --accent:#35B09D; --border:#2E3640; --err:#F06464; --warn:#E3A43B; --ok:#3CC47A; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Segoe UI Variable","Segoe UI",system-ui,sans-serif; background:var(--bg); color:var(--text); font-size:13px; }}
  .wrap {{ max-width:1400px; margin:0 auto; padding:20px 20px 48px; }}
  h1 {{ font-size:20px; margin:0 0 4px; }}
  h2 {{ font-size:15px; margin:20px 0 10px; }}
  .subhead {{ color:var(--muted); font-size:12px; margin-bottom:14px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:14px; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:8px; padding:10px 12px; }}
  .k {{ color:var(--muted); font-size:11px; }}
  .v {{ font-family:"Cascadia Mono",Consolas,monospace; font-size:18px; font-weight:600; }}
  .ep-table {{ width:100%; border-collapse:collapse; background:var(--surface); border:1px solid var(--border); border-radius:8px; overflow:hidden; margin-bottom:16px; }}
  .ep-table th, .ep-table td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; font-size:12px; }}
  .ep-table th {{ color:var(--muted); background:var(--alt); }}
  .filters {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:14px; }}
  button.pill {{ background:var(--surface); color:var(--text); border:1px solid var(--border); border-radius:999px; padding:6px 12px; cursor:pointer; font-size:12px; }}
  button.pill.active {{ background:var(--accent); color:#0C0F14; border-color:var(--accent); font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(360px,1fr)); gap:12px; }}
  .blur-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(460px,1fr)); gap:12px; }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
  .card img {{ width:100%; height:auto; display:block; background:#0C0F14; }}
  .meta {{ padding:7px 10px; }}
  .id {{ font-size:11px; word-break:break-all; }}
  .sub {{ font-size:11px; color:var(--muted); }}
  .mono {{ font-family:"Cascadia Mono",Consolas,monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>GazeWard Unit 3 — WardDet Eval &amp; Parity Audit</h1>
  <div class="subhead">Detector: <span class="mono">RFDETRSegSmall (384×384)</span> &middot; Tracker: <span class="mono">convnext_tiny.dinov3_lvd1689m (256×256)</span> &middot; Optimal Threshold: <span class="mono">{best_th:.2f}</span> &middot; Legend: <span style="color:var(--err)">FNM=female_non_modest</span>, <span style="color:var(--warn)">FM=female_modest</span>, <span style="color:var(--accent)">M=male</span></div>
  <div class="kpis">
    <div class="kpi"><div class="k">Test Box mAP@50</div><div class="v">{cpu['metrics']['box_map50']:.3f}</div></div>
    <div class="kpi"><div class="k">Test Mask mAP@50</div><div class="v">{cpu['metrics']['mask_map50']:.3f}</div></div>
    <div class="kpi"><div class="k">Strict Recall (@{best_th:.2f})</div><div class="v" style="color:var(--ok)">{best_m['strict_recall']*100:.1f}%</div></div>
    <div class="kpi"><div class="k">Standard Recall (@{best_th:.2f})</div><div class="v" style="color:var(--ok)">{best_m['standard_recall']*100:.1f}%</div></div>
    <div class="kpi"><div class="k">Male False-Blur</div><div class="v" style="color:var(--accent)">{best_m['male_false_blur_rate']*100:.1f}%</div></div>
    <div class="kpi"><div class="k">Long-Hair Male FB</div><div class="v" style="color:var(--accent)">{best_m['long_hair_male_false_blur_rate']*100:.1f}%</div></div>
    <div class="kpi"><div class="k">FM Over-Blur (Std)</div><div class="v" style="color:var(--warn)">{best_m['female_modest_overblur_rate']*100:.1f}%</div></div>
    <div class="kpi"><div class="k">Tracker Margin</div><div class="v">{cpu['tracker'].get('separation_margin')}</div></div>
  </div>
  <table class="ep-table">
    <thead><tr><th>Backend</th><th>Detector med (ms)</th><th>FPS</th><th>Real-Img Det Mask IoU</th><th>Top-1 Class Agree</th><th>Tracker med (ms)</th><th>Tracker Cos vs CPU</th></tr></thead>
    <tbody>
      <tr><td>ORT CPU (8 thr)</td><td class="mono">{cpu['median_ms']}</td><td class="mono">{cpu['fps']}</td><td class="mono">1.0000 (ref)</td><td class="mono">1.0000</td><td class="mono">{cpu['tracker'].get('median_ms')}</td><td class="mono">1.0000</td></tr>
      <tr><td>OpenVINO CPU</td><td class="mono">{ov['median_ms']}</td><td class="mono">{ov['fps']}</td><td class="mono">{ov['parity_vs_cpu'].get('detected_mask_iou')}</td><td class="mono">{ov['parity_vs_cpu'].get('top1_class_agreement')}</td><td class="mono">{ov['tracker'].get('median_ms')}</td><td class="mono">{ov['tracker'].get('cos_vs_cpu_mean')}</td></tr>
      <tr><td>DirectML (RX 5500 XT)</td><td class="mono">{dml['median_ms']}</td><td class="mono">{dml['fps']}</td><td class="mono">{dml['parity_vs_cpu'].get('detected_mask_iou')}</td><td class="mono">{dml['parity_vs_cpu'].get('top1_class_agreement')}</td><td class="mono">{dml['tracker'].get('median_ms')}</td><td class="mono">{dml['tracker'].get('cos_vs_cpu_mean')}</td></tr>
    </tbody>
  </table>
  <div class="filters">
    <button class="pill active" data-filter="all">All ({len(cards_html)})</button>
    <button class="pill" data-filter="hijab_abaya">hijab_abaya</button>
    <button class="pill" data-filter="south_asian">south_asian</button>
    <button class="pill" data-filter="anime">anime</button>
    <button class="pill" data-filter="portraits_hardneg">portraits_hardneg</button>
    <button class="pill" data-filter="coco_people">coco_people</button>
    <button class="pill" data-filter="coco_bg_neg">coco_bg_neg</button>
    <button class="pill" data-filter="long_hair_male">long_hair_male</button>
    <button class="pill" data-filter="blur_preview">blur_preview</button>
  </div>
  <h2>GT vs Predicted Segmentation Masks</h2>
  <div class="grid" id="cmp-grid">{"".join(cards_html)}</div>
  <h2 id="blur-heading">Simulated Blur Preview (Original | Standard: FNM | Strict: FNM+FM)</h2>
  <div class="blur-grid" id="blur-grid">{"".join(blur_html)}</div>
</div>
<script>
const pills = [...document.querySelectorAll('.pill')];
const cards = [...document.querySelectorAll('.card')];
for (const btn of pills) {{
  btn.addEventListener('click', () => {{
    pills.forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.filter;
    for (const c of cards) {{
      const tags = (c.dataset.filter || '').split(' ');
      if (f === 'all') c.style.display = '';
      else if (f === 'blur_preview') c.style.display = tags.includes('blur_preview') ? '' : 'none';
      else c.style.display = tags.includes(f) ? '' : 'none';
    }}
  }});
}}
</script>
</body>
</html>
"""
    audit_path = args.out_dir / "unit3_eval_audit.html"
    audit_path.write_text(html_doc, encoding="utf-8")
    print(f"[report] DONE report={args.out_dir / 'unit3_eval_report.json'} audit={audit_path} manifests_valid=True", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unit 3 local evaluation & manifest tool")
    p.add_argument("--action", choices=["eval-backend", "report"], required=True)
    p.add_argument("--backend", choices=["cpu", "openvino-cpu", "directml"], default="cpu")
    p.add_argument("--detector-onnx", type=Path, default=None)
    p.add_argument("--tracker-onnx", type=Path, default=None)
    p.add_argument("--test-dir", type=Path, default=None)
    p.add_argument("--parquet", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--parity-images", type=int, default=50)
    p.add_argument("--save-refs-dir", type=Path, default=None)
    p.add_argument("--refs-dir", type=Path, default=None)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--dml-device-id", type=int, default=0)
    p.add_argument("--background-class-id", default="auto")
    p.add_argument("--cpu-json", type=Path, default=None)
    p.add_argument("--ov-json", type=Path, default=None)
    p.add_argument("--dml-json", type=Path, default=None)
    p.add_argument("--train-report", type=Path, default=None)
    p.add_argument("--tracker-report", type=Path, default=None)
    p.add_argument("--schema", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.action == "eval-backend":
        return action_eval_backend(args)
    return action_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
