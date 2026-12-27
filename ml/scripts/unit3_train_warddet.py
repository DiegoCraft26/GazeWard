"""Unit 3 Colab training & ONNX export pipeline for GazeWard (WardDet).

Trains RFDETRSegSmall (384x384, 3 classes) on the Unit 2 Roboflow COCO dataset,
exports the pretrained L2-normalized DINOv3 ConvNeXt-Tiny tracker (256x256),
verifies real-image PyTorch-vs-ORT CPU parity, cross-checks ONNX decoding against
rfdetr.predict(), and chunks artifacts into 40 MB pieces for reliable download.

Classes (0-based, aligned with models/manifest.schema.json):
  0: female_non_modest (standard)
  1: female_modest     (strict)
  2: male              (ignore)
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PARITY_THRESHOLD = 1e-3
MASK_SIGMOID_THRESHOLD = 2e-3
MASK_IOU_THRESHOLD = 0.999
EXPECTED_CATEGORIES = [
    {"id": 0, "name": "female_non_modest", "supercategory": "standard"},
    {"id": 1, "name": "female_modest", "supercategory": "strict"},
    {"id": 2, "name": "male", "supercategory": "ignore"},
]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x64))


def compute_mask_parity(pt_masks: np.ndarray, ort_masks: np.ndarray) -> tuple[float, float]:
    pt_prob = sigmoid_np(pt_masks)
    ort_prob = sigmoid_np(ort_masks)
    sig_diff = float(np.max(np.abs(pt_prob - ort_prob)))
    pt_bin = pt_prob > 0.5
    ort_bin = ort_prob > 0.5
    inter = np.logical_and(pt_bin, ort_bin).sum(axis=(-2, -1)).astype(np.float64)
    union = np.logical_or(pt_bin, ort_bin).sum(axis=(-2, -1)).astype(np.float64)
    iou = np.where(union > 0.0, inter / np.maximum(union, 1.0), 1.0)
    return sig_diff, float(np.mean(iou))


def preprocess_image_nchw(
    image: Image.Image,
    height: int,
    width: int,
    mean: list[float] | tuple[float, ...] = IMAGENET_MEAN,
    std: list[float] | tuple[float, ...] = IMAGENET_STD,
) -> np.ndarray:
    rgb = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - m) / s
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


def sanitize_coco_splits(dataset_dir: Path) -> dict[str, Any]:
    """Ensure Roboflow COCO splits have info/licenses, valid 0-based categories, and clean polygons."""
    report: dict[str, Any] = {}
    for split in ("train", "valid", "test"):
        ann_path = dataset_dir / split / "_annotations.coco.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing COCO annotations: {ann_path}")
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        changed = False
        if not isinstance(data.get("info"), dict):
            data["info"] = {"description": f"GazeWard WardDet {split}", "version": "1.0"}
            changed = True
        if not isinstance(data.get("licenses"), list):
            data["licenses"] = []
            changed = True

        cats = data.get("categories") or []
        cat_ids = [int(c["id"]) for c in cats]
        if cat_ids != [0, 1, 2]:
            raise ValueError(f"{split}: expected categories [0, 1, 2], got {cat_ids}")
        cat_names = [c["name"] for c in cats]
        if cat_names != [c["name"] for c in EXPECTED_CATEGORIES]:
            raise ValueError(f"{split}: unexpected category names {cat_names}")

        kept_anns = []
        dropped_bbox = 0
        dropped_poly = 0
        for ann in data.get("annotations", []):
            bbox = ann.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4 or float(bbox[2]) <= 0 or float(bbox[3]) <= 0:
                dropped_bbox += 1
                changed = True
                continue
            seg = ann.get("segmentation")
            if not isinstance(seg, list):
                dropped_poly += 1
                changed = True
                continue
            clean_polys = [
                poly for poly in seg if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0
            ]
            if not clean_polys:
                dropped_poly += 1
                changed = True
                continue
            if len(clean_polys) != len(seg):
                ann["segmentation"] = clean_polys
                changed = True
            kept_anns.append(ann)

        if dropped_bbox or dropped_poly:
            data["annotations"] = kept_anns
        if changed:
            ann_path.write_text(json.dumps(data), encoding="utf-8")

        report[split] = {
            "images": len(data.get("images", [])),
            "annotations": len(kept_anns),
            "dropped_bbox": dropped_bbox,
            "dropped_poly": dropped_poly,
            "modified": changed,
        }
        print(f"[sanitize] {split}: {json.dumps(report[split])}", flush=True)
    return report


def export_dinov3_tracker(output_dir: Path, sample_img_path: Path, opset: int = 17, size: int = 256) -> dict[str, Any]:
    import onnxruntime as ort
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    model_id = "convnext_tiny.dinov3_lvd1689m"
    print(f"[tracker] loading pretrained {model_id}...", flush=True)
    backbone = timm.create_model(model_id, pretrained=True, num_classes=0).eval()
    data_cfg = timm.data.resolve_model_data_config(backbone)
    mean = [float(x) for x in data_cfg.get("mean", IMAGENET_MEAN)]
    std = [float(x) for x in data_cfg.get("std", IMAGENET_STD)]

    class L2NormTracker(nn.Module):
        def __init__(self, enc: nn.Module) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.enc(x)
            return F.normalize(feat, p=2.0, dim=-1)

    tracker = L2NormTracker(backbone).eval()
    params = sum(p.numel() for p in tracker.parameters())
    export_path = output_dir / "warddet_tracker_dinov3_v1.onnx"

    dummy_np = preprocess_image_nchw(Image.open(sample_img_path), size, size, mean, std)
    dummy_pt = torch.from_numpy(dummy_np)
    with torch.no_grad():
        pt_emb = tracker(dummy_pt).cpu().numpy()

    export_kwargs: dict[str, Any] = {
        "input_names": ["image"],
        "output_names": ["embedding"],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(tracker, (dummy_pt,), str(export_path), **export_kwargs)

    sess = ort.InferenceSession(str(export_path), providers=["CPUExecutionProvider"])
    ort_emb = sess.run(None, {"image": dummy_np})[0]
    max_diff = float(np.max(np.abs(pt_emb.astype(np.float64) - ort_emb.astype(np.float64))))
    emb_norm = float(np.linalg.norm(ort_emb.astype(np.float64)))
    passed = (max_diff < PARITY_THRESHOLD) and (abs(emb_norm - 1.0) < 1e-4)

    report = {
        "model_name": "warddet-tracker-dinov3-convnext-t",
        "timm_model_id": model_id,
        "pretrained": True,
        "file": export_path.name,
        "bytes": export_path.stat().st_size,
        "sha256": sha256_file(export_path),
        "params": params,
        "opset": opset,
        "input_name": "image",
        "input_shape": [1, 3, size, size],
        "output_shape": list(ort_emb.shape),
        "mean": mean,
        "std": std,
        "parity": {
            "reference_backend": "pytorch-cpu",
            "sample_image": sample_img_path.name,
            "max_abs_diff": max_diff,
            "ort_l2_norm": emb_norm,
            "passed": passed,
        },
    }
    (output_dir / "tracker_export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[tracker] DONE params={params} max_abs_diff={max_diff:.3e} norm={emb_norm:.6f} passed={passed}", flush=True)
    if not passed:
        raise RuntimeError(f"Tracker parity gate failed: max_abs_diff={max_diff}, norm={emb_norm}")
    return report


def _supported_train_kwargs(model: Any, candidate: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(model.train)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    allowed: set[str] = set(sig.parameters.keys())
    if has_var_kw:
        try:
            from rfdetr.config import TrainConfig

            if hasattr(TrainConfig, "model_fields"):
                allowed.update(TrainConfig.model_fields.keys())
            elif hasattr(TrainConfig, "__annotations__"):
                allowed.update(TrainConfig.__annotations__.keys())
        except Exception:
            return candidate
    filtered = {k: v for k, v in candidate.items() if k in allowed}
    dropped = sorted(set(candidate.keys()) - set(filtered.keys()))
    if dropped:
        print(f"[train] omitting unsupported rfdetr train kwargs: {dropped}", flush=True)
    return filtered


def find_best_checkpoint(run_dir: Path) -> Path:
    candidates = [
        "checkpoint_best_total.pth",
        "checkpoint_best_ema.pth",
        "checkpoint_best_regular.pth",
        "last_ema.pth",
        "last.ckpt",
    ]
    for name in candidates:
        p = run_dir / name
        if p.exists():
            return p
    all_ckpts = sorted(list(run_dir.rglob("*.pth")) + list(run_dir.rglob("*.ckpt")), key=lambda x: x.stat().st_mtime, reverse=True)
    if not all_ckpts:
        raise FileNotFoundError(f"No checkpoint found inside {run_dir}")
    return all_ckpts[0]


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def _decode_simple_boxes(
    dets_cwh: np.ndarray,
    raw_logits: np.ndarray,
    orig_w: int,
    orig_h: int,
    threshold: float,
    background_class_id: int | None,
) -> list[dict[str, Any]]:
    slots = np.arange(raw_logits.shape[-1])
    if background_class_id is not None:
        bg = background_class_id % raw_logits.shape[-1]
        keep_cols = slots != bg
        logits = raw_logits[:, keep_cols]
        slots = slots[keep_cols]
    else:
        logits = raw_logits
    probs = sigmoid_np(logits)
    scores = probs.max(axis=-1)
    cls_ids = slots[probs.argmax(axis=-1)]
    out = []
    for idx in np.where(scores >= threshold)[0]:
        cx, cy, bw, bh = dets_cwh[idx]
        xyxy = np.array(
            [
                (cx - bw / 2.0) * orig_w,
                (cy - bh / 2.0) * orig_h,
                (cx + bw / 2.0) * orig_w,
                (cy + bh / 2.0) * orig_h,
            ],
            dtype=np.float32,
        )
        out.append({"xyxy": xyxy, "class_id": int(cls_ids[idx]), "score": float(scores[idx])})
    return out


def _find_exported_onnx(export_dir: Path, before: set[Path]) -> Path:
    after = set(export_dir.rglob("*.onnx"))
    new_files = sorted(after - before, key=lambda p: p.stat().st_mtime, reverse=True)
    if new_files:
        return new_files[0]
    all_files = sorted(after, key=lambda p: p.stat().st_mtime, reverse=True)
    if not all_files:
        raise FileNotFoundError(f"No .onnx file produced inside {export_dir}")
    return all_files[0]


def _match_outputs_by_name(names: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for key in ("dets", "labels", "masks"):
        idx = next((i for i, n in enumerate(names) if key in n.lower()), None)
        if idx is None:
            raise KeyError(f"Could not find ONNX output containing {key!r} in {names}")
        mapping[key] = idx
    return mapping


def train_and_export_detector(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    import onnxruntime as ort
    import rfdetr
    import torch

    run_dir = output_dir / "rfdetr_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cls = getattr(rfdetr, args.variant, None)
    if cls is None:
        raise ValueError(f"Unknown rfdetr variant: {args.variant}")

    if not args.skip_train:
        print(f"[train] Initializing {args.variant} (COCO pretrained)...", flush=True)
        model = cls()
        candidate_kwargs = {
            "dataset_dir": str(args.dataset_dir),
            "output_dir": str(run_dir),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "eval_batch_size": args.eval_batch_size,
            "num_workers": args.num_workers,
            "lr": args.lr,
            "lr_encoder": args.lr_encoder,
            "early_stopping": True,
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_min_delta": 0.002,
            "checkpoint_interval": 5,
            "use_ema": True,
        }
        kwargs = _supported_train_kwargs(model, candidate_kwargs)
        print(f"[train] START kwargs={json.dumps(kwargs)}", flush=True)
        t0 = time.perf_counter()
        model.train(**kwargs)
        print(f"[train] DONE elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    best_ckpt = find_best_checkpoint(run_dir)
    print(f"[export] Loading best checkpoint: {best_ckpt}", flush=True)
    export_model = None
    try:
        init_kwargs: dict[str, Any] = {"pretrain_weights": str(best_ckpt)}
        if "num_classes" in inspect.signature(cls).parameters:
            init_kwargs["num_classes"] = 3
        export_model = cls(**init_kwargs)
    except Exception as exc:
        print(f"[export] {args.variant}(pretrain_weights=...) failed ({exc}); trying RFDETR.from_checkpoint...", flush=True)
        export_model = rfdetr.RFDETR.from_checkpoint(str(best_ckpt))

    export_tmp = output_dir / "export_tmp"
    export_tmp.mkdir(parents=True, exist_ok=True)
    before = set(export_tmp.rglob("*.onnx"))
    exp_sig = inspect.signature(export_model.export)
    exp_kwargs: dict[str, Any] = {"output_dir": str(export_tmp)}
    if "format" in exp_sig.parameters:
        exp_kwargs["format"] = "onnx"
    if "opset_version" in exp_sig.parameters:
        exp_kwargs["opset_version"] = args.opset
    if "batch_size" in exp_sig.parameters:
        exp_kwargs["batch_size"] = 1
    if "verbose" in exp_sig.parameters:
        exp_kwargs["verbose"] = False
    export_model.export(**exp_kwargs)
    raw_onnx = _find_exported_onnx(export_tmp, before)
    final_onnx = output_dir / "warddet_seg_small_v1.onnx"
    shutil.copy2(raw_onnx, final_onnx)

    # Persist/chunk trained artifacts BEFORE parity/predict checks so weights survive any post-export error.
    chunk_artifacts(
        output_dir,
        [
            ("warddet_seg_small_v1.onnx", final_onnx),
            ("warddet_tracker_dinov3_v1.onnx", output_dir / "warddet_tracker_dinov3_v1.onnx"),
            ("checkpoint_best_total.pth", best_ckpt),
        ],
        chunk_mb=40,
    )

    sess = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_shape = [d if isinstance(d, int) and d > 0 else 1 for d in in_meta.shape]
    h, w = in_shape[2], in_shape[3]
    out_names = [o.name for o in sess.get_outputs()]
    idx_map = _match_outputs_by_name(out_names)
    print(f"[export] ONNX input={in_name} shape={in_shape} outputs={out_names} idx_map={idx_map}", flush=True)

    # Run PyTorch-vs-ORT CPU parity on 3 real test images
    test_imgs = sorted((args.dataset_dir / "test").glob("*.jpg"))[:3]
    inner_model = getattr(getattr(export_model, "model", None), "model", None)
    if inner_model is None:
        raise RuntimeError("Could not access inner PyTorch module on RF-DETR wrapper for parity check")
    inner_model = inner_model.to(torch.device("cpu")).eval()
    params = sum(p.numel() for p in inner_model.parameters())

    worst_dets = 0.0
    worst_labels = 0.0
    worst_mask_sig = 0.0
    worst_mask_raw = 0.0
    min_mask_iou = 1.0
    bg_check_scores: dict[str, dict[str, Any]] = {"neg1": {"matched": 0, "total": 0}, "none": {"matched": 0, "total": 0}}
    out_shapes: dict[str, list[int]] = {}
    predict_samples: list[dict[str, Any]] = []

    cached_ort: list[tuple[Path, int, int, np.ndarray, np.ndarray]] = []
    # Loop 1: PyTorch-vs-ORT CPU parity only (never call export_model.predict() here — it moves model to CUDA).
    for img_p in test_imgs:
        pil_img = Image.open(img_p).convert("RGB")
        inp_np = preprocess_image_nchw(pil_img, h, w)
        ort_outs = sess.run(None, {in_name: inp_np})
        for n, arr in zip(out_names, ort_outs):
            out_shapes[n] = list(arr.shape)

        with torch.no_grad():
            raw_pt = inner_model(torch.from_numpy(inp_np))
        if not isinstance(raw_pt, dict):
            raise TypeError(f"Expected dict from RF-DETR inner model, got {type(raw_pt)!r}")
        pt_dets = (raw_pt.get("pred_boxes") if "pred_boxes" in raw_pt else raw_pt.get("dets")).detach().cpu().numpy()
        pt_labels = (raw_pt.get("pred_logits") if "pred_logits" in raw_pt else raw_pt.get("labels")).detach().cpu().numpy()
        pt_masks = (raw_pt.get("pred_masks") if "pred_masks" in raw_pt else raw_pt.get("masks")).detach().cpu().numpy()

        ort_dets = ort_outs[idx_map["dets"]]
        ort_labels = ort_outs[idx_map["labels"]]
        ort_masks = ort_outs[idx_map["masks"]]

        d_diff = float(np.max(np.abs(pt_dets.astype(np.float64) - ort_dets.astype(np.float64))))
        l_diff = float(np.max(np.abs(pt_labels.astype(np.float64) - ort_labels.astype(np.float64))))
        m_raw = float(np.max(np.abs(pt_masks.astype(np.float64) - ort_masks.astype(np.float64))))
        m_sig, m_iou = compute_mask_parity(pt_masks, ort_masks)

        worst_dets = max(worst_dets, d_diff)
        worst_labels = max(worst_labels, l_diff)
        worst_mask_raw = max(worst_mask_raw, m_raw)
        worst_mask_sig = max(worst_mask_sig, m_sig)
        min_mask_iou = min(min_mask_iou, m_iou)
        print(
            f"[parity] {img_p.name}: dets={d_diff:.3e} labels={l_diff:.3e} "
            f"mask_sig={m_sig:.3e} mask_raw={m_raw:.3e} mask_iou={m_iou:.6f}",
            flush=True,
        )
        cached_ort.append((img_p, pil_img.width, pil_img.height, ort_dets, ort_labels))

    # Loop 2: cross-check decoded ONNX outputs against export_model.predict() after CPU parity finishes.
    for img_p, orig_w, orig_h, ort_dets, ort_labels in cached_ort:
        try:
            pred_sv = export_model.predict(str(img_p), threshold=0.4)
            p_xyxy = np.asarray(pred_sv.xyxy)
            p_cls = np.asarray(pred_sv.class_id).astype(int).tolist()
            p_conf = np.asarray(pred_sv.confidence).astype(float).tolist()
            predict_samples.append({"image": img_p.name, "n_pred": len(p_cls), "class_ids": p_cls[:10], "confs": [round(x, 3) for x in p_conf[:10]]})
            for mode_name, bg_id in (("neg1", -1), ("none", None)):
                dec = _decode_simple_boxes(ort_dets[0], ort_labels[0], orig_w, orig_h, 0.4, bg_id)
                for _j, (box, cid) in enumerate(zip(p_xyxy, p_cls)):
                    bg_check_scores[mode_name]["total"] += 1
                    best_m = any(d["class_id"] == cid and _box_iou_xyxy(d["xyxy"], box) >= 0.9 for d in dec)
                    if best_m:
                        bg_check_scores[mode_name]["matched"] += 1
        except Exception as exc:
            print(f"[export] WARN predict cross-check failed on {img_p.name}: {exc}", flush=True)

    label_slots = int(out_shapes[out_names[idx_map["labels"]]][-1])
    if label_slots == 4:
        bg_class_id: int | None = -1
        if bg_check_scores["none"]["matched"] > bg_check_scores["neg1"]["matched"]:
            bg_class_id = None
    else:
        bg_class_id = None

    passed = (
        worst_dets < PARITY_THRESHOLD
        and worst_labels < PARITY_THRESHOLD
        and worst_mask_sig < MASK_SIGMOID_THRESHOLD
        and min_mask_iou > MASK_IOU_THRESHOLD
    )

    # Grab final training log summary if present
    train_summary: dict[str, Any] = {}
    for cand_name in ("log.txt", "results.json", "metrics.json", "training_config.json"):
        p = run_dir / cand_name
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            train_summary[cand_name] = txt[-1200:] if cand_name == "log.txt" else txt[:1200]

    class_names_attr = getattr(export_model, "class_names", None)
    report = {
        "model_name": f"warddet-{args.variant.lower()}",
        "variant": args.variant,
        "file": final_onnx.name,
        "bytes": final_onnx.stat().st_size,
        "sha256": sha256_file(final_onnx),
        "params": params,
        "opset": args.opset,
        "best_checkpoint": str(best_ckpt),
        "input_name": in_name,
        "input_shape": in_shape,
        "output_names": out_names,
        "output_shapes": out_shapes,
        "label_slots": label_slots,
        "background_class_id": bg_class_id,
        "bg_check_scores": bg_check_scores,
        "predict_samples": predict_samples,
        "rfdetr_class_names": list(class_names_attr) if isinstance(class_names_attr, (list, tuple)) else str(class_names_attr),
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "parity": {
            "reference_backend": "pytorch-cpu",
            "images_tested": [p.name for p in test_imgs],
            "dets_max_abs_diff": worst_dets,
            "labels_max_abs_diff": worst_labels,
            "mask_sigmoid_max_abs_diff": worst_mask_sig,
            "mask_raw_max_abs_diff": worst_mask_raw,
            "mask_binary_iou": min_mask_iou,
            "max_abs_diff": max(worst_dets, worst_labels, worst_mask_sig),
            "passed": passed,
        },
        "train_summary": train_summary,
        "best_ckpt_path": str(best_ckpt),
    }
    (output_dir / "train_export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[export] DONE passed={passed} bg_class_id={bg_class_id} dets={worst_dets:.3e} labels={worst_labels:.3e} mask_sig={worst_mask_sig:.3e} mask_iou={min_mask_iou:.6f}", flush=True)
    if not passed:
        raise RuntimeError(f"Detector PyTorch-vs-ORT CPU parity failed: {report['parity']}")
    return report


def chunk_artifacts(output_dir: Path, files: list[tuple[str, Path]], chunk_mb: int = 40) -> dict[str, Any]:
    dl_dir = output_dir / "dl_chunks"
    if dl_dir.exists():
        shutil.rmtree(dl_dir)
    dl_dir.mkdir(parents=True, exist_ok=True)
    chunk_sz = chunk_mb * 1024 * 1024
    entries = []
    for logical_name, src in files:
        if not src.exists():
            continue
        size = src.stat().st_size
        digest = sha256_file(src)
        parts = []
        with src.open("rb") as fp:
            idx = 0
            while True:
                buf = fp.read(chunk_sz)
                if not buf:
                    break
                pname = f"{logical_name}.part_{idx:02d}"
                (dl_dir / pname).write_bytes(buf)
                parts.append(pname)
                idx += 1
        entries.append({"name": logical_name, "bytes": size, "sha256": digest, "parts": parts})
        print(f"[chunk] {logical_name}: {size/1e6:.2f} MB -> {len(parts)} chunks sha256={digest[:12]}...", flush=True)
    man = {"artifacts": entries}
    (output_dir / "dl_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unit 3: Train & export WardDet on Colab")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--variant", default="RFDETRSegSmall")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-encoder", type=float, default=1.5e-4)
    p.add_argument("--early-stopping-patience", type=int, default=6)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--skip-tracker", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sanitize_coco_splits(args.dataset_dir)

    test_imgs = sorted((args.dataset_dir / "test").glob("*.jpg"))
    if not test_imgs:
        raise FileNotFoundError(f"No test images found under {args.dataset_dir / 'test'}")

    if not args.skip_tracker:
        export_dinov3_tracker(args.output_dir, test_imgs[0], opset=args.opset, size=256)

    det_report = train_and_export_detector(args, args.output_dir)
    if not (args.output_dir / "dl_manifest.json").exists():
        best_ckpt = Path(det_report["best_ckpt_path"])
        files = [
            ("warddet_seg_small_v1.onnx", args.output_dir / "warddet_seg_small_v1.onnx"),
            ("warddet_tracker_dinov3_v1.onnx", args.output_dir / "warddet_tracker_dinov3_v1.onnx"),
            ("checkpoint_best_total.pth", best_ckpt),
        ]
        chunk_artifacts(args.output_dir, files, chunk_mb=40)
    print("[unit3_train] ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
