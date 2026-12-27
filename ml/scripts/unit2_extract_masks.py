"""Unit 2 Step 2: Extract instance masks and COCO polygons from pilot images.

Auto-selects teacher based on HF_TOKEN gate status:
  - HTTP 200 on facebook/sam3 -> SAM 3 (Sam3Model + Sam3Processor)
  - Otherwise (e.g., 403 gated) -> IDEA-Research/grounding-dino-base + facebook/sam2.1-hiera-large
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image

FALLBACK_BOX_BUCKETS = {"portraits_hardneg", "hijab_abaya", "south_asian"}


def mask_to_coco_polygons(
    mask_bool: np.ndarray,
    *,
    min_area: float = 64.0,
    eps_ratio: float = 0.002,
) -> tuple[list[list[float]], list[float], float]:
    """Convert a 2D boolean mask into COCO polygons, [x, y, w, h] bbox, and pixel area."""
    mask_u8 = (mask_bool.astype(np.uint8)) * 255
    area = float(np.count_nonzero(mask_u8))
    if area < min_area:
        return [], [0.0, 0.0, 0.0, 0.0], 0.0

    ys, xs = np.nonzero(mask_u8)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bbox = [round(x0, 2), round(y0, 2), round(max(1.0, x1 - x0 + 1.0), 2), round(max(1.0, y1 - y0 + 1.0), 2)]

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < max(16.0, min_area * 0.1):
            continue
        eps = eps_ratio * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2).astype(np.float64)
        flat = [round(float(v), 2) for pair in pts for v in pair]
        if len(flat) >= 6:
            polygons.append(flat)
    if not polygons:
        return [], [0.0, 0.0, 0.0, 0.0], 0.0
    return polygons, bbox, round(area, 1)


def compute_mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    if inter == 0.0:
        return 0.0
    union = float(np.logical_or(a, b).sum())
    return inter / union if union > 0.0 else 0.0


def dedupe_overlapping_masks(
    instances: list[dict[str, Any]],
    *,
    iou_thresh: float = 0.75,
    max_instances: int = 12,
) -> list[dict[str, Any]]:
    """Greedy NMS over binary masks (stored under 'mask' key); returns highest-scoring unique masks."""
    ordered = sorted(instances, key=lambda x: float(x.get("score", 0.0)), reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        cm = cand["mask"]
        if any(compute_mask_iou(cm, k["mask"]) >= iou_thresh for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_instances:
            break
    return kept


def probe_sam3_access(hf_token: str | None) -> tuple[bool, int]:
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    try:
        r = requests.head(
            "https://huggingface.co/facebook/sam3/resolve/main/config.json",
            headers=headers,
            allow_redirects=True,
            timeout=15,
        )
        return r.status_code == 200, int(r.status_code)
    except Exception:
        return False, 0


def _to_2d_bool_mask(raw: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    arr = np.asarray(raw)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.dtype != bool:
        arr = arr > 0.0 if np.issubdtype(arr.dtype, np.floating) else arr > 0
    if arr.shape != (target_h, target_w):
        arr = cv2.resize(arr.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0
    return arr


class Sam3Teacher:
    name = "facebook/sam3"

    def __init__(self, device: str, hf_token: str | None) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = device
        self.processor = Sam3Processor.from_pretrained("facebook/sam3", token=hf_token)
        self.model = Sam3Model.from_pretrained("facebook/sam3", token=hf_token).to(device).eval()

    def extract(self, image: Image.Image, bucket: str) -> list[dict[str, Any]]:
        w, h = image.size
        prompts = ["anime character", "person"] if bucket == "anime" else ["person"]
        raw_instances: list[dict[str, Any]] = []
        for prompt in prompts:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                outputs = self.model(**inputs)
            res = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=0.35,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
            masks = res["masks"].detach().cpu().numpy()
            scores = res["scores"].detach().cpu().numpy() if "scores" in res else np.ones(len(masks))
            for m, sc in zip(masks, scores):
                mb = _to_2d_bool_mask(m, h, w)
                raw_instances.append({"mask": mb, "score": float(sc), "prompt": prompt})
        return dedupe_overlapping_masks(raw_instances)


class GdinoSam2Teacher:
    name = "IDEA-Research/grounding-dino-base+facebook/sam2.1-hiera-large"

    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        self.torch = torch
        self.device = device
        self.det_id = "IDEA-Research/grounding-dino-base"
        self.sam_id = "facebook/sam2.1-hiera-large"
        self.det_proc = AutoProcessor.from_pretrained(self.det_id)
        self.det_model = AutoModelForZeroShotObjectDetection.from_pretrained(self.det_id).to(device).eval()
        self.sam_proc = Sam2Processor.from_pretrained(self.sam_id)
        self.sam_model = Sam2Model.from_pretrained(self.sam_id).to(device).eval()
        self._det_post_sig = inspect.signature(self.det_proc.post_process_grounded_object_detection)

    def _detect_boxes(self, image: Image.Image, bucket: str) -> tuple[list[list[float]], list[float]]:
        w, h = image.size
        text = "anime character . person ." if bucket == "anime" else "person ."
        inputs = self.det_proc(images=image, text=text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.det_model(**inputs)

        kwargs: dict[str, Any] = {
            "input_ids": inputs["input_ids"],
            "text_threshold": 0.25,
            "target_sizes": [(h, w)],
        }
        if "threshold" in self._det_post_sig.parameters:
            kwargs["threshold"] = 0.30
        elif "box_threshold" in self._det_post_sig.parameters:
            kwargs["box_threshold"] = 0.30

        res = self.det_proc.post_process_grounded_object_detection(outputs, **kwargs)[0]
        boxes_t = res["boxes"].detach().cpu().numpy()
        scores_t = res["scores"].detach().cpu().numpy()

        boxes: list[list[float]] = []
        scores: list[float] = []
        for b, sc in zip(boxes_t, scores_t):
            x1 = max(0.0, min(float(w - 1), float(b[0])))
            y1 = max(0.0, min(float(h - 1), float(b[1])))
            x2 = max(x1 + 2.0, min(float(w), float(b[2])))
            y2 = max(y1 + 2.0, min(float(h), float(b[3])))
            if (x2 - x1) * (y2 - y1) < 128.0:
                continue
            boxes.append([x1, y1, x2, y2])
            scores.append(float(sc))

        # Box-level pre-cap sorted by confidence
        if boxes:
            order = np.argsort(scores)[::-1][:16]
            boxes = [boxes[i] for i in order]
            scores = [scores[i] for i in order]
        return boxes, scores

    def extract(self, image: Image.Image, bucket: str) -> list[dict[str, Any]]:
        w, h = image.size
        boxes, scores = self._detect_boxes(image, bucket)
        used_fallback = False
        if not boxes:
            if bucket in FALLBACK_BOX_BUCKETS:
                boxes = [[0.05 * w, 0.05 * h, 0.95 * w, 0.95 * h]]
                scores = [0.25]
                used_fallback = True
            else:
                return []

        sam_inputs = self.sam_proc(images=image, input_boxes=[boxes], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            sam_out = self.sam_model(**sam_inputs, multimask_output=False)
        post_masks = self.sam_proc.post_process_masks(
            sam_out.pred_masks.cpu(),
            sam_inputs["original_sizes"],
        )[0]
        arr = post_masks.detach().cpu().numpy() if hasattr(post_masks, "detach") else np.asarray(post_masks)
        raw_instances: list[dict[str, Any]] = []
        for i, sc in enumerate(scores):
            if i >= arr.shape[0]:
                break
            mb = _to_2d_bool_mask(arr[i], h, w)
            raw_instances.append(
                {"mask": mb, "score": float(sc), "prompt": "fallback_box" if used_fallback else "gdino_person"}
            )
        return dedupe_overlapping_masks(raw_instances)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unit 2 Step 2: Extract instance masks & COCO polygons")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--teacher", choices=["auto", "sam3", "gdino-sam2"], default="auto")
    p.add_argument("--min-area", type=float, default=256.0)
    return p.parse_args()


def main() -> int:
    import torch

    args = parse_args()
    manifest_path = args.work_dir / "pilot_manifest.jsonl"
    masks_path = args.work_dir / "masks.jsonl"
    images_dir = args.work_dir / "images"

    manifest = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_ids: set[str] = set()
    if masks_path.exists():
        for ln in masks_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["image_id"])

    hf_token = os.environ.get("HF_TOKEN") or None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam3_ok, sam3_code = probe_sam3_access(hf_token) if args.teacher in ("auto", "sam3") else (False, 0)
    if args.teacher == "sam3" and not sam3_ok:
        raise RuntimeError(f"facebook/sam3 requested but returned HTTP {sam3_code}")

    if args.teacher in ("auto", "sam3") and sam3_ok:
        print(f"[extract_masks] sam3_gate_status={sam3_code}; using facebook/sam3 on {device}", flush=True)
        teacher: Any = Sam3Teacher(device, hf_token)
    else:
        print(
            f"[extract_masks] sam3_gate_status={sam3_code}; using ungated gdino+sam2.1-large on {device}",
            flush=True,
        )
        teacher = GdinoSam2Teacher(device)

    (args.work_dir / "masks_meta.json").write_text(
        json.dumps({"teacher_used": teacher.name, "sam3_gate_status": sam3_code, "device": device}, indent=2),
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    processed = 0
    total_instances = 0
    with masks_path.open("a", encoding="utf-8") as fp:
        for row in manifest:
            image_id = row["image_id"]
            if image_id in done_ids:
                continue
            img_path = images_dir / row["file_name"]
            if not img_path.exists():
                continue
            image = Image.open(img_path).convert("RGB")
            w, h = image.size
            try:
                raw_insts = teacher.extract(image, row["bucket"])
            except Exception as exc:
                print(f"[extract_masks] WARN {image_id}: {type(exc).__name__}: {exc}", flush=True)
                raw_insts = []

            serialized: list[dict[str, Any]] = []
            for inst in raw_insts:
                polys, bbox, area = mask_to_coco_polygons(inst["mask"], min_area=args.min_area)
                if not polys:
                    continue
                serialized.append(
                    {
                        "id": len(serialized) + 1,
                        "bbox": bbox,
                        "segmentation": polys,
                        "area": area,
                        "score": round(float(inst["score"]), 4),
                        "prompt": inst.get("prompt", "person"),
                    }
                )
            total_instances += len(serialized)
            rec = {
                "image_id": image_id,
                "width": w,
                "height": h,
                "bucket": row["bucket"],
                "teacher": teacher.name,
                "instances": serialized,
            }
            fp.write(json.dumps(rec) + "\n")
            processed += 1
            if processed % 25 == 0 or processed == len(manifest) - len(done_ids):
                fp.flush()
                dt = time.perf_counter() - t0
                rate = processed / dt if dt > 0 else 0.0
                print(
                    f"[extract_masks] processed={processed}/{len(manifest) - len(done_ids)} "
                    f"instances={total_instances} rate={rate:.2f} img/s elapsed={dt:.1f}s",
                    flush=True,
                )

    print(f"[extract_masks] DONE teacher={teacher.name} processed={processed} instances={total_instances}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
