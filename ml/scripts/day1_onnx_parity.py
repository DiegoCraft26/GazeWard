"""Day-1 ONNX export and ONNX Runtime CPU parity gate for GazeWard (WardDet).

Checks three targets before spending large Colab A100/G4 compute budgets:
1. ``dummy``: minimal conv net verifying torch.onnx.export + ORT CPU parity.
2. ``rfdetr-seg``: RF-DETR-Seg student architecture export + ORT CPU parity.
3. ``dinov3-convnext-t``: DINOv3 ConvNeXt-Tiny tracker backbone export + ORT CPU parity.

Run on Colab after installing deps (or with ``colab exec`` / ``colab run``):
    python ml/scripts/day1_onnx_parity.py --suite all --output-dir /content/gazeward_day1
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

PARITY_THRESHOLD = 1e-3
MASK_IOU_THRESHOLD = 0.999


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


class DummyStudent(nn.Module):
    """Minimal conv student matching the notebook Day-1 smoke test."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 4, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def export_torch_onnx(
    model: nn.Module,
    dummy: torch.Tensor,
    export_path: Path,
    *,
    input_name: str = "image",
    output_names: list[str] | None = None,
    opset: int = 17,
) -> None:
    export_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "input_names": [input_name],
        "output_names": output_names or ["output"],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, (dummy,), str(export_path), **kwargs)


def benchmark_ort_cpu(
    onnx_path: Path,
    input_feed: dict[str, np.ndarray],
    warmup: int = 1,
    runs: int = 5,
) -> tuple[list[np.ndarray], float, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs: list[np.ndarray] = []
    for _ in range(warmup):
        outputs = sess.run(None, input_feed)
    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        outputs = sess.run(None, input_feed)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return outputs, median_ms, p95_ms


def compare_outputs(
    pt_outputs: list[np.ndarray],
    ort_outputs: list[np.ndarray],
) -> tuple[float, list[dict[str, Any]]]:
    if len(pt_outputs) != len(ort_outputs):
        raise AssertionError(
            f"Output count mismatch: PyTorch={len(pt_outputs)} vs ORT={len(ort_outputs)}"
        )
    max_abs_diff = 0.0
    details: list[dict[str, Any]] = []
    for idx, (pt_arr, ort_arr) in enumerate(zip(pt_outputs, ort_outputs)):
        if pt_arr.shape != ort_arr.shape:
            raise AssertionError(
                f"Output[{idx}] shape mismatch: PyTorch={pt_arr.shape} vs ORT={ort_arr.shape}"
            )
        diff = float(np.max(np.abs(pt_arr.astype(np.float64) - ort_arr.astype(np.float64))))
        max_abs_diff = max(max_abs_diff, diff)
        details.append(
            {
                "index": idx,
                "shape": list(pt_arr.shape),
                "dtype": str(ort_arr.dtype),
                "max_abs_diff": diff,
            }
        )
    return max_abs_diff, details


def normalize_outputs(raw: Any) -> list[np.ndarray]:
    if isinstance(raw, torch.Tensor):
        return [raw.detach().cpu().numpy()]
    if isinstance(raw, (list, tuple)):
        return [item.detach().cpu().numpy() for item in raw if isinstance(item, torch.Tensor)]
    if isinstance(raw, dict):
        result: list[np.ndarray] = []
        for value in raw.values():
            if isinstance(value, torch.Tensor):
                result.append(value.detach().cpu().numpy())
        return result
    raise TypeError(f"Unsupported model output type: {type(raw)!r}")


def run_dummy_gate(output_dir: Path, opset: int, seed: int) -> dict[str, Any]:
    set_seed(seed)
    model = DummyStudent().eval()
    dummy = torch.randn(1, 3, 512, 512, dtype=torch.float32)
    export_path = output_dir / "dummy_smoke_test.onnx"
    with torch.no_grad():
        pt_outs = normalize_outputs(model(dummy))

    export_torch_onnx(model, dummy, export_path, input_name="image", output_names=["preds"], opset=opset)
    ort_outs, med_ms, p95_ms = benchmark_ort_cpu(export_path, {"image": dummy.numpy()})
    max_diff, details = compare_outputs(pt_outs, ort_outs)
    passed = max_diff < PARITY_THRESHOLD
    return {
        "target": "dummy",
        "onnx_file": str(export_path),
        "sha256": sha256_file(export_path),
        "params": count_parameters(model),
        "opset": opset,
        "input_shape": list(dummy.shape),
        "max_abs_diff": max_diff,
        "median_cpu_ms": round(med_ms, 2),
        "p95_cpu_ms": round(p95_ms, 2),
        "outputs": details,
        "passed": passed,
    }


def run_dinov3_gate(output_dir: Path, opset: int, seed: int, size: int) -> dict[str, Any]:
    import timm

    set_seed(seed)
    preferred_id = "convnext_tiny.dinov3_lvd1689m"
    fallback_id = "convnext_tiny"
    model_id = preferred_id
    try:
        model = timm.create_model(preferred_id, pretrained=False, num_classes=0)
    except Exception:
        model_id = fallback_id
        model = timm.create_model(fallback_id, pretrained=False, num_classes=0)
    model.eval()

    dummy = torch.randn(1, 3, size, size, dtype=torch.float32)
    export_path = output_dir / "dinov3_convnext_tiny_tracker.onnx"
    with torch.no_grad():
        pt_outs = normalize_outputs(model(dummy))

    export_torch_onnx(
        model,
        dummy,
        export_path,
        input_name="image",
        output_names=["embedding"],
        opset=opset,
    )
    ort_outs, med_ms, p95_ms = benchmark_ort_cpu(export_path, {"image": dummy.numpy()})
    max_diff, details = compare_outputs(pt_outs, ort_outs)
    passed = max_diff < PARITY_THRESHOLD
    return {
        "target": "dinov3-convnext-t",
        "timm_model_id": model_id,
        "used_fallback": model_id != preferred_id,
        "onnx_file": str(export_path),
        "sha256": sha256_file(export_path),
        "params": count_parameters(model),
        "opset": opset,
        "input_shape": list(dummy.shape),
        "max_abs_diff": max_diff,
        "median_cpu_ms": round(med_ms, 2),
        "p95_cpu_ms": round(p95_ms, 2),
        "outputs": details,
        "passed": passed,
    }


def _find_exported_onnx(export_dir: Path, before: set[Path]) -> Path:
    after = set(export_dir.rglob("*.onnx"))
    new_files = sorted(after - before, key=lambda p: p.stat().st_mtime, reverse=True)
    if new_files:
        return new_files[0]
    all_files = sorted(after, key=lambda p: p.stat().st_mtime, reverse=True)
    if not all_files:
        raise FileNotFoundError(f"No .onnx file produced inside {export_dir}")
    return all_files[0]


def run_rfdetr_seg_gate(
    output_dir: Path,
    opset: int,
    seed: int,
    variant: str,
    resolution: int | None,
) -> dict[str, Any]:
    import rfdetr

    set_seed(seed)
    cls = getattr(rfdetr, variant, None)
    if cls is None:
        available = [name for name in dir(rfdetr) if "Seg" in name]
        raise ValueError(f"Variant {variant!r} not found in rfdetr. Available: {available}")

    init_sig = inspect.signature(cls)
    init_kwargs: dict[str, Any] = {}
    if "pretrain_weights" in init_sig.parameters:
        init_kwargs["pretrain_weights"] = None
    if resolution is not None and "resolution" in init_sig.parameters:
        init_kwargs["resolution"] = resolution
    wrapper = cls(**init_kwargs)

    inner_model = getattr(getattr(wrapper, "model", None), "model", None)
    if inner_model is None:
        raise RuntimeError("Could not access underlying PyTorch module on RF-DETR wrapper.")
    inner_model.eval()
    params = count_parameters(inner_model)

    export_dir = output_dir / "rfdetr_seg"
    export_dir.mkdir(parents=True, exist_ok=True)
    before = set(export_dir.rglob("*.onnx"))

    export_sig = inspect.signature(wrapper.export)
    export_kwargs: dict[str, Any] = {"output_dir": str(export_dir)}
    if "format" in export_sig.parameters:
        export_kwargs["format"] = "onnx"
    if "opset_version" in export_sig.parameters:
        export_kwargs["opset_version"] = opset
    if "batch_size" in export_sig.parameters:
        export_kwargs["batch_size"] = 1
    if "verbose" in export_sig.parameters:
        export_kwargs["verbose"] = False
    if resolution is not None and "shape" in export_sig.parameters:
        export_kwargs["shape"] = (resolution, resolution)

    wrapper.export(**export_kwargs)
    onnx_path = _find_exported_onnx(export_dir, before)

    # Inspect the exported ONNX graph input shape so PyTorch and ORT run identical tensors.
    sess_probe = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = sess_probe.get_inputs()[0]
    input_name = input_meta.name
    shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in input_meta.shape]
    dummy_np = np.random.randn(*shape).astype(np.float32)
    dummy_pt = torch.from_numpy(dummy_np)

    device = torch.device("cpu")
    inner_model = inner_model.to(device)
    with torch.no_grad():
        raw_pt = inner_model(dummy_pt)
    if isinstance(raw_pt, dict):
        # Match common DETR output ordering by checking keys against ORT output names.
        ort_names = [o.name for o in sess_probe.get_outputs()]
        pt_outs = []
        matched_keys = []
        for out_name in ort_names:
            for key in (out_name, f"pred_{out_name}"):
                if key in raw_pt and isinstance(raw_pt[key], torch.Tensor):
                    pt_outs.append(raw_pt[key].detach().cpu().numpy())
                    matched_keys.append(key)
                    break
        if len(pt_outs) != len(ort_names):
            pt_outs = [
                v.detach().cpu().numpy()
                for v in raw_pt.values()
                if isinstance(v, torch.Tensor)
            ][: len(ort_names)]
    else:
        pt_outs = normalize_outputs(raw_pt)

    ort_outs, med_ms, p95_ms = benchmark_ort_cpu(onnx_path, {input_name: dummy_np})
    # Re-align output order by exact shape when dicts reorder keys (dets/labels/masks).
    if len(pt_outs) == len(ort_outs) and any(p.shape != o.shape for p, o in zip(pt_outs, ort_outs)):
        remaining = list(pt_outs)
        aligned: list[np.ndarray] = []
        for ort_arr in ort_outs:
            match_idx = next((i for i, p in enumerate(remaining) if p.shape == ort_arr.shape), None)
            if match_idx is None:
                break
            aligned.append(remaining.pop(match_idx))
        if len(aligned) == len(ort_outs):
            pt_outs = aligned

    max_diff, details = compare_outputs(pt_outs, ort_outs)
    ort_names = [o.name for o in sess_probe.get_outputs()]
    out_by_name = {
        name: (pt_arr, ort_arr, det)
        for name, pt_arr, ort_arr, det in zip(ort_names, pt_outs, ort_outs, details)
    }

    dets_diff = out_by_name["dets"][2]["max_abs_diff"] if "dets" in out_by_name else max_diff
    labels_diff = out_by_name["labels"][2]["max_abs_diff"] if "labels" in out_by_name else max_diff
    mask_sigmoid_diff: float | None = None
    mask_binary_iou: float | None = None
    if "masks" in out_by_name:
        pt_masks, ort_masks, mask_det = out_by_name["masks"]
        mask_sigmoid_diff, mask_binary_iou = compute_mask_parity(pt_masks, ort_masks)
        mask_det["sigmoid_max_abs_diff"] = mask_sigmoid_diff
        mask_det["binary_iou"] = mask_binary_iou

    passed = (
        dets_diff < PARITY_THRESHOLD
        and labels_diff < PARITY_THRESHOLD
        and (mask_sigmoid_diff is None or mask_sigmoid_diff < PARITY_THRESHOLD)
        and (mask_binary_iou is None or mask_binary_iou > MASK_IOU_THRESHOLD)
    )
    return {
        "target": "rfdetr-seg",
        "variant": variant,
        "onnx_file": str(onnx_path),
        "sha256": sha256_file(onnx_path),
        "params": params,
        "opset": opset,
        "input_name": input_name,
        "input_shape": shape,
        "ort_outputs": ort_names,
        "max_abs_diff": max_diff,
        "dets_max_abs_diff": dets_diff,
        "labels_max_abs_diff": labels_diff,
        "mask_sigmoid_max_abs_diff": mask_sigmoid_diff,
        "mask_binary_iou": mask_binary_iou,
        "median_cpu_ms": round(med_ms, 2),
        "p95_cpu_ms": round(p95_ms, 2),
        "outputs": details,
        "passed": passed,
    }


def parse_args() -> argparse.Namespace:
    default_out = "/content/gazeward_day1" if os.path.exists("/content") else "ml/day1_out"
    parser = argparse.ArgumentParser(description="GazeWard Day-1 ONNX export + ORT CPU parity gate")
    parser.add_argument(
        "--suite",
        choices=["all", "dummy", "rfdetr-seg", "dinov3-convnext-t"],
        default="all",
        help="Which export/parity check(s) to run.",
    )
    parser.add_argument(
        "--rfdetr-variant",
        default="RFDETRSegSmall",
        help="RF-DETR segmentation class name (e.g. RFDETRSegNano, RFDETRSegSmall, RFDETRSegMedium).",
    )
    parser.add_argument(
        "--rfdetr-resolution",
        type=int,
        default=None,
        help="Optional RF-DETR square resolution (must be divisible by patch_size * num_windows).",
    )
    parser.add_argument(
        "--dinov3-size",
        type=int,
        default=256,
        help="Square crop resolution for the DINOv3 ConvNeXt-Tiny tracker smoke test.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (min 17).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--output-dir", type=Path, default=Path(default_out), help="Directory for exports and JSON report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets = ["dummy", "rfdetr-seg", "dinov3-convnext-t"] if args.suite == "all" else [args.suite]

    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ort_providers": ort.get_available_providers(),
    }
    print(f"[day1] environment: {json.dumps(env_info)}")

    results: list[dict[str, Any]] = []
    any_failed = False

    for target in targets:
        print(f"\n[day1] running target: {target} ...")
        try:
            if target == "dummy":
                res = run_dummy_gate(args.output_dir, args.opset, args.seed)
            elif target == "rfdetr-seg":
                res = run_rfdetr_seg_gate(
                    args.output_dir,
                    args.opset,
                    args.seed,
                    args.rfdetr_variant,
                    args.rfdetr_resolution,
                )
            elif target == "dinov3-convnext-t":
                res = run_dinov3_gate(args.output_dir, args.opset, args.seed, args.dinov3_size)
            else:
                raise ValueError(f"Unknown target: {target}")
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[day1] {target}: {status} | params={res['params']:,} | "
                f"max_abs_diff={res['max_abs_diff']:.6g} | "
                f"ORT CPU med={res['median_cpu_ms']:.2f} ms p95={res['p95_cpu_ms']:.2f} ms"
            )
            if not res["passed"]:
                any_failed = True
        except Exception as exc:
            any_failed = True
            err_entry = {"target": target, "passed": False, "error": f"{type(exc).__name__}: {exc}"}
            results.append(err_entry)
            print(f"[day1] {target}: ERROR | {err_entry['error']}")

    report = {
        "schema_version": 1,
        "parity_threshold": PARITY_THRESHOLD,
        "environment": env_info,
        "results": results,
        "all_passed": not any_failed,
    }
    report_path = args.output_dir / "day1_parity_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[day1] report written to: {report_path}")
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
