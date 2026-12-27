"""Unit 1.5 local ONNX quantization, EP benchmarking, and parity reporting for GazeWard.

Subcommands (--action):
  quantize : Produce dynamic QUInt8 (MatMul/Gemm) variants for downloaded FP32 models.
  bench    : Benchmark CPU / OpenVINO (CPU, GPU) / DirectML and compare against FP32 CPU refs.
  report   : Merge per-backend JSON reports into local_ep_benchmark.json and an HTML dashboard.
"""

from __future__ import annotations

import argparse
import ctypes
import html
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
TARGET_FRAME0_MS = 150.0
DETECTOR_BASES = ("rfdetr-seg-nano", "rfdetr-seg-small")
TRACKER_BASES = ("dinov3_convnext_tiny_tracker",)
ALL_BASES = DETECTOR_BASES + TRACKER_BASES


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x64))


def mean_binary_iou(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    ref_bin = sigmoid_np(ref_logits) > 0.5
    cand_bin = sigmoid_np(cand_logits) > 0.5
    inter = np.logical_and(ref_bin, cand_bin).sum(axis=(-2, -1)).astype(np.float64)
    union = np.logical_or(ref_bin, cand_bin).sum(axis=(-2, -1)).astype(np.float64)
    iou = np.where(union > 0.0, inter / np.maximum(union, 1.0), 1.0)
    return float(np.mean(iou))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def base_name_for(onnx_path: Path) -> str:
    stem = onnx_path.stem
    return stem[:-5] if stem.endswith("-int8") else stem


def list_models(models_dir: Path) -> list[Path]:
    models: list[Path] = []
    for base in ALL_BASES:
        for suffix in ("", "-int8"):
            p = models_dir / f"{base}{suffix}.onnx"
            if p.exists():
                models.append(p)
    return models


def enum_dxgi_adapters() -> list[dict[str, Any]]:
    """Enumerate Windows DXGI adapters via ctypes so DirectML device_id maps to GPU name."""
    if os.name != "nt":
        return []
    try:
        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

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

        iid = GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        dxgi = ctypes.windll.dxgi
        factory = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return []

        def vtbl_fn(obj: ctypes.c_void_p, idx: int, restype: Any, *argtypes: Any) -> Any:
            vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[idx])

        enum_adapters1 = vtbl_fn(factory, 12, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        release_factory = vtbl_fn(factory, 2, ctypes.c_ulong)
        adapters: list[dict[str, Any]] = []
        idx = 0
        while idx < 16:
            adapter = ctypes.c_void_p()
            if enum_adapters1(factory, idx, ctypes.byref(adapter)) != 0:
                break
            get_desc1 = vtbl_fn(adapter, 10, ctypes.c_long, ctypes.POINTER(DXGI_ADAPTER_DESC1))
            release_adapter = vtbl_fn(adapter, 2, ctypes.c_ulong)
            desc = DXGI_ADAPTER_DESC1()
            if get_desc1(adapter, ctypes.byref(desc)) == 0:
                adapters.append(
                    {
                        "device_id": idx,
                        "name": desc.Description,
                        "vendor_id": hex(desc.VendorId),
                        "vram_mb": round(desc.DedicatedVideoMemory / (1024 * 1024), 1),
                        "software": bool(desc.Flags & 2),
                    }
                )
            release_adapter(adapter)
            idx += 1
        release_factory(factory)
        return adapters
    except Exception as exc:
        return [{"error": f"{type(exc).__name__}: {exc}"}]


def action_quantize(models_dir: Path, out_json: Path) -> int:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    results: list[dict[str, Any]] = []
    for base in ALL_BASES:
        src = models_dir / f"{base}.onnx"
        dst = models_dir / f"{base}-int8.onnx"
        if not src.exists():
            print(f"[quantize] SKIP missing {src}")
            results.append({"base": base, "status": "missing", "src": str(src)})
            continue
        t0 = time.perf_counter()
        try:
            quantize_dynamic(
                model_input=str(src),
                model_output=str(dst),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            dt = time.perf_counter() - t0
            src_mb = src.stat().st_size / (1024 * 1024)
            dst_mb = dst.stat().st_size / (1024 * 1024)
            entry = {
                "base": base,
                "status": "ok",
                "src": str(src),
                "dst": str(dst),
                "src_mb": round(src_mb, 2),
                "dst_mb": round(dst_mb, 2),
                "ratio": round(dst_mb / src_mb, 3) if src_mb > 0 else None,
                "elapsed_s": round(dt, 2),
            }
            print(f"[quantize] OK {dst.name}: {src_mb:.1f} MB -> {dst_mb:.1f} MB ({dt:.1f}s)")
        except Exception as exc:
            entry = {
                "base": base,
                "status": "error",
                "src": str(src),
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[quantize] ERROR {src.name}: {entry['error']}")
        results.append(entry)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    return 0


def build_session(
    onnx_path: Path,
    backend: str,
    *,
    cpu_threads: int = 6,
    dml_device_id: int = 0,
    ov_registered: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    meta: dict[str, Any] = {}

    if backend == "cpu":
        so.intra_op_num_threads = cpu_threads
        so.inter_op_num_threads = 1
        meta["intra_op_num_threads"] = cpu_threads
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        meta["active_providers"] = sess.get_providers()
        return sess, meta

    if backend in ("openvino-cpu", "openvino-gpu"):
        target = "CPU" if backend == "openvino-cpu" else "GPU"
        assert ov_registered is not None
        device = ov_registered.get(target)
        if device is not None:
            so.add_provider_for_devices([device], {})
            sess = ort.InferenceSession(str(onnx_path), sess_options=so)
            meta["ov_api"] = "plugin-ep-devices"
            meta["ov_device"] = target
            meta["ov_metadata"] = dict(device.ep_metadata)
            meta["active_providers"] = sess.get_providers()
            return sess, meta
        # Fallback to legacy provider tuple if plugin device registration did not expose target
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=[("OpenVINOExecutionProvider", {"device_type": target})],
        )
        meta["ov_api"] = "legacy-provider"
        meta["ov_device"] = target
        meta["active_providers"] = sess.get_providers()
        return sess, meta

    if backend == "directml":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        meta["dml_device_id"] = dml_device_id
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=[("DmlExecutionProvider", {"device_id": dml_device_id})],
        )
        meta["active_providers"] = sess.get_providers()
        return sess, meta

    raise ValueError(f"Unsupported backend: {backend}")


def compute_parity(
    base: str,
    out_names: list[str],
    ref_map: dict[str, np.ndarray],
    cand_outs: list[np.ndarray],
) -> dict[str, Any]:
    cand_map = {name: arr for name, arr in zip(out_names, cand_outs)}
    if base in DETECTOR_BASES:
        dets_diff = float(np.max(np.abs(ref_map["dets"].astype(np.float64) - cand_map["dets"].astype(np.float64))))
        labels_diff = float(
            np.max(np.abs(ref_map["labels"].astype(np.float64) - cand_map["labels"].astype(np.float64)))
        )
        ref_m = ref_map["masks"]
        cand_m = cand_map["masks"]
        masks_sig_diff = float(np.max(np.abs(sigmoid_np(ref_m) - sigmoid_np(cand_m))))
        all_iou = mean_binary_iou(ref_m, cand_m)
        # Top-10 queries ranked by max class score from the reference CPU FP32 run.
        scores = np.max(sigmoid_np(ref_map["labels"][0]), axis=-1)
        top10_idx = np.argsort(scores)[-10:]
        top10_iou = mean_binary_iou(ref_m[:, top10_idx], cand_m[:, top10_idx])
        return {
            "dets_max_abs_diff": dets_diff,
            "labels_max_abs_diff": labels_diff,
            "masks_sigmoid_max_abs_diff": masks_sig_diff,
            "mask_binary_iou": all_iou,
            "top10_mask_iou": top10_iou,
            "parity_ok": all_iou >= 0.95 and top10_iou >= 0.95,
        }

    # Tracker embedding model
    ref_emb = next(iter(ref_map.values()))
    cand_emb = cand_outs[0]
    diff = float(np.max(np.abs(ref_emb.astype(np.float64) - cand_emb.astype(np.float64))))
    cos = cosine_similarity(ref_emb, cand_emb)
    return {
        "embedding_max_abs_diff": diff,
        "cosine_similarity": cos,
        "parity_ok": cos >= 0.995,
    }


def register_openvino_ep() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import onnxruntime as ort
    import onnxruntime_ep_openvino as ov

    ep_lib = ov.get_library_path()
    ep_name = ov.get_ep_name()
    ort.register_execution_provider_library("openvino_ep", ep_lib)
    devices: dict[str, Any] = {}
    listing: list[dict[str, Any]] = []
    for d in ort.get_ep_devices():
        if d.ep_name == ep_name:
            md = dict(d.ep_metadata)
            hw = str(md.get("ov_device") or md.get("hardware_device_type") or "").upper()
            entry = {"ep_name": d.ep_name, "metadata": md}
            listing.append(entry)
            if "CPU" in hw and "CPU" not in devices:
                devices["CPU"] = d
            elif "GPU" in hw and "GPU" not in devices:
                devices["GPU"] = d
    return devices, listing


def run_one_model(
    onnx_path: Path,
    backend: str,
    label: str,
    ref_dir: Path,
    *,
    cpu_threads: int = 6,
    dml_device_id: int = 0,
    save_ref: bool = False,
    ov_registered: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = base_name_for(onnx_path)
    precision = "int8" if onnx_path.stem.endswith("-int8") else "fp32"
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    row: dict[str, Any] = {
        "model": onnx_path.name,
        "base": base,
        "kind": "detector" if base in DETECTOR_BASES else "tracker",
        "precision": precision,
        "size_mb": size_mb,
        "backend": label,
    }
    try:
        t_init = time.perf_counter()
        sess, meta = build_session(
            onnx_path,
            backend,
            cpu_threads=cpu_threads,
            dml_device_id=dml_device_id,
            ov_registered=ov_registered,
        )
        init_ms = (time.perf_counter() - t_init) * 1000.0
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        rng = np.random.default_rng(SEED)
        x = rng.standard_normal(shape).astype(np.float32)
        feed = {inp.name: x}
        out_names = [o.name for o in sess.get_outputs()]

        # Warmup (2 runs)
        t_w = time.perf_counter()
        outs = sess.run(None, feed)
        first_ms = (time.perf_counter() - t_w) * 1000.0
        outs = sess.run(None, feed)

        runs = 5 if first_ms > 500.0 else 8
        times: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            outs = sess.run(None, feed)
            times.append((time.perf_counter() - t0) * 1000.0)

        med_ms = float(np.median(times))
        p95_ms = float(np.percentile(times, 95))
        fps = 1000.0 / med_ms if med_ms > 0.0 else 0.0

        ref_path = ref_dir / f"{base}.npz"
        if save_ref:
            ref_dir.mkdir(parents=True, exist_ok=True)
            np.savez(ref_path, **{name: arr for name, arr in zip(out_names, outs)})

        parity: dict[str, Any] = {}
        if ref_path.exists():
            ref_npz = np.load(ref_path)
            ref_map = {k: ref_npz[k] for k in ref_npz.files}
            parity = compute_parity(base, out_names, ref_map, outs)

        row.update(
            {
                "status": "ok",
                "input_name": inp.name,
                "input_shape": shape,
                "init_ms": round(init_ms, 1),
                "first_run_ms": round(first_ms, 1),
                "median_ms": round(med_ms, 2),
                "p95_ms": round(p95_ms, 2),
                "fps": round(fps, 2),
                "runs": runs,
                "meta": meta,
                "parity": parity,
            }
        )
        p_summary = (
            f"iou={parity['mask_binary_iou']:.4f} top10={parity['top10_mask_iou']:.4f}"
            if "mask_binary_iou" in parity
            else f"cos={parity['cosine_similarity']:.6f}"
            if "cosine_similarity" in parity
            else "no-ref"
        )
        print(f"[bench] {label:16s} | {onnx_path.name:38s} | med={med_ms:7.2f} ms ({fps:5.2f} FPS) | p95={p95_ms:7.2f} ms | {p_summary}")
    except Exception as exc:
        row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        print(f"[bench] {label:16s} | {onnx_path.name:38s} | ERROR: {row['error']}")
    return row


def action_bench(
    backend: str,
    models_dir: Path,
    out_json: Path,
    dml_device_id: int | None,
) -> int:
    import onnxruntime as ort

    ref_dir = models_dir / "ref_outputs"
    models = list_models(models_dir)
    rows: list[dict[str, Any]] = []
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "cpu_count": os.cpu_count(),
    }

    if backend == "cpu":
        for threads in (6, 8):
            label = f"cpu-t{threads}"
            for p in models:
                save_ref = threads == 6 and not p.stem.endswith("-int8")
                rows.append(
                    run_one_model(
                        p,
                        "cpu",
                        label,
                        ref_dir,
                        cpu_threads=threads,
                        save_ref=save_ref,
                    )
                )
    elif backend in ("openvino-cpu", "openvino-gpu"):
        ov_devices, ov_listing = register_openvino_ep()
        env["openvino_devices"] = ov_listing
        for p in models:
            rows.append(
                run_one_model(
                    p,
                    backend,
                    backend,
                    ref_dir,
                    ov_registered=ov_devices,
                )
            )
    elif backend == "directml":
        adapters = enum_dxgi_adapters()
        env["dxgi_adapters"] = adapters
        if dml_device_id is not None:
            dev_ids = [dml_device_id]
        else:
            amd_ids = [a["device_id"] for a in adapters if isinstance(a.get("name"), str) and "AMD" in a["name"].upper() and not a.get("software")]
            dev_ids = amd_ids[:1] if amd_ids else [0]
            if not amd_ids and len([a for a in adapters if not a.get("software")]) > 1:
                dev_ids = [a["device_id"] for a in adapters if not a.get("software")][:2]
        for dev_id in dev_ids:
            dev_name = next((a["name"] for a in adapters if a.get("device_id") == dev_id), f"dev{dev_id}")
            label = f"dml-dev{dev_id}"
            env[f"directml_{label}_name"] = dev_name
            print(f"[bench] DirectML {label} -> {dev_name}")
            for p in models:
                rows.append(
                    run_one_model(
                        p,
                        "directml",
                        label,
                        ref_dir,
                        dml_device_id=dev_id,
                    )
                )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"backend": backend, "env": env, "results": rows}, indent=2), encoding="utf-8")
    return 0


def _fmt_parity(row: dict[str, Any]) -> str:
    p = row.get("parity") or {}
    if row["kind"] == "detector" and "mask_binary_iou" in p:
        return f"IoU {p['mask_binary_iou']:.4f} / Top10 {p['top10_mask_iou']:.4f}"
    if row["kind"] == "tracker" and "cosine_similarity" in p:
        return f"cos {p['cosine_similarity']:.6f}"
    return "n/a"


def _build_svg_chart(rows: list[dict[str, Any]], title: str) -> str:
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        return "<p class='muted'>No passing runs for this chart.</p>"
    ok_rows = sorted(ok_rows, key=lambda r: r["median_ms"])
    max_ms = max(max(r["median_ms"] for r in ok_rows), TARGET_FRAME0_MS * 1.15)
    bar_h = 22
    gap = 8
    pad_left = 365
    pad_right = 145
    pad_top = 42
    pad_bot = 28
    width = 960
    plot_w = width - pad_left - pad_right
    height = pad_top + len(ok_rows) * (bar_h + gap) + pad_bot
    target_x = pad_left + (TARGET_FRAME0_MS / max_ms) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{html.escape(title)}">',
        f'<text x="8" y="18" class="svg-title">{html.escape(title)}</text>',
        f'<line x1="{target_x:.1f}" y1="{pad_top - 4}" x2="{target_x:.1f}" y2="{height - pad_bot + 4}" stroke="var(--gw-warn)" stroke-width="2" stroke-dasharray="5,4" />',
        f'<text x="{target_x + 4:.1f}" y="{pad_top - 10}" class="svg-note">150 ms budget</text>',
    ]
    for i, r in enumerate(ok_rows):
        y = pad_top + i * (bar_h + gap)
        bw = max(2.0, (r["median_ms"] / max_ms) * plot_w)
        p_ok = (r.get("parity") or {}).get("parity_ok", False)
        if r["median_ms"] <= TARGET_FRAME0_MS and p_ok:
            fill = "var(--gw-success)"
        elif r["median_ms"] <= TARGET_FRAME0_MS:
            fill = "var(--gw-warn)"
        else:
            fill = "var(--gw-accent)"
        label = f"{r['backend']} | {r['model']}"
        parts.append(
            f'<text x="{pad_left - 10}" y="{y + 15}" text-anchor="end" class="svg-label">{html.escape(label)}</text>'
            f'<rect x="{pad_left}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{fill}" />'
            f'<text x="{pad_left + bw + 6:.1f}" y="{y + 15}" class="svg-val">{r["median_ms"]:.1f} ms ({r["fps"]:.1f} FPS)</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def action_report(inputs: list[Path], quant_json: Path | None, out_json: Path, out_html: Path) -> int:
    merged_rows: list[dict[str, Any]] = []
    envs: dict[str, Any] = {}
    for inp in inputs:
        if not inp.exists():
            print(f"[report] SKIP missing {inp}")
            continue
        blob = json.loads(inp.read_text(encoding="utf-8"))
        envs[blob.get("backend", inp.stem)] = blob.get("env", {})
        merged_rows.extend(blob.get("results", []))

    quant_info = json.loads(quant_json.read_text(encoding="utf-8")) if quant_json and quant_json.exists() else {}

    detectors = [r for r in merged_rows if r.get("kind") == "detector" and r.get("status") == "ok"]
    trackers = [r for r in merged_rows if r.get("kind") == "tracker" and r.get("status") == "ok"]

    # Combined detector + tracker pipelines on matching backends + best overall hybrid
    same_backend_combos: list[dict[str, Any]] = []
    for d in detectors:
        for t in trackers:
            if d["backend"] == t["backend"]:
                total_ms = round(d["median_ms"] + t["median_ms"], 2)
                parity_ok = bool((d.get("parity") or {}).get("parity_ok")) and bool((t.get("parity") or {}).get("parity_ok"))
                same_backend_combos.append(
                    {
                        "backend": d["backend"],
                        "detector": d["model"],
                        "tracker": t["model"],
                        "detector_ms": d["median_ms"],
                        "tracker_ms": t["median_ms"],
                        "total_ms": total_ms,
                        "total_fps": round(1000.0 / total_ms, 2) if total_ms > 0 else 0.0,
                        "meets_150ms": total_ms <= TARGET_FRAME0_MS,
                        "parity_ok": parity_ok,
                    }
                )
    same_backend_combos.sort(key=lambda c: c["total_ms"])

    best_det = min((d for d in detectors if (d.get("parity") or {}).get("parity_ok")), key=lambda r: r["median_ms"], default=None)
    best_trk = min((t for t in trackers if (t.get("parity") or {}).get("parity_ok")), key=lambda r: r["median_ms"], default=None)
    best_det_any = min(detectors, key=lambda r: r["median_ms"], default=None)
    best_trk_any = min(trackers, key=lambda r: r["median_ms"], default=None)
    best_combo = same_backend_combos[0] if same_backend_combos else None

    summary = {
        "schema_version": 1,
        "target_frame0_ms": TARGET_FRAME0_MS,
        "environments": envs,
        "quantization": quant_info.get("results", []),
        "best_detector_parity_ok": best_det,
        "best_tracker_parity_ok": best_trk,
        "best_detector_any": best_det_any,
        "best_tracker_any": best_trk_any,
        "top_same_backend_combos": same_backend_combos[:12],
        "results": merged_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def card(title: str, val: str, sub: str) -> str:
        return f"<div class='card'><div class='card-k'>{html.escape(title)}</div><div class='card-v'>{html.escape(val)}</div><div class='card-s'>{html.escape(sub)}</div></div>"

    det_val = f"{best_det['median_ms']:.1f} ms" if best_det else (f"{best_det_any['median_ms']:.1f} ms*" if best_det_any else "n/a")
    det_sub = f"{best_det['model']} ({best_det['backend']})" if best_det else (f"{best_det_any['model']} ({best_det_any['backend']}, parity fail)" if best_det_any else "no ok run")
    trk_val = f"{best_trk['median_ms']:.1f} ms" if best_trk else (f"{best_trk_any['median_ms']:.1f} ms*" if best_trk_any else "n/a")
    trk_sub = f"{best_trk['model']} ({best_trk['backend']})" if best_trk else (f"{best_trk_any['model']} ({best_trk_any['backend']}, parity fail)" if best_trk_any else "no ok run")
    hyb_ms = (best_det["median_ms"] + best_trk["median_ms"]) if (best_det and best_trk) else None
    hyb_val = f"{hyb_ms:.1f} ms" if hyb_ms is not None else "n/a"
    hyb_sub = "best parity-ok detector + tracker" if hyb_ms is not None else "incomplete"
    same_val = f"{best_combo['total_ms']:.1f} ms" if best_combo else "n/a"
    same_sub = f"{best_combo['backend']} ({best_combo['detector']} + tracker)" if best_combo else "none"

    rows_html = []
    for r in sorted(merged_rows, key=lambda x: (x.get("kind", ""), x.get("status") != "ok", x.get("median_ms", 1e9))):
        status = r.get("status", "error")
        if status == "ok":
            p_ok = bool((r.get("parity") or {}).get("parity_ok"))
            budget = r["median_ms"] <= TARGET_FRAME0_MS
            badge_cls = "ok" if (p_ok and budget) else "warn"
            badge_txt = "PASS <=150ms" if (p_ok and budget) else ("PARITY OK" if p_ok else "PARITY CHECK")
            rows_html.append(
                f"<tr>"
                f"<td class='mono'>{html.escape(r['backend'])}</td>"
                f"<td class='mono'>{html.escape(r['model'])}</td>"
                f"<td>{html.escape(r['precision'].upper())}</td>"
                f"<td class='num mono'>{r['size_mb']:.1f} MB</td>"
                f"<td class='num mono'>{r['median_ms']:.2f} ms</td>"
                f"<td class='num mono'>{r['p95_ms']:.2f} ms</td>"
                f"<td class='num mono'>{r['fps']:.2f}</td>"
                f"<td class='mono'>{html.escape(_fmt_parity(r))}</td>"
                f"<td><span class='badge {badge_cls}'>{badge_txt}</span></td>"
                f"</tr>"
            )
        else:
            rows_html.append(
                f"<tr>"
                f"<td class='mono'>{html.escape(r['backend'])}</td>"
                f"<td class='mono'>{html.escape(r['model'])}</td>"
                f"<td>{html.escape(r['precision'].upper())}</td>"
                f"<td class='num mono'>{r['size_mb']:.1f} MB</td>"
                f"<td colspan='4' class='err-msg mono'>{html.escape(r.get('error', 'error'))[:160]}</td>"
                f"<td><span class='badge err'>ERROR</span></td>"
                f"</tr>"
            )

    combo_html = []
    for c in same_backend_combos[:10]:
        cls = "ok" if (c["meets_150ms"] and c["parity_ok"]) else ("warn" if c["parity_ok"] else "err")
        lbl = "<=150ms & PARITY" if (c["meets_150ms"] and c["parity_ok"]) else ("PARITY OK" if c["parity_ok"] else "CHECK PARITY")
        combo_html.append(
            f"<tr>"
            f"<td class='mono'>{html.escape(c['backend'])}</td>"
            f"<td class='mono'>{html.escape(c['detector'])}</td>"
            f"<td class='num mono'>{c['detector_ms']:.1f} ms</td>"
            f"<td class='num mono'>{c['tracker_ms']:.1f} ms</td>"
            f"<td class='num mono'><b>{c['total_ms']:.1f} ms</b></td>"
            f"<td class='num mono'>{c['total_fps']:.1f}</td>"
            f"<td><span class='badge {cls}'>{lbl}</span></td>"
            f"</tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GazeWard Unit 1.5 — Local EP &amp; INT8 Benchmark</title>
<style>
  :root {{
    --gw-bg: #F6F7F9; --gw-surface: #FFFFFF; --gw-surface-alt: #EDF0F4;
    --gw-text: #11161D; --gw-text-muted: #5A6573; --gw-accent: #1D6F63;
    --gw-border: #D8DFE8; --gw-error: #C93B3B; --gw-warn: #B87514; --gw-success: #1E824C;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --gw-bg: #121417; --gw-surface: #1B1F24; --gw-surface-alt: #232931;
      --gw-text: #EEF2F6; --gw-text-muted: #94A0B0; --gw-accent: #35B09D;
      --gw-border: #2E3640; --gw-error: #F06464; --gw-warn: #E3A43B; --gw-success: #3CC47A;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Segoe UI Variable", "Segoe UI", system-ui, sans-serif; background: var(--gw-bg); color: var(--gw-text); font-size: 14px; line-height: 1.45; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 24px 20px 48px; }}
  h1 {{ font-size: 20px; font-weight: 600; margin: 0 0 4px; }}
  h2 {{ font-size: 15px; font-weight: 600; margin: 24px 0 10px; }}
  .sub {{ color: var(--gw-text-muted); font-size: 12px; margin-bottom: 18px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: var(--gw-surface); border: 1px solid var(--gw-border); border-radius: 10px; padding: 14px 16px; }}
  .card-k {{ color: var(--gw-text-muted); font-size: 12px; margin-bottom: 4px; }}
  .card-v {{ font-family: "Cascadia Mono", Consolas, monospace; font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .card-s {{ color: var(--gw-text-muted); font-size: 12px; margin-top: 4px; word-break: break-word; }}
  .panel {{ background: var(--gw-surface); border: 1px solid var(--gw-border); border-radius: 10px; padding: 16px; margin-bottom: 16px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--gw-border); vertical-align: middle; }}
  th {{ color: var(--gw-text-muted); font-weight: 600; background: var(--gw-surface-alt); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .mono {{ font-family: "Cascadia Mono", Consolas, monospace; font-size: 12px; font-variant-numeric: tabular-nums; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge.ok {{ background: rgba(30,130,76,0.16); color: var(--gw-success); }}
  .badge.warn {{ background: rgba(184,117,20,0.16); color: var(--gw-warn); }}
  .badge.err {{ background: rgba(201,59,59,0.16); color: var(--gw-error); }}
  .err-msg {{ color: var(--gw-error); max-width: 360px; overflow-wrap: anywhere; }}
  .svg-title {{ fill: var(--gw-text); font-size: 13px; font-weight: 600; }}
  .svg-label {{ fill: var(--gw-text); font-family: "Cascadia Mono", Consolas, monospace; font-size: 11px; }}
  .svg-val {{ fill: var(--gw-text-muted); font-family: "Cascadia Mono", Consolas, monospace; font-size: 11px; }}
  .svg-note {{ fill: var(--gw-warn); font-size: 11px; font-weight: 600; }}
  .muted {{ color: var(--gw-text-muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>GazeWard Unit 1.5 — Local EP &amp; INT8 Speed Gate</h1>
  <div class="sub">Hardware: Intel Core i5-10400 / Intel UHD Graphics 630 / AMD Radeon RX 5500 XT 4 GB &middot; Target frame-0 budget: &le; 150 ms &middot; Parity ref: ORT CPU FP32 (threads=6)</div>

  <div class="cards">
    {card("Best Detector (parity ok)", det_val, det_sub)}
    {card("Best Tracker (parity ok)", trk_val, trk_sub)}
    {card("Best Combined (hybrid)", hyb_val, hyb_sub)}
    {card("Best Same-Backend Total", same_val, same_sub)}
  </div>

  <div class="panel">
    {_build_svg_chart(detectors, "Detector Latency (median ms, lower is faster)")}
  </div>
  <div class="panel">
    {_build_svg_chart(trackers, "Tracker Latency (median ms, lower is faster)")}
  </div>

  <h2>Combined Detector + Tracker (Same Backend, Top 10)</h2>
  <div class="panel">
    <table>
      <thead><tr><th>Backend</th><th>Detector</th><th class="num">Det ms</th><th class="num">Trk ms</th><th class="num">Total ms</th><th class="num">FPS</th><th>Gate</th></tr></thead>
      <tbody>{"".join(combo_html) if combo_html else "<tr><td colspan='7' class='muted'>No same-backend pairs available.</td></tr>"}</tbody>
    </table>
  </div>

  <h2>All Model &amp; Backend Measurements</h2>
  <div class="panel">
    <table>
      <thead><tr><th>Backend</th><th>Model</th><th>Prec</th><th class="num">Size</th><th class="num">Med ms</th><th class="num">P95 ms</th><th class="num">FPS</th><th>Parity vs CPU FP32</th><th>Status</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    print(f"[report] wrote {out_json} and {out_html}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unit 1.5 local ONNX quantization & EP benchmark")
    p.add_argument("--action", choices=["quantize", "bench", "report"], required=True)
    p.add_argument("--backend", choices=["cpu", "openvino-cpu", "openvino-gpu", "directml"])
    p.add_argument("--dml-device-id", type=int, default=None)
    p.add_argument("--models-dir", type=Path, default=Path(r"I:\Development\GazeWard\data\day1_out"))
    p.add_argument("--quant-json", type=Path, default=None)
    p.add_argument("--inputs", nargs="*", type=Path, default=[])
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-html", type=Path, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.action == "quantize":
        return action_quantize(args.models_dir, args.out_json)
    if args.action == "bench":
        if not args.backend:
            raise SystemExit("--backend is required for --action bench")
        return action_bench(args.backend, args.models_dir, args.out_json, args.dml_device_id)
    if args.action == "report":
        if not args.out_html:
            raise SystemExit("--out-html is required for --action report")
        return action_report(args.inputs, args.quant_json, args.out_json, args.out_html)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
