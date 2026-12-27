# GazeWard

## Overview

GazeWard is a local, offline-first real-time visual modesty filter for Windows 11 built around a custom distilled computer-vision model family called **WardDet** (~45M to 65M parameters). It runs a single native **Blood** (`anomalyco/blood`) inference daemon and dual-mode desktop app that serves two thin clients: a browser extension with frame-0 pre-blur for scrolling feeds and web video, and a native Win32/Direct2D click-through overlay for desktop media players and secondary apps. GazeWard solves the missed female detections, frame-0 unblurred flashes, flicker, and multi-tab memory drag seen in existing browser-only filters.

## Project type and target platforms

- Type. Local hybrid desktop daemon + dual-mode GUI app (`desktop/`), local C11 FFI shims (`ffi/`), thin MV3 browser extension (`extension/`), and Colab distillation/training pipeline (`ml/`).
- Target platforms. Windows 11 x86-64 (Intel Core i5-10400, 16 GB RAM, AMD Radeon RX 5500 XT 4 GB VRAM) and Chromium/Firefox modern browsers (Edge primary).
- Distribution. Personal local build only in v1 (no installer, MSIX signing, Store listing, or auto-updater).

## Goals

1. Train and export **WardDet** (~45M to 65M `RF-DETR-Seg` + `DINOv3 ConvNeXt-T` tracker head) distilled from `SAM 3.1` and `Qwen3.5-27B` within a 400-CU two-wave Colab budget (Wave 1: 200 CU across Dec 24, 2026 to Jan 1, 2027; Wave 2: 200 CU across ~15 active days in January 2027).
2. Eliminate unblurred frame-0 flashes on web images and `<video>` elements via fail-closed CSS pre-blur (up to ~150 ms hold) backed by a shared localhost inference daemon.
3. Cover both web browsers and desktop media players (VLC, MPC-HC, Telegram, alternate browsers) through one loaded ONNX model in RAM without choking a 4 GB RX 5500 XT.
4. Provide a clean Normal mode for daily use alongside a one-click Diagnostics mode for latency telemetry, CPU vs DirectML testing, and one-click missed-frame collection feeding Wave 2 retraining.

## Core user flow

1. User launches the native GazeWard Blood desktop app on Windows 11, which loads `WardDet` once via `ffi/ort_shim` and starts the local WebSocket server on `127.0.0.1`.
2. In the compact Normal view, the user confirms the active status dot, selects **Strict** or **Standard** mode, and toggles browser filtering or allow-listed desktop windows.
3. While browsing in Edge, the MV3 extension holds unverified `<img>` and `<video>` elements under a fail-closed CSS cover (up to ~150 ms), streams frames over `127.0.0.1`, and renders DOM-locked soft Gaussian blur masks with persistent track IDs. If the daemon is unreachable, media stays behind a dimmed placeholder with a one-click manual reveal.
4. When the user focuses an allow-listed desktop app (such as VLC or MPC-HC), the Blood controller activates `ffi/win32_overlay`, captures frames via DXGI Desktop Duplication, runs `WardDet` + tracker, and draws soft Gaussian blur masks on a `WDA_EXCLUDEFROMCAPTURE` click-through Direct2D overlay.
5. If a frame slips through or over-blurs, the user clicks **Flag Miss** (from the extension popup or desktop app) to save the cropped sample and metadata into the local review queue for Wave 2 hard-negative retraining.

## Features

### Detection and tracking (`WardDet`)

- Two user-selectable policy modes: **Strict** (blur all real and stylized/anime female subjects) and **Standard** (blur female subjects with uncovered hair/head, bare arms/legs, or tight/revealing clothing; keep modest/hijab/loose-covered attire unblurred).
- Segmentation + persistent ID tracking (`RF-DETR-Seg` + `DINOv3 ConvNeXt-T`) with temporal hysteresis to prevent frame-to-frame mask flicker during video playback.
- Coverage across global and South Asian attire, side profiles, dark scenes, mirrors, YouTube hover previews, and stylized/anime art, while minimizing false positives on long-haired men.

### Desktop daemon and dual-mode UI (`desktop/` + `ffi/`)

- Native Blood (`pkg/ui` over D3D12) desktop app defaulting to a minimal Normal view (status dot, Strict/Standard switch, Pause hotkey, Flag Miss button).
- One-click Diagnostics drawer/tab showing live FPS, per-stage inference latency, CPU/OpenVINO vs DirectML execution-provider toggle, per-site and per-EXE rule manager, and a local missed-frame review queue.
- Native Win32/Direct2D click-through overlay via `ffi/win32_overlay` using DXGI Desktop Duplication and `WDA_EXCLUDEFROMCAPTURE` for non-browser apps without triggering the Windows Graphics Capture yellow border.

### Thin browser extension (`extension/`)

- Fail-closed CSS pre-blur holding frame 0 up to ~150 ms before first daemon verdict, with dimmed placeholder and one-click reveal when offline.
- DOM-attached soft Gaussian blur overlays that stay scroll-locked on dense feeds and work on DRM streaming tabs where OS screen capture reads black rectangles.
- Minimal vanilla TypeScript + Bun popup with status indicator, Strict/Standard toggle, pause toggle, per-site allow/block toggle, and Flag Miss button.

## Scope

### In scope (v1)

- Single monorepo containing `ml/`, `desktop/`, `ffi/`, `extension/`, `models/` (gitignored weights), `context/`, `AGENTS.md`, and `SETUP.md`.
- Wave 1 Colab distillation pipeline (`SAM 3.1` + `Qwen3.5-27B` pseudo-labeling, `WardDet` training, Day-1 ONNX export and CPU parity gate).
- Blood desktop daemon, localhost WebSocket server, JSON config in repo-local `data/config.json` (overridable via `GAZEWARD_DATA_DIR`), local missed-frame queue, and dual-mode `pkg/ui` app.
- Thin local C11 FFI shims (`ffi/ort_shim` and `ffi/win32_overlay`).
- Thin MV3 browser extension (Edge primary, Chromium/Firefox compatible transport).
- Wave 2 hard-negative mining and `WardDet` v2.1 retraining from real missed-frame captures.

### Out of scope

- Go, Wails v3, WebView2, or Electron runtimes.
- Public installers, MSIX signing, Microsoft Store packaging, or auto-updaters.
- Cloud inference, telemetry, user accounts, or remote analytics.
- OCR pipelines, audio filtering, or Android/mobile builds.
- React or Tailwind inside the browser extension popup.

## Constraints and assumptions

- Runs 100% locally on Windows 11 with Intel Core i5-10400, 16 GB RAM, and AMD Radeon RX 5500 XT (4 GB VRAM).
- Default execution provider is ONNX Runtime CPU / OpenVINO; DirectML is gated behind Diagnostics and enabled only after verified IoU parity against CPU.
- Blood (`anomalyco/blood`) is pre-alpha with experimental Windows x86-64 support; this project tracks latest releases via `blood update` and accepts occasional syntax or stdlib migrations.
- DXGI Desktop Duplication avoids the yellow capture border without MSIX signing, but captures overlapping windows on the same monitor rather than unoccluded per-window surfaces.
- Teacher model licenses (`SAM 3.1` custom license) must be checked before any commercial redistribution; v1 is strictly personal use.

## Success criteria

1. `WardDet` exports cleanly to FP16/INT8 `.onnx` under 65M parameters and passes PyTorch-to-ONNX Runtime CPU parity (`max_abs_diff < 1e-3` on smoke test and verified mAP/IoU on held-out video clips).
2. Browser extension prevents visible frame-0 unblurred flashes on YouTube feeds and thumbnails, maintains scroll-locked Gaussian blur, and degrades gracefully to a dimmed placeholder with one-click reveal when the daemon stops.
3. Native Win32 overlay activates on VLC and MPC-HC without recursive blur feedback (`WDA_EXCLUDEFROMCAPTURE`), without a yellow capture border, and without crashing the Blood daemon.
4. Normal view stays minimal for everyday use while Diagnostics displays live FPS/latency and successfully writes flagged frames to the local review queue for Wave 2 retraining.
