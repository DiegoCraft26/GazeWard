# Architecture context

## Stack

| Layer | Technology and version | Role |
| --- | --- | --- |
| Desktop core & UI | Blood (`anomalyco/blood`, tracking latest via `blood update`) + `pkg/ui` (D3D12) | Single native binary owning daemon, tracker, localhost WebSocket server, config, and dual-mode GUI |
| Native FFI shims | C11 (`w64devkit` GCC or Clang on Windows 11) linked via Blood `allow_ffi: true` | Thin C bridges for ONNX Runtime C API (`ffi/ort_shim`) and Win32/DXGI/Direct2D overlay (`ffi/win32_overlay`) |
| Inference runtime | ONNX Runtime C API (CPU / OpenVINO default; DirectML optional diagnostic toggle) | Local execution of `WardDet` `.onnx` weights on i5-10400 / RX 5500 XT |
| Browser client | Vanilla TypeScript + Bun (bundling) + WebExtension MV3 | Fail-closed CSS pre-blur, DOM frame extraction, Gaussian mask rendering, minimal popup |
| ML training & export | Python 3.11+, PyTorch, `rfdetr`, `timm`, `onnxruntime` (Google Colab Wave 1 & Wave 2) | `SAM 3.1` + `Qwen3.5-27B` pseudo-labeling, `WardDet` distillation, ONNX export & parity benchmarks |
| Data / storage | Local JSON (`data/config.json`, override via `GAZEWARD_DATA_DIR`) + local filesystem queue | Settings, per-site/EXE rules, local auth token, and flagged missed-frame captures |
| Testing | `blood test` (with `provide` effect mocking, property tests), `bun test`, `pytest` | Deterministic unit, contract, and ONNX parity verification |

## System boundaries

Map top-level directories to single, clear responsibilities:

- `ml/` owns Colab notebooks, dataset preparation, `SAM 3.1` + `Qwen3.5-27B` pseudo-labeling scripts, `WardDet` training/tracking loops, and ONNX export + parity checks. Never imports desktop or browser code.
- `models/` owns local `.onnx` weight files and `manifest.json` metadata (label map, input shape, normalization constants, opset version). Weight binaries are gitignored; only `manifest.json` schema and checksums are tracked.
- `ffi/ort_shim/` owns the minimal C11 wrapper around the ONNX Runtime C API (session lifecycle, CPU/OpenVINO/DirectML provider selection, tensor input/output marshaling). Contains zero business logic or tracking state.
- `ffi/win32_overlay/` owns the minimal C11 wrapper around DXGI Desktop Duplication, Win32 foreground window polling, layered click-through window creation (`WS_EX_LAYERED`, `WS_EX_TRANSPARENT`, `WS_EX_TOPMOST`), `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`, and Direct2D Gaussian blur drawing. Contains zero inference or policy logic.
- `desktop/` owns the Blood application: core policy engine (`Strict` vs `Standard`), persistent ID tracker + hysteresis state, localhost WebSocket server (`127.0.0.1`), JSON config store, missed-frame review queue, and dual-mode `pkg/ui` (Normal view + Diagnostics drawer/tab).
- `extension/` owns the thin MV3 browser extension (content script for CSS pre-blur + DOM mask lock, background service worker for WebSocket transport, minimal vanilla TypeScript popup). Contains zero ML inference weights.
- `context/` owns all project specifications, architecture invariants, UI tokens, standards, workflow rules, and progress logs.

## Data flow

### Browser path (Client 1)

1. Content script intercepts newly inserted `<img>` and `<video>` elements via `MutationObserver` and applies a fail-closed CSS pre-blur cover immediately (holding frame 0 up to ~150 ms).
2. Extension captures a resized RGB/JPEG/WebP frame (tagged with tab ID, element ID, timestamp, and page domain) and sends it over `ws://127.0.0.1:<port>` with an explicit `Origin` header and local shared token.
3. Blood daemon validates token and domain rule, runs `WardDet` via `ffi/ort_shim`, updates the per-stream tracker + hysteresis filter, and applies `Strict` or `Standard` policy rules.
4. Daemon returns normalized mask boxes/polygons, track IDs, and latency metadata over WebSocket.
5. Content script removes the temporary pre-blur cover and renders DOM-locked soft Gaussian blur regions. If the daemon is unreachable or times out past ~150 ms, the element stays under a dimmed placeholder with a one-click manual reveal button.

### Desktop overlay path (Client 2)

1. Blood daemon polls the active foreground EXE/window handle via `ffi/win32_overlay`.
2. When an allow-listed app (for example `vlc.exe` or `mpc-hc64.exe`) is active and overlay mode is enabled, `ffi/win32_overlay` acquires frames via DXGI Desktop Duplication at a capped target cadence (configurable in Diagnostics).
3. Blood daemon runs the shared `WardDet` ONNX session and persistent tracker on the captured frame.
4. Blood passes target rectangles/masks back to `ffi/win32_overlay`, which composites soft Gaussian blur into the `WDA_EXCLUDEFROMCAPTURE` Direct2D overlay window aligned to the target window bounds.

### Missed-frame feedback loop (Wave 2 mining)

1. User clicks **Flag Miss** in either the extension popup or the Blood Normal view.
2. Daemon snapshots the latest offending frame crop (with current mode, model version, and raw detector outputs) into `data/review_queue/`.
3. User inspects, keeps, or deletes items inside the Diagnostics review queue before exporting curated hard negatives to Google Drive for Wave 2 Colab retraining.

## Storage and persistence

Status: Active

All runtime state lives inside the gitignored repo-local `data/` directory (keeping `C:` free of project data and weights). Setting the `GAZEWARD_DATA_DIR` environment variable overrides the root directory.

- `data/config.json` holds user settings (active mode `strict` or `standard`, pause hotkey, per-site rules, allow-listed EXEs, WebSocket port, execution provider preference, blur radius, timeout ms). Written atomically via temp file + rename.
- `data/token` (or field inside `config.json` with user-only NTFS permissions) holds the local shared WebSocket token copied once into the extension options.
- `data/models/` (or repo `models/`) holds local `.onnx` files and `manifest.json`.
- `data/review_queue/` holds flagged JPEG/PNG crops and JSON sidecars for Wave 2 retraining, capped by a configurable disk limit and clearable in one click from Diagnostics.

## Auth, permissions, and security

Status: Active (local boundary only)

- Local transport boundary. WebSocket binds strictly to `127.0.0.1` (never `0.0.0.0`), verifies allowed extension `Origin` headers, and requires a shared local bearer/query token on handshake so arbitrary web pages cannot connect to the daemon.
- Blood stdlib usage. Use `std.SecureMap` for any map keyed by untrusted strings (domains, headers, extension IDs) to prevent hash-flood DoS. Note that Blood's pre-alpha crypto/TLS packages are unaudited, which is acceptable only because traffic stays strictly on local loopback `127.0.0.1` and handles no external secrets or accounts.
- FFI privilege scope. Only local first-party packages under `ffi/` and Blood's `ui.app` may carry `allow_ffi: true` on their `Dep` line. Third-party downloaded Blood packages must never receive `allow_ffi: true`.
- Privacy. Zero frames, URLs, or telemetry ever leave the machine automatically. Flagged review-queue items are strictly opt-in via manual button click.

## External integrations

Status: Active

- **ONNX Runtime C API (`onnxruntime.dll`).** Loaded via `ffi/ort_shim`. Default provider is CPU / OpenVINO; if DirectML fails initialization or parity checks, fail fast to CPU and surface a clear warning in Diagnostics.
- **Win32 / DXGI Desktop Duplication / Direct2D.** Accessed via `ffi/win32_overlay`. On `DXGI_ERROR_ACCESS_LOST` (display mode change, UAC prompt, lock screen), release and recreate the duplication surface with bounded backoff rather than crashing the daemon.
- **Google Colab + Google Drive (offline ML pipeline).** Used strictly in `ml/` to run `SAM 3.1` + `Qwen3.5-27B` pseudo-labeling and `WardDet` training, exporting static `.onnx` + `manifest.json` artifacts.

## Invariants

1. **Single loaded model.** Only the Blood desktop daemon loads `WardDet` weights into memory. The browser extension and overlay shim never instantiate separate inference engines.
2. **No recursive capture feedback.** Any Win32 overlay window created by `ffi/win32_overlay` must set `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` before becoming visible.
3. **Fail-closed frame-0 guard.** The browser extension never reveals unverified media before either receiving a daemon verdict or crossing the fail-closed placeholder timeout with explicit user reveal.
4. **Core logic stays pure and testable.** Policy decisions (`Strict` vs `Standard`), tracker hysteresis, and rule matching in `desktop/` have zero dependency on `pkg/ui` or raw Win32 handles, using Blood `needs` / `provide` effects so unit and property tests run deterministically.
5. **Model contract parity.** Every exported `WardDet` `.onnx` file must ship with a matching `manifest.json` (input dimensions, normalization, label IDs, opset) and pass PyTorch-vs-ORT CPU parity (`max_abs_diff < 1e-3` on smoke test) before replacing an active model.
6. **Inference never blocks UI.** Frame inference and DXGI capture run off the `pkg/ui` render loop using Blood structured concurrency so the tray/UI remains responsive under load.
