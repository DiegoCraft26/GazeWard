# GazeWard

Local, offline-first real-time visual modesty filter for Windows 11. Runs one native **Blood** (`anomalyco/blood` `v0.0.22`) desktop binary with **WardDet v1.0.0** (`61.22M` combined params: `RFDETRSegSmall` `384x384` + `convnext_tiny.dinov3_lvd1689m` L2-norm tracker `256x256`) serving both:

- A thin **MV3 browser extension** (`extension/dist/`) with `document_start` fail-closed CSS pre-blur, `object-fit`-projected Shadow DOM Gaussian masks, minimal popup, and `Flag Miss` capture.
- A **Win32 multi-monitor DXGI Desktop Duplication overlay** (`ffi/win32_overlay/`) locked behind `WDA_EXCLUDEFROMCAPTURE` (zero recursive capture feedback, zero yellow capture border).

## Repository layout

| Path | Responsibility |
| --- | --- |
| `desktop/` | Blood core daemon (policy, IoU tracker, atomic JSON config, RFC 6455 loopback WS server) and dual-mode `pkg/ui` (`Normal` + `Diagnostics`) |
| `ffi/ort_shim/` | C11 dynamic-loading ONNX Runtime shim (DirectML RX 5500 XT + CPU ABI fallback) |
| `ffi/win32_overlay/` | C11 multi-monitor DXGI Desktop Duplication, foreground polling, and `WDA_EXCLUDEFROMCAPTURE` layered blur overlay |
| `extension/` | Vanilla TypeScript + Bun MV3 browser extension |
| `ml/` | Colab pseudo-labeling, `WardDet` training/export, local parity eval, and Wave 2 mining scripts |
| `models/` | Tracked `manifest.json` / `tracker_manifest.json` metadata and schema (weights live in gitignored `data/models/`) |
| `scripts/` | Local PowerShell launcher (`launch-gazeward.ps1`) |
| `context/` | Specifications, architecture invariants, UI tokens, standards, and progress tracker |

## Quick start (Windows 11)

1. Launch the native desktop app + loopback WebSocket daemon:
   ```powershell
   .\scripts\launch-gazeward.ps1
   ```
   Useful switches: `-Diagnostics` (open straight into Diagnostics), `-Headless` (daemon only), `-Port 17845`, `-Rebuild`.
2. Open `edge://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension\dist\`.
3. Open the GazeWard popup, expand **Connection**, paste the contents of `data\token`, and click **Save & Connect**.

All runtime data, models, portable toolchains (`LLVM 22.1.0` + `xwin 0.10.0`), and flagged captures stay in gitignored `data/` (override with `GAZEWARD_DATA_DIR`).

## Wave 2 hard-negative retraining

Collect flagged `miss_*` samples from `data/review_queue/` and generate a curated Wave 2 training manifest (without mutating Unit 2 splits or held-out `test/`):

```powershell
data\venvs\ort-openvino\Scripts\python.exe ml\scripts\unit7_wave2_mine.py `
  --queue-dir data\review_queue `
  --out-dir data\wave2_export `
  --fix-train-coco data\unit2_dataset\rfdetr_coco\train\_annotations.coco.json
```

Upload `data\wave2_export\` to Colab and re-run `ml\scripts\unit3_train_warddet.py`.

## Verification commands

```powershell
# Blood + C11 shims + native pkg/ui
. .\data\toolchains\activate.ps1
blood check --all-errors
blood test
.\data\bin\gazeward-daemon.exe --self-test --data-dir data --model-dir data\models --dll-dir data\runtime\directml

# Browser extension
cd extension
bun run typecheck
bun run lint
bun test
bun run build

# ML tests
.\data\venvs\ort-openvino\Scripts\python.exe -m pytest ml\tests\ -q
```
