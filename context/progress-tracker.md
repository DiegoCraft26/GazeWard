# Progress tracker

Update this file after every meaningful implementation change with the current date and time.

## Project status

- Status: In progress
- Last updated: 2026-12-24 15:46

Valid statuses are `Template (uninitialized)`, `Initialized, awaiting approval`, `In progress`, `Paused`, and `Complete`.

## Current phase

- Unit 1 local Windows setup complete (except native Blood executable linking, which needs Clang/LLVM + MSVC Build Tools + Windows SDK); ready for Colab Day-1 ONNX parity gate and Unit 2.

## Current goal

- Run Colab Day-1 `RF-DETR-Seg` / `DINOv3 ConvNeXt-T` ONNX export & ORT CPU parity gate, and decide where to install LLVM Clang + VS Build Tools before Unit 4 native linking.

## Completed

- Completed project discovery and architecture lock-in for **GazeWard** (model family **WardDet**).
- Populated `AGENTS.md`, all six `context/` specification files, and `SETUP.md`.
- Created Colab master planning notebook (`Colab_Master_Plans_and_PordaGuard_v2.ipynb`) in Google Drive.
- **2026-12-24 | Unit 1 local Windows setup:**
  - Initialized Git repository on branch `main` with `.gitignore` and `.gitattributes`.
  - Updated `context/` specs to store runtime data in repo-local gitignored `data/` (`GAZEWARD_DATA_DIR` override) instead of `%APPDATA%\GazeWard\`.
  - Installed **Blood `v0.0.22`** (`#bf91a928`, SHA-256 verified) to `%LOCALAPPDATA%\Programs\blood` (207.6 MB) and added `bin` to User `PATH`.
  - Installed **`w64devkit v2.12.1`** (`gcc.exe (GCC) 16.2.0`) to `C:\w64devkit` (727.4 MB) and added `bin` to User `PATH`.
  - Unpacked **ONNX Runtime `v1.32.0`** CPU x64 C SDK into gitignored `ffi/ort_shim/vendor/` (485.7 MB).
  - Scaffolded `ml/` (`requirements.txt`, `README.md`), `models/` (`manifest.schema.json`, `README.md`), `ffi/` (`ort_shim/`, `win32_overlay/`, `hello_shim/`), `extension/` (`package.json`, strict `tsconfig.json`, MV3 `manifest.json`), local `data/` subdirs, root `workspace.blood`, and `desktop/` (`blood new`).
  - Verified `gcc -std=c11 -Wall -Wextra -Werror -c ffi/hello_shim/hello_shim.c` passes.
  - Verified workspace `blood check` (`ok: check`), `blood lint` (`ok: 0 lint findings`), and `blood test --engine vm` (`passed=2 failed=0 refused=0`).

## In progress

- Finishing Unit 1 initial git commit on `main`. Next: Colab Day-1 ONNX parity gate (plus deciding on LLVM Clang + MSVC Build Tools install before Unit 4 native `blood build`).

## Next up

1. **Unit 1 (Wave 1, Day 1 — Dec 24, remaining).** Run the Colab Day-1 `RF-DETR-Seg` / `DINOv3 ConvNeXt-T` ONNX export + ORT CPU parity smoke test before burning A100/G4 units. Rename local workspace folder from `GardWard` to `GazeWard` between sessions.
2. **Unit 2 (Wave 1, Days 2 to 3).** Run `SAM 3.1` + `Qwen3.5-27B` 2-tier (`Strict` / `Standard`) pseudo-labeling pipeline on Colab G4/A100 (15k to 30k diverse frames) and save clean splits to Drive.
3. **Unit 3 (Wave 1, Days 4 to 6).** Train `WardDet` (~45M to 65M) + lightweight re-ID tracker head, export FP16/INT8 `.onnx` + `manifest.json`, and verify CPU vs DirectML IoU parity.
4. **Unit 4 (Wave 2, Week 1).** Install LLVM Clang + MSVC Build Tools (with Windows SDK) for native `blood build`, then build `ffi/ort_shim` (C11 ONNX Runtime wrapper) and `desktop/` Blood core daemon (policy engine, tracker hysteresis, JSON config, localhost WebSocket server).
5. **Unit 5 (Wave 2, Week 1).** Build `extension/` thin MV3 browser extension (fail-closed CSS pre-blur, DOM Gaussian mask lock, minimal popup, Flag Miss capture).
6. **Unit 6 (Wave 2, Week 2).** Build `desktop/` dual-mode `pkg/ui` (Normal view + Diagnostics drawer/tab with live telemetry and missed-frame review queue) and `ffi/win32_overlay` (DXGI Desktop Duplication + Direct2D `WDA_EXCLUDEFROMCAPTURE` overlay).
7. **Unit 7 (Wave 2, Final).** Mine flagged failures from real Edge/VLC usage, run Wave 2 Colab hard-negative retraining for `WardDet` v2.1, and verify all v1 success criteria.

## Open questions

- **Native Blood Windows build toolchain:** Blood `v0.0.22` emits `--target=x86_64-pc-windows-msvc` Clang flags (`-faddrsig`, `-fms-runtime-lib=dll`) and refuses `w64devkit` GCC. Before Unit 4 native `blood build`, decide whether to install `LLVM.LLVM` + Visual Studio Build Tools (C++ workload + Windows SDK, several GB) on `C:` (currently 17.77 GB free) or custom path on `I:` / `D:`.
- Exact `WardDet` input resolution trade-off (`512x512` vs `640x640`) for hitting target FPS on Intel Core i5-10400 ONNX Runtime CPU / OpenVINO (measure during Unit 1/3).
- Confirm whether Blood's `pkg/ui` D3D12 backend on Windows 11 works cleanly alongside DXGI Desktop Duplication on the RX 5500 XT driver during Unit 6.

## Architecture decisions

- **2026-12-24 | Name locked: GazeWard / WardDet.** Randomly selected from short-list after confirming `GazeShield`, `GazeKeep`, `GazeVeil`, `Sitr`, `Ghadd`, and `SafaView` already have active 2026 releases. User will rename local folder from `GardWard` to `GazeWard`; all scripts/configs use relative paths.
- **2026-12-24 | Repo-local `data/` runtime storage.** Moved config, token, local models, and `review_queue/` out of `%APPDATA%\GazeWard\` into gitignored `data/` (`GAZEWARD_DATA_DIR` override) to keep `C:` lean. Global Bun/`uv` caches left untouched.
- **2026-12-24 | Toolchain placement & workspace FFI layout.** Blood `v0.0.22` and `w64devkit v2.12.1` installed at standard `C:` paths; ORT `v1.32.0` CPU SDK unpacked inside gitignored `ffi/ort_shim/vendor/`. Blood workspace (`workspace.blood`) keeps each `ffi/*` C11 shim in its own package (`allow_ffi: true` on `desktop/package.blood`) to satisfy Blood `v0.0.22` `c_sources` containment.
- **2026-12-24 | Hybrid local daemon + two thin clients.** Chosen over pure browser extension (lacks VLC/MPC-HC coverage and wastes multi-tab memory) and pure desktop overlay (leaks frame-0 flashes and breaks on DRM streams).
- **2026-12-24 | Pure Blood (`anomalyco/blood`) desktop core + local C11 FFI shims.** Replaced Go + Wails v3 to eliminate WebView2 overhead and keep one native desktop binary while isolating ONNX Runtime C API and Win32/DXGI/Direct2D COM code in minimal C11 shims (`allow_ffi: true`).
- **2026-12-24 | Track latest Blood releases + use Blood stdlib.** Accepted pre-alpha breaking-change risk in exchange for upstream Windows fixes; mitigated by strict `blood --help` / `SKILL.md` verification and loopback-only (`127.0.0.1`) transport.
- **2026-12-24 | Detection policy & fail-closed pre-blur.** Real + stylized/anime female subjects across `Strict` and `Standard` modes, rendered with soft Gaussian blur and a ~150 ms fail-closed browser pre-blur hold degrading to a dimmed placeholder with one-click reveal.
- **2026-12-24 | Dual-mode UI.** Blood `pkg/ui` defaults to a minimal Normal view with a one-click Diagnostics drawer/tab; extension popup stays minimal vanilla TypeScript + Bun.

## Verified documentation references

- `anomalyco/blood` v0.0.22 release (2026-12-24): `https://github.com/anomalyco/blood/releases/tag/v0.0.22` (SHA-256 `52292dd17861f8f33edab7b8f395e52487d184c5da01c6e2392d2cb2132cfbff` verified; local `share/blood/skill/SKILL.md`, `blood --help-all`, `blood guide ffi`, `blood guide packages`).
- `skeeto/w64devkit` v2.12.1 release (2026-12-13): `https://github.com/skeeto/w64devkit/releases/tag/v2.12.1` (`gcc.exe (GCC) 16.2.0`).
- `microsoft/onnxruntime` v1.32.0 CPU x64 release (2026-11-13): `https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0`.
- Windows `SetWindowDisplayAffinity` (`WDA_EXCLUDEFROMCAPTURE = 0x00000011`) and DXGI Desktop Duplication vs Windows Graphics Capture yellow border behavior (verify exact MinGW/Windows SDK header definitions during Unit 6).
- ONNX Runtime DirectML 1.15.2 opset/operator limits (`DeformConv`, 5D `GridSample`) and `RF-DETR` DirectML IoU parity caveat (default to CPU / OpenVINO first).

## Session notes

- User is free from final exams starting Dec 24, 2026 and has 200 Colab compute units to use before Jan 2, 2027 (Wave 1), plus 200 units across ~15 home days in January 2027 (Wave 2).
- Commit rule from `context/ai-workflow-rules.md` remains in effect (commit only when explicitly requested). Initial Unit 1 commit was explicitly requested for this session.
