# GazeWard setup and Day-1 kickoff guide

Use this guide right after unzipping the repository. It covers both your local Windows 11 environment and your Wave 1 Google Colab bootstrap, followed by the exact kickoff checklist for your AI coding agent.

## 1. Local Windows 11 prerequisites

Target machine: Windows 11 x86-64 (Intel Core i5-10400, 16 GB RAM, AMD Radeon RX 5500 XT 4 GB VRAM).

### A. Install Blood (`anomalyco/blood`)

Blood's Windows x86-64 support is experimental and updated frequently via `0.0.x` releases. Follow the latest official Windows guide instead of guessing script paths:

1. Open `https://github.com/anomalyco/blood/releases` (and the Windows guide linked from the repository README) and run the printed `install.ps1` instructions in PowerShell.
2. Add Blood's `bin` directory to your Windows `PATH`, then open a fresh terminal and verify:

```powershell
blood --version
blood --help
```

3. Locate Blood's bundled agent docs inside your installation directory (`SKILL.md`, `std.sig`, `pkg.sig`, and `share/migrations/`) or read `skills/blood/SKILL.md` from the Blood repository. Keep that path handy for your coding agent.
4. Because GazeWard tracks latest Blood releases, run `blood update` only at the start of a dedicated maintenance unit (never mid-feature) and read `share/migrations/` right after updating.

### B. Install C11 toolchain for local FFI shims (`ffi/`)

1. Ensure `w64devkit` (GCC/MinGW-w64) or LLVM Clang + Windows 11 SDK is installed and on `PATH`.
2. Verify compiler availability:

```powershell
gcc --version
# or: clang --version
```

3. Download the **ONNX Runtime** Windows x64 C/C++ release archive (CPU + optional OpenVINO/DirectML build matching your exported opset) and unpack headers + `onnxruntime.dll` into `ffi/ort_shim/vendor/` (gitignored).

### C. Install Bun (for `extension/`)

1. Verify Bun is available on `PATH`:

```powershell
bun --version
```

2. `extension/` uses vanilla TypeScript + Bun with zero React/Tailwind bloat.

### D. Initialize Git and `.gitignore`

If you unzipped this bundle into a fresh folder, initialize Git and create `.gitignore` before adding any model weights or SDK binaries:

```powershell
git init
```

Recommended `.gitignore` entries to create in Unit 1:

```gitignore
# Large ML weights and vendor SDKs
models/*.onnx
models/*.pt
models/*.safetensors
ffi/*/vendor/
ffi/build/

# Blood & Bun build outputs
.blood/
desktop/target/
extension/node_modules/
extension/dist/

# Local secrets, tokens, and flagged user captures
.env
.env.*
review_queue/
__pycache__/
.pytest_cache/
```

## 2. Google Colab Wave 1 bootstrap (Dec 24 to Jan 1, 200 CU)

Wave 1 must finish before **January 2, 2027** to avoid any subscription rollover loss.

1. Open `Colab Notebooks/Colab_Master_Plans_and_PordaGuard_v2.ipynb` in Google Drive.
2. Confirm Google Drive mounts cleanly and creates `/content/drive/MyDrive/GazeWard/` (or rename `PordaGuard_v2` to `GazeWard` inside Cell 4) with subdirectories: `data/raw`, `data/splits`, `pseudo_labels`, `checkpoints`, `exports`, `eval`.
3. **Mandatory Day-1 Gate (~2 hrs L4, ~4 CU):** Before spending A100 or G4 hours on pseudo-labeling or training, export a randomly initialized `RF-DETR-Seg` + `DINOv3 ConvNeXt-T` student to `.onnx`, load it in `onnxruntime` CPU, and assert `max_abs_diff < 1e-3` plus usable single-frame latency.
4. Always keep the live Colab Resources monitor open at session start to verify current CU/hr burn rates, and call `safe_disconnect()` (`runtime.unassign()`) at the end of unattended cells.

### Planned 7-day Wave 1 burn (200 CU)

| Day | Runtime | Est. CU | Exit artifact saved to Drive |
| --- | --- | --- | --- |
| Day 1 | CPU + ~2 hrs L4 | ~4 CU | Repo skeleton + passing ONNX export & ORT CPU parity smoke test |
| Day 2 | G4 96 GB (fallback A100 80 GB) | ~30 CU | Initial 5k `SAM 3.1` + `Qwen3.5-27B` 2-tier (`Strict`/`Standard`) pseudo-labels |
| Day 3 | G4 96 GB or A100 80 GB | ~35 CU | Scaled 15k to 30k cleaned COCO/Parquet dataset splits |
| Day 4 | A100 40 GB | ~30 CU | Trained `WardDet` detector/segmenter checkpoint (~45M to 65M) |
| Day 5 | A100 40 GB | ~30 CU | Trained `DINOv3 ConvNeXt-T` re-ID tracker + hysteresis tuning |
| Day 6 | L4 + CPU | ~16 CU | Exported FP16/INT8 `.onnx`, `manifest.json`, CPU vs DirectML IoU report |
| Day 7 | Buffer (A100 / L4) | ~55 CU | Hard-case retraining pass (or bonus CPU mic isolator build) + Drive checksum verification |

## 3. AI coding agent kickoff checklist

When opening this repository in Claude Code, Cursor, OpenCode, Gemini CLI, or AntiGravity, paste this kickoff prompt so the agent respects `AGENTS.md` and Blood's live skill docs:

```text
Read AGENTS.md and all six files in context/ in order, plus SETUP.md.
Also locate and read Blood's installed SKILL.md, std.sig, and pkg.sig before planning any Blood code.
Confirm the current status in context/progress-tracker.md, summarize Unit 1, and wait for my approval to flip Status to "In progress" before creating files or running commands.
```

### Agent checklist for Unit 1 (after user approves)

1. Run `blood --version`, `blood --help`, `gcc --version` (or `clang --version`), and `bun --version`. Record verified Blood lint/format/build flags in `context/code-standards.md`.
2. Create the monorepo folder skeleton (`ml/`, `desktop/`, `ffi/ort_shim/`, `ffi/win32_overlay/`, `extension/`, `models/`) and `.gitignore`.
3. Initialize `desktop/` with `blood new` (or Blood workspace manifest) and confirm `blood check` + `blood test` pass on Windows.
4. Build and run a minimal C11 FFI hello-world shim linked via `allow_ffi: true` to confirm Blood-to-C11 linking works cleanly on Windows 11 before writing `ort_shim` or `win32_overlay`.
5. Update `context/progress-tracker.md` with date/time, verified doc/CLI references, and next unit handoff. Do not `git commit` unless explicitly asked.
