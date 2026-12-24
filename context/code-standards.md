# Code standards

## General principles

- Keep modules, functions, and types small and focused on one responsibility.
- Fix root causes instead of stacking patches or silent fallbacks.
- Keep unrelated concerns separated across system boundaries defined in `context/architecture.md`.
- Prefer explicit, readable code over clever abstractions or premature generalization.
- Delete dead code, unused imports, and temporary debug output before finishing a unit.

## Language and typing rules

### Blood (`desktop/`)

- Declare explicit capability effects (`needs { ... }`) and typed errors (`fails { ... }`) on all I/O, clock, network, and FFI boundary functions so business logic stays testable with `provide { ... }`.
- Use `@derive(std.Json, Eq, Show)` for config and WebSocket protocol structs instead of hand-rolled string parsing.
- Use `std.SecureMap` for maps indexed by untrusted external strings (domains, HTTP/WebSocket headers, extension message IDs).
- Always verify Blood syntax and stdlib signatures against the installed `SKILL.md`, `std.sig`, and `pkg.sig` before writing new modules, because `0.0.x` updates can change APIs.

### C11 FFI shims (`ffi/ort_shim/`, `ffi/win32_overlay/`)

- Compile with strict warnings (`-Wall -Wextra -Werror` on Clang/GCC via `w64devkit`).
- Expose flat, opaque-handle C ABIs (`gw_ort_session_t*`, `gw_overlay_t*`) with explicit integer error codes and dedicated `*_destroy()` functions; never leak C++ exceptions or COM pointers across the Blood FFI boundary.
- Validate all pointer arguments, buffer lengths, and COM `HRESULT` values at every entry point; release every DXGI/Direct2D COM interface deterministically on both error and shutdown paths.

### TypeScript (`extension/`)

- Enable `"strict": true`, `"noUncheckedIndexedAccess": true`, and `"exactOptionalPropertyTypes": true` in `tsconfig.json`.
- Validate all WebSocket JSON/binary messages and `chrome.storage` reads with explicit runtime type guards before mutating DOM or state.
- Keep zero runtime framework bloat in the extension (vanilla TypeScript bundled cleanly with Bun).

### Python (`ml/`)

- Use type hints on public dataset, training, and export helpers.
- Write every Colab checkpoint, pseudo-label parquet, and exported `.onnx` straight to mounted Google Drive paths; never rely on ephemeral `/content` storage for durable outputs.
- Include deterministic seeds and a `safe_disconnect()` (`runtime.unassign()`) hook in long GPU scripts.

## Framework and runtime conventions

- Blood FFI packages. Only local first-party packages under `ffi/` (and Blood's `ui.app`) may set `allow_ffi: true` on their `Dep` line. In Blood `v0.0.22`, `c_sources` paths must stay inside their owning package, so each `ffi/*` shim is a workspace member listed in root `workspace.blood`. Wrap `extern service` behind a normal `pub service` when unit-testing with mock `layer`s in VM tests.
- Blood UI (`pkg/ui`). Follow Blood's state-plus-message reducer pattern (`on(mut s: State, move msg: Msg, move cmds: ui.Cmds) -> ui.Cmds`), keeping heavy inference and capture work off the render loop.
- Extension MV3. Never assume the background service worker stays resident forever; reconnect the localhost WebSocket with bounded backoff and keep fail-closed CSS pre-blur independent in the content script.
- ONNX Runtime. Treat CPU / OpenVINO as the ground-truth reference backend; any DirectML execution must be explicitly toggled in Diagnostics and checked against CPU IoU parity.

## Interfaces, APIs, and state

Status: Active

- Version the local WebSocket protocol explicitly (`"v": 1`) and reject malformed frames, invalid tokens, or unknown origins immediately with clear error codes.
- Isolate side effects (clock, filesystem, WebSocket sockets, FFI handles) behind Blood effects or thin wrapper traits so policy, rule-matching, and tracker logic remain 100% deterministic in tests.
- Keep `manifest.json` beside every `.onnx` model as the single source of truth for input resolution, channel order, normalization, and class IDs.

## Data and storage rules

Status: Active

- Validate `data/config.json` (under `GAZEWARD_DATA_DIR` when set) on load, falling back to safe defaults only for missing optional keys while logging schema errors explicitly (never silently resetting user rules without notifying the UI).
- Perform atomic config writes (write temporary file + flush + replace) to prevent corrupt JSON on unexpected power loss or process termination.
- Store binary images (review queue crops) and `.onnx` model files on disk, never base64-embedded inside `config.json`.

## UI and styling rules

Status: Active

- Use the semantic tokens and layout specs from `context/ui-context.md` in both Blood `pkg/ui` and `extension/src/popup.css`; zero hardcoded raw colors in components.
- Keep presentation logic separate from policy rules, WebSocket transport, and ONNX session state.

## Testing standards

- **Blood (`desktop/`).** Write deterministic unit tests using `provide { std.sys.MemFs, std.tasks.Tasks.Deterministic }` and property-based tests for rule matching, tracker hysteresis, and config parsing.
- **C11 FFI (`ffi/`).** Include standalone C smoke harnesses testing ONNX dummy-model load/infer and Win32 overlay creation + `WDA_EXCLUDEFROMCAPTURE` verification before integrating into Blood.
- **Extension (`extension/`).** Test protocol message parsers, fail-closed timeout state transitions, and site-rule matching with `bun test`.
- **ML (`ml/`).** Every model export must pass the Day-1 ONNX parity test (`PyTorch` vs `onnxruntime` CPU `max_abs_diff < 1e-3` on dummy/sample inputs) and held-out video recall/false-positive evaluation.

## Verification commands

Run these commands to verify each unit. Confirm exact Blood CLI subcommands with `blood --help` on the installed release before running unfamiliar flags.

- Install / update Blood toolchain. Windows: re-run official release installer / unpacked zip into `%LOCALAPPDATA%\Programs\blood` (currently `v0.0.22`, no in-place `blood update` on Windows per README).
- Install extension dependencies. `cd extension && bun install`
- Install ML dependencies (Colab / local). `pip install -r ml/requirements.txt`
- Format check. Blood (`v0.0.22` has no `blood fmt`): `blood lint --fix --dry-run`; Extension: `cd extension && bunx biome check .` (or configured formatter); C11: `clang-format --dry-run --Werror ffi/**/*.c ffi/**/*.h`
- Lint. Blood: `blood lint`; Extension: `cd extension && bun run lint`; Python: `ruff check ml/`
- Typecheck. Blood: `blood check` (from workspace root); Extension: `cd extension && bunx tsc --noEmit`
- Build. FFI C11 standalone compile check: `gcc -std=c11 -Wall -Wextra -Werror -c ffi/hello_shim/hello_shim.c -o ffi/hello_shim/hello_shim.o`; Desktop native binary: `blood build` (on Windows 11, requires Clang 16+ / `LLVM.LLVM` + MSVC Build Tools + Windows SDK; `w64devkit` GCC is not accepted by Blood's `--target=x86_64-pc-windows-msvc` emitter).
- Test. Blood (VM, no Clang needed): `blood test --engine vm`; Blood (native, requires Clang + MSVC): `blood test`; Extension: `cd extension && bun test`; ML parity: `pytest ml/tests/`

## File organization

- `desktop/` holds the Blood workspace (`src/core/` policy & tracker, `src/server/` WebSocket daemon, `src/config/` JSON persistence, `src/ui/` Normal + Diagnostics views).
- `ffi/ort_shim/` holds C11 headers, implementation, and smoke test for ONNX Runtime.
- `ffi/win32_overlay/` holds C11 headers, implementation, and smoke test for DXGI Desktop Duplication, Win32 layered overlay, and Direct2D blur.
- `extension/` holds `manifest.json`, `src/content/` (CSS pre-blur + DOM overlay), `src/background/` (WebSocket client), `src/popup/` (minimal UI), and `tests/`.
- `ml/` holds Colab notebooks, pseudo-labeling pipelines, `WardDet` training/tracking scripts, ONNX export tools, and parity tests.
- `models/` holds `manifest.json` schema and gitignored local `.onnx` checkpoints.
