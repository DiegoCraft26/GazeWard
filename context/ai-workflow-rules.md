# AI workflow rules

## Approach

Build GazeWard incrementally using a spec-driven workflow. The files in `context/` define what to build, how to build it, and current progress. Implement against those specs rather than inventing unspecified features.

## Scoping rules

- Work on one cohesive feature unit at a time.
- Prefer small, verifiable increments over wide speculative rewrites.
- Do not mix unrelated refactors, formatting sweeps, or extra features into a unit.
- Never start coding before checking `context/progress-tracker.md` for `Status: In progress` and confirming the active unit.

## When to split work

Split an implementation step if it combines any of the following:

- Changes across unrelated system boundaries (for example `ml/` ONNX export scripts and `desktop/` Blood UI changes, or `ffi/` C ABI changes and `extension/` DOM styling).
- Multiple independent subsystems (for example WebSocket protocol server, DXGI capture shim, and Diagnostics review queue).
- Unspecified behavior that first needs a decision recorded in `context/`.
- Any Blood compiler upgrade (`blood update`) that introduces breaking stdlib or syntax migrations (handle upgrades as their own isolated unit).

If a change cannot be verified end to end quickly, split it into smaller units.

## Handling missing or ambiguous requirements

- Do not invent product behavior omitted from `context/`.
- When a requirement is ambiguous, clarify it with the user and update the relevant context file before implementing.
- Log unresolved non-blocking questions under `Open questions` in `context/progress-tracker.md`.

## Protected files and paths

Do not modify these paths unless the user explicitly asks:

- `models/*.onnx`, `models/*.pt`, and `models/*.safetensors` (large binary weights, always gitignored).
- `ffi/*/vendor/` or third-party ONNX Runtime SDK headers/binaries.
- Lockfiles (`bun.lock`, `bun.lockb`, Blood lockfiles) outside intentional dependency updates.
- Secret or local environment files such as `.env*`, Hugging Face tokens, or live user data inside `data/` (or `GAZEWARD_DATA_DIR`).
- Third-party dependency internals.

## Git and change hygiene

- Keep working changes scoped to the active unit.
- Never revert, reset, or overwrite unrelated uncommitted changes in the working tree.
- Never run destructive git commands (such as `git reset --hard`, `git clean -fd`, force pushes, or branch deletion) without explicit user approval.
- Never commit secrets, API keys, Hugging Face tokens, local WebSocket tokens, model weights, or flagged user screenshots from `review_queue/`.
- **Commit preference.** Auto-commit cleanly after each completed and verified unit (still never committing secrets, `.onnx` weights, review-queue captures, or gitignored `data/`). Present a clear summary of changed files and verification results at the end of each unit.

## Keeping context in sync

Update the relevant context file before continuing whenever implementation changes:

- Feature scope or core user flow (`context/project-overview.md`)
- Stack, module boundaries, FFI contracts, storage, or invariants (`context/architecture.md`)
- Design tokens, Normal/Diagnostics layout, or popup controls (`context/ui-context.md`)
- Code conventions, Blood CLI flags, or verification commands (`context/code-standards.md`)

## Before moving to the next unit

Verify every item below before marking a unit complete:

1. The unit works end to end within its defined scope.
2. No invariant in `context/architecture.md` was violated (especially single loaded model, `WDA_EXCLUDEFROMCAPTURE`, fail-closed pre-blur, and ONNX parity).
3. All active verification commands in `context/code-standards.md` for touched subsystems pass (`blood check`, `blood test`, C11 warning-free compile, `tsc --noEmit`, `bun test`, or `pytest`).
4. No unintended edits, temporary debug prints, or stray binary artifacts remain in the diff.
5. `context/progress-tracker.md` records the completed unit, date/time, any architectural decisions, and verified doc citations.
