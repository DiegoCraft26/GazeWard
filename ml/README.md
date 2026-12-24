# GazeWard ML (`ml/`)

Colab Wave 1 and Wave 2 distillation pipeline for **WardDet** (~45M–65M `RF-DETR-Seg` + `DINOv3 ConvNeXt-T` tracker head).

- Heavy training and `SAM 3.1` + `Qwen3.5-27B` pseudo-labeling run on Google Colab.
- Write all checkpoints, pseudo-labels, and exported `.onnx` + `manifest.json` files to mounted Google Drive paths, never ephemeral `/content`.
- Mandatory Day-1 gate: export a smoke-test student model to `.onnx`, load in `onnxruntime` CPU, and assert `max_abs_diff < 1e-3`.
- Local `.venv` is intentionally skipped on Windows until parity tests run (`uv venv ml/.venv` + lightweight deps when needed).
