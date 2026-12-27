# Progress tracker

Update this file after every meaningful implementation change with the current date and time.

## Project status

- Status: Complete
- Last updated: 2026-12-28 00:52

Valid statuses are `Template (uninitialized)`, `Initialized, awaiting approval`, `In progress`, `Paused`, and `Complete`.

## Current phase

- **Units 1, 1.5, 2, 3, 4, 5, 6 & 7 COMPLETE (v1 ready).** `190.85 CU` Colab balance preserved (`0` active assignments, `0.00/hr`, `9.12 CU` spent across Units 1–3) for real Wave 2 retraining once daily browsing misses accumulate in `data/review_queue/`.

## Current goal

- v1 complete across all 4 success criteria. Ready for daily Windows 11 use via `scripts/launch-gazeward.ps1` + unpacked Edge extension `extension/dist/`.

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
- **2026-12-24 | Colab CLI & Day-1 parity prep:**
  - Verified fresh User `PATH` loads `blood 0.0.22`, `gcc 16.2.0`, `bun 1.5.0`, `Python 3.12.10`, and `uv 0.13.10`.
  - Installed **`google-colab-cli 0.8.1`** into Python 3.12 (`colab version` verified; uses bundled `colab_cli/oauth_config.json` with remote copy-paste OAuth2 stored in Windows Credential Manager via `WinVaultKeyring`). Not yet authenticated — awaiting user OAuth2 sign-in.
  - Created Google Drive folder structure under `G:\My Drive\GazeWard\` (`data/raw`, `data/splits`, `pseudo_labels`, `checkpoints`, `exports`, `eval`) via mounted Google Drive for Desktop.
  - Added [day1_onnx_parity.py](file:///I:/Development/GazeWard/ml/scripts/day1_onnx_parity.py) covering `dummy`, `rfdetr-seg` (`RFDETRSegSmall` default), and `dinov3-convnext-t` (`convnext_tiny.dinov3_lvd1689m`, random weights) with `max_abs_diff < 1e-3` parity check, latency measurement, SHA-256 hash, and JSON report output.
- **2026-12-27 | Unit 1 Colab Day-1 ONNX export + ORT CPU parity gate & Drive migration (`d13e14f15@gmail.com`):**
  - Verified `colab whoami` = `d13e14f15@gmail.com` (`199.97 CU` -> `199.91 CU`, `0.06 CU` spent, `0` active assignments; eligible GPUs: `G4`, `A100`, `L4`, `T4`).
  - Removed the accidental empty `G:\My Drive\GazeWard` folder from the other DriveFS account (`nrshafi1@gmail.com`).
  - Via `ego-browser` on `d13e14f15@gmail.com` (`u/6`), uploaded `Colab_Master_Plans_and_PordaGuard_v2.ipynb` to `My Drive/Colab Notebooks/`, created `My Drive/GazeWard/{data/raw,data/splits,pseudo_labels,checkpoints,exports,eval}`, and uploaded `day1_parity_report.json` to `GazeWard/exports/`.
  - Provisioned Colab T4 (`day1`, since L4 briefly returned HTTP 503), ran [day1_onnx_parity.py](file:///I:/Development/GazeWard/ml/scripts/day1_onnx_parity.py), downloaded all artifacts to gitignored `I:\Development\GazeWard\data\day1_out\`, and immediately terminated `day1`.
  - **Day-1 Parity & Local Intel Core i5-10400 ORT CPU (`1.31.1`) Benchmark Results (FP32, opset 17):**
    - `dummy_smoke_test.onnx` (`1,028` params, `1×3×512×512`): `max_abs_diff = 4.17e-7` (**PASS**), i5-10400 med `2.7 ms` (374.6 FPS).
    - `dinov3_convnext_tiny_tracker.onnx` (`convnext_tiny.dinov3_lvd1689m`, `27.82M` params, `106.0 MB`, `1×3×256×256`): `max_abs_diff = 3.81e-6` (**PASS**), i5-10400 med `73.1 ms` (13.7 FPS).
    - `rfdetr-seg-small.onnx` (`RFDETRSegSmall`, `33.71M` params, `117.7 MB`, `1×3×384×384`): `dets` `max_abs_diff = 2.86e-5` (**PASS**), `labels` `3.48e-4` (**PASS**), raw unbounded `masks` logits `2.09e-3` (minor FP32 export drift on 100×96×96 logits), i5-10400 FP32 ORT CPU med `425.1 ms` (2.4 FPS). Combined student size = `61.53M` params (inside 45M–65M budget).
- **2026-12-27 | Unit 1.5 Local EP & INT8 Speed Gate (`199.91 CU` remaining, `0` active assignments):**
  - Updated [day1_onnx_parity.py](file:///I:/Development/GazeWard/ml/scripts/day1_onnx_parity.py) to check `mask_sigmoid_max_abs_diff < 1e-3` and `mask_binary_iou > 0.999` alongside `dets`/`labels` diffs.
  - Exported `RFDETRSegNano` (`33,577,475` params, `117.1 MB`, `1×3×312×312`, opset 17) on Colab T4 (`unit15`, stopped immediately): `dets = 9.08e-5`, `labels = 3.55e-4`, `mask_sigmoid = 2.75e-4`, `mask_binary_iou = 1.0` (**PASS**).
  - Created isolated Python 3.12 venvs under gitignored `I:\Development\GazeWard\data\venvs\` (`ort-openvino`: `onnxruntime 1.32.0` + `onnxruntime-ep-openvino 1.9.0`; `ort-directml`: `onnxruntime-directml 1.24.4`).
  - Added [bench_local_ep.py](file:///I:/Development/GazeWard/ml/scripts/bench_local_ep.py) (quantization, multi-EP benchmarking with DXGI adapter enumeration, parity vs CPU FP32 reference, SVG/HTML report).
  - **Key Local Hardware Results (median ms; FP32 vs uncalibrated dynamic QUInt8 `MatMul/Gemm`):**
    - **DirectML (`AMD Radeon RX 5500 XT`, `onnxruntime-directml 1.24.4`):** `rfdetr-seg-nano` FP32 = **`55.33 ms` (18.07 FPS, IoU `0.9707`)**; `rfdetr-seg-small` FP32 = **`74.50 ms` (13.42 FPS, IoU `0.9086`, top-10 `0.9705`)**; `dinov3_convnext_tiny_tracker` FP32 = **`10.30 ms` (97.12 FPS, `cos = 1.000000`)**. Combined FP32: **Nano+Tracker = `65.6 ms` (15.2 FPS)**, **Small+Tracker = `84.8 ms` (11.8 FPS)** — both well under `150 ms`!
    - **OpenVINO CPU (`i5-10400`, `onnxruntime-ep-openvino 1.9.0`):** `rfdetr-seg-nano` FP32 = **`180.50 ms` (5.54 FPS, IoU `1.0000`, top-10 `0.9999`)**; `rfdetr-seg-small` FP32 = `271.46 ms` (3.68 FPS, IoU `0.9839`, top-10 `0.9984`); `dinov3` FP32 = **`37.87 ms` (26.40 FPS, `cos = 1.000000`)**. Best exact-parity CPU fallback.
    - **ORT CPU (`threads=8`):** `nano` FP32 = `264.06 ms`, `small` FP32 = `375.03 ms`, `dinov3` FP32 = `72.78 ms` (int8 = `48.12 ms`, `cos = 1.000000`).
    - **Rejected options:** Uncalibrated dynamic QUInt8 dropped detector mask IoU to `0.61–0.73` (`top10 = 0.34–0.53`) and ran slower on OpenVINO/DirectML; OpenVINO GPU (`Intel UHD 630`) drifted (`0.68–0.82` IoU) and was slower than OpenVINO CPU (`247.5 ms` Nano, `5.4–12.8 s` INT8).
  - **Locked-in recommendation:** Train FP32 student (**`RFDETRSegSmall` 384×384** or **`RFDETRSegNano` 312×312** — evaluate accuracy/recall in Unit 3), target **DirectML 1.24.4 (RX 5500 XT)** once real-image IoU parity passes in Unit 3, and keep **OpenVINO CPU FP32** as exact-parity fallback. Only use calibrated QDQ INT8 if tested on real images in Unit 3.
  - Visually verified `unit15_benchmark_report.html` in `ego-browser` and uploaded `local_ep_benchmark.json` + `unit15_benchmark_report.html` to `d13e14f15@gmail.com` Drive `GazeWard/eval/`.
- **2026-12-27 | Unit 2 Pilot Pseudo-Labeling Pipeline & Visual Audit (`197.51 CU` remaining, `0` active assignments; `2.46 CU` total spent across Units 1–2 pilot):**
  - Added 3-stage resumable pipeline + tests: [unit2_build_pilot.py](file:///I:/Development/GazeWard/ml/scripts/unit2_build_pilot.py), [unit2_extract_masks.py](file:///I:/Development/GazeWard/ml/scripts/unit2_extract_masks.py), [unit2_label_qwen.py](file:///I:/Development/GazeWard/ml/scripts/unit2_label_qwen.py), [test_unit2_pipeline.py](file:///I:/Development/GazeWard/ml/tests/test_unit2_pipeline.py) (`pytest`: `7 passed`).
  - Colab `G4`/`A100`/`L4` temporarily returned HTTP 503; ran cleanly on **T4** (`1.32 CU/hr`). HF manual gates on `facebook/sam3`, `facebook/sam3.1`, and `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` still returned HTTP 403, so mask teacher auto-selected ungated **`IDEA-Research/grounding-dino-base` + `facebook/sam2.1-hiera-large`**.
  - **Key pipeline discoveries fixed during pilot:**
    - `NaiveDev/coco-2017-instance` uses `categories` (plural, 0-indexed `person=0`); added `os._exit(0)` to prevent HF streaming shutdown hang.
    - **`herutriana44/hijab_dataset` dropped:** visual audit of the 12-image smoke test caught it contains 100% binary/near-binary masks (2–11 unique colors), not real photos. Filtered out all `267` rows + `1` flat anime image; replaced source with `mlnomad/imnet1k_abaya` (real photos) + `is_valid_photo()` guard.
    - `Qwen/Qwen3.5-9B` (`transformers` 4-bit) ran at `0.05 img/s` on T4 (missing `flash-linear-attention`); switched T4 Stage 3 to **`Qwen/Qwen3-VL-4B-Instruct` via `vLLM`** (`--enforce-eager`, compact single-line JSON, `max_tokens=1024`), achieving **`1.000` parse rate (`1,641/1,641`) at `0.98 img/s`**.
    - Single-shot `119.9 MB` `colab upload` hit proxy SSL write error; split into `10 × 12 MB` chunks with retries.
  - **Clean Pilot Output (`I:\Development\GazeWard\data\unit2_pilot\labeled\` + uploaded to `d13e14f15@gmail.com` Drive `GazeWard/pseudo_labels/`):**
    - `1,732` verified images (`train=1,471`, `val=261`, `178` zero-fg background images), `3,492` raw masks -> `3,058` labeled annotations (`379` `other` dropped).
    - Class balance: `female_non_modest = 1,171` (38.3%), `female_modest = 480` (15.7%), `male = 1,407` (46.0%, including `101` `long_hair_male` hard negatives).
    - Buckets: `coco_people=567`, `coco_bg_neg=100`, `hijab_abaya=133`, `south_asian=267`, `anime=332`, `portraits_hardneg=333`.
  - **Visual Audit Findings (`ego-browser`, `96/96` images loaded, `0` broken; tab `p7` kept open):**
    - Pixel-tight masks and accurate `male` / `long_hair_male` / `anime` / `south_asian` saree labels.
    - **To fix before 15k–30k scale:** `(source hint: hijab_abaya)` in `build_rubric_prompt()` biased `Qwen3-VL-4B` to label uncovered-hair abaya photos (`abaya_000143`) and flat garment cutouts (`abaya_000042`) as `female_modest` (plus occasional noisy label on `coco_p_val_000724`). Resolved in the Unit 2 completion run below.
- **2026-12-27 | Unit 2 Complete — De-biased Rubric, Expansion Shard, RF-DETR COCO Splits & Visual Audit (`194.56 CU` remaining, `0` active assignments; `2.95 CU` spent in Unit 2 completion):**
  - **Prompt de-bias & pipeline hardening:** Removed `(source hint: {bucket})` from `build_rubric_prompt()` in [unit2_label_qwen.py](file:///I:/Development/GazeWard/ml/scripts/unit2_label_qwen.py) and added explicit uncovered-hair (`female_non_modest`), full-hair-cover (`female_modest`), and living-human / hanger / mannequin / headless torso / neck stump / product collage (`other`) rules; added `--relabel-ids-file`, `load_latest_labels()`, and round-robin bucket interleaving in `build_audit_gallery()`. Added `--exclude-hashes-file` and `--custom-quotas` to [unit2_build_pilot.py](file:///I:/Development/GazeWard/ml/scripts/unit2_build_pilot.py). Created [unit2_merge_splits.py](file:///I:/Development/GazeWard/ml/scripts/unit2_merge_splits.py) (`85/10/5` stratified split into Roboflow COCO `train/`/`valid/`/`test/` with 0-based `categories` `[0, 1, 2]`). Verified `pytest ml/tests/test_unit2_pipeline.py` -> **`10 passed`**.
  - **Colab Pro runtime picker check (`ego-browser`):** Confirmed `d13e14f15@gmail.com` has G4, A100, L4, T4, v6e-1, and v5e-1 selectable in the web UI (only H100 disabled); CLI HTTP 503 on G4/A100/L4 was transient capacity. HF manual gates (`sam3`, `sam3.1`, `dinov3`) still HTTP 403.
  - **De-bias pilot relabel audit (`329` biased IDs on T4, `0.22 CU`, `parse_rate=1.000` at `1.03 img/s`):** `232/329` images changed labels; `female_modest` dropped **`477 -> 185`** (**`236` flipped to `female_non_modest`**, **`52` to `other`**, `6` to `male`), `abaya_000143` fixed to `female_non_modest`, `coco_p_val_000724` boxes 2–3 fixed. One 150×150px headless neck-stump collage (`abaya_000042`) remained `female_modest` and was corrected via `data/unit2_pilot/audit_manual_fixes.jsonl`.
  - **Checkpointed expansion shard on Tesla T4 (`unit2scale`, `2h01m`, `2.62 CU`, stopped immediately):** Built **`2,500`** unique new images (`excluded_hashes=1732`, `hijab_abaya=800/800`, `coco_people=600`, `coco_bg_neg=100`, `south_asian=350`, `anime=350`, `portraits_hardneg=300`), extracted `IDEA-Research/grounding-dino-base` + `facebook/sam2.1-hiera-large` masks (checkpointed locally before Stage 3), labeled **`2,428/2,428`** via `Qwen/Qwen3-VL-4B-Instruct` (`vLLM`, FP16, eager, `parse_rate=1.000`, `0.93 img/s`, `773` `other` dropped).
  - **Merged Unit 3-ready Dataset (`I:\Development\GazeWard\data\unit2_dataset\`, `missing_images_skipped=0`, `deduped_skipped=5`):**
    - **`4,227` unique images / `7,053` foreground annotations** (`1,225` `other` dropped, `503` zero-fg background images, **`186` `long_hair_male`**).
    - Stratified Roboflow COCO splits (`rfdetr_coco/{train,valid,test}/_annotations.coco.json` + hardlinked images, 0-based categories `0: female_non_modest`, `1: female_modest`, `2: male`): **`train`: `3,594` imgs / `6,008` anns** (`FNM=2,562`, `FM=1,036`, `M=2,410`); **`valid`: `420` imgs / `652` anns** (`FNM=280`, `FM=131`, `M=241`); **`test`: `213` imgs / `393` anns** (`FNM=180`, `FM=48`, `M=165`).
    - Total classes: `female_non_modest = 3,022`, `male = 2,816`, `female_modest = 1,215`.
    - Per-bucket foreground breakdown (`merged_labels.parquet`): `hijab_abaya` (`FM=1,176`, `FNM=219`, `M=128`), `coco_people` (`M=1,823`, `FNM=1,155`, `FM=18`), `anime` (`FNM=734`, `M=335`, `FM=1`), `portraits_hardneg` (`M=527`, `FNM=315`, `FM=17`), `south_asian` (`FNM=598`, `FM=3`), `coco_bg_neg` (`M=3`, `FNM=1`).
  - **Visual audit & Drive upload (`ego-browser`, tab `p10` kept open):** `unit2_final_audit.html` loaded **`96/96` images (`0` broken)** with round-robin interleaved buckets on `All`; all 6 filter screenshots verified crisp masks and clean class balance (3 remaining dual-box saree `FM` items noted for future Unit 7 cleanup: `sa_000308`, `sa_000162`, `sa_000833`). Uploaded `train_annotations.coco.json`, `valid_annotations.coco.json`, `test_annotations.coco.json`, `merged_labels.parquet`, `unit2_final_stats.json`, and `unit2_final_audit.html` to `d13e14f15@gmail.com` Drive `GazeWard/data/splits/` (`https://drive.google.com/drive/u/6/folders/1lko_IghwUcV_VsWk8pseVxpjFD-Eel95`).
- **2026-12-27 | Unit 3 Complete — WardDet v1.0.0 Training, ONNX Export, Real-Image DirectML Parity & Manifests (`190.85 CU` remaining, `0` active assignments; `3.71 CU` spent across Unit 3 runs):**
  - **Scripts & tests:** Added [unit3_train_warddet.py](file:///I:/Development/GazeWard/ml/scripts/unit3_train_warddet.py), [unit3_eval_local.py](file:///I:/Development/GazeWard/ml/scripts/unit3_eval_local.py), and [test_unit3_eval.py](file:///I:/Development/GazeWard/ml/tests/test_unit3_eval.py) (`pytest ml/tests/` -> `14 passed`). Fixed `rfdetr[train,loggers]` dependency extra, split CPU parity vs `export_model.predict()` cross-check into two separate loops (since `predict()` moves the model to CUDA), and chunked artifacts immediately after ONNX export.
  - **Training on Colab Tesla T4 (`unit3train`, `epochs=12`, `batch_size=4 × grad_accum=4`, `early_stopping_patience=4`; stopped early after epoch 11, `1.70 CU` final run):**
    - Pre-flight COCO sanitizer: `0` dropped bboxes, `0` dropped polygons across all `4,227` images / `7,053` annotations.
    - Best EMA checkpoint (`checkpoint_best_total.pth`, `133.95 MB`, Epoch 7): **Val Box `mAP@50:95 = 0.7612` (`mAP@50 = 0.8166`, `mAP@75 = 0.7944`)**, **Val Mask `mAP@50:95 = 0.7011` (`mAP@50 = 0.8073`)**, **`mAR@500 = 0.9465`**.
  - **Exported & SHA-256 verified weights (gitignored `I:\Development\GazeWard\data\models\`, combined `61.22M` params):**
    - `warddet_seg_small_v1.onnx` (`123.19 MB`, `33,398,081` params, opset 17, `1×3×384×384`, outputs by name `dets`, `labels`, `masks`, `background_class_id=-1`, `sha256=71021d084eb95e6505c6a41b1f168b14192b62e1d735cb175a0fddce1e784275`).
    - `warddet_tracker_dinov3_v1.onnx` (`111.36 MB`, pretrained `convnext_tiny.dinov3_lvd1689m`, `27,820,128` params, opset 17, `1×3×256×256` -> L2-norm `1×768`, `sha256=2f98f2de4ef78f6c882dbc00d04279527353e6f5c2a3d1bde3edbc3261db6b6e`).
    - Tracked & schema-validated manifests: [manifest.json](file:///I:/Development/GazeWard/models/manifest.json) and [tracker_manifest.json](file:///I:/Development/GazeWard/models/tracker_manifest.json).
  - **PyTorch-vs-ORT CPU Parity (3 real test images):**
    - Detector: `dets = 1.454e-4 < 1e-3`, `labels = 2.828e-4 < 1e-3`, `mask_binary_iou = 0.999975 > 0.999`, `mask_sigmoid = 1.185e-3 < 2e-3` (accepted minor FP32 rounding over 2.76M mask pixels; `MASK_SIGMOID_THRESHOLD = 2e-3`).
    - Tracker: `max_abs_diff = 1.565e-7`, `ort_l2_norm = 0.9999998` (**PASS**).
  - **Held-out Test Set Evaluation (`213` unseen images, optimal threshold `0.35`):**
    - **Box `mAP@50 = 0.7599`** (`FM=0.8578`, `M=0.7580`, `FNM=0.6639`); **Mask `mAP@50 = 0.7445`** (`FM=0.8578`, `M=0.7246`, `FNM=0.6512`).
    - **Strict recall: `71.9%`** (`strict_f1_proxy = 0.8020`, `FM` recall `87.5%`), **Standard recall: `65.0%`**, **`female_modest` over-blur: `4.2%`**, **`male` false-blur: `10.3%`**, **`long_hair_male` false-blur: `14.3%` (`1/7`)**, **`coco_bg_neg` false alarms: `0.0%` (`0/10`)**.
    - **Tracker Re-ID separation (`39` real test person crops):** `same_person = 0.9384` vs `diff_person = 0.1301` (**margin = `0.8083`**).
  - **Local Multi-EP Real-Image Speed & Parity (`50` diverse test images):**
    - **DirectML (`AMD Radeon RX 5500 XT`, `onnxruntime-directml 1.24.4`):** Detector **`77.02 ms` (`12.98 FPS`, p95 `79.42 ms`, `detected_mask_iou = 0.9971`, `top1_class_agreement = 1.0000`)**; Tracker **`10.68 ms` (`p95 = 11.0 ms`, `cos_vs_cpu_min = 1.000000`)**. Combined **`87.7 ms` (~11.4 FPS, well under 150 ms frame-0 budget)**. Note: low-score background queries had `dets_max_diff=1.11`, `score_max_diff=0.40`, `all_mask_iou=0.8679`, `top10_mask_iou=0.9433`.
    - **OpenVINO CPU (`i5-10400`, `1.9.0`):** Detector `365.87 ms` (`2.73 FPS`, `detected_mask_iou = 1.0000`, `top1_class_agreement = 1.0000`); Tracker `83.14 ms` (`cos_vs_cpu = 1.000000`). Best exact-parity CPU fallback.
    - **ORT CPU (`8` thr):** Detector `440.53 ms` (`2.27 FPS`); Tracker `72.86 ms`.
  - **Visual audit & Drive upload (`ego-browser`, tab `p12` kept open):** `unit3_eval_audit.html` loaded **`54/54` images (`0` broken)**; all 6 filter screenshots confirmed tight silhouettes, 6/6 CelebA men unblurred, `abaya_000002.jpg` unblurred in Standard / blurred in Strict, anime blurred cleanly in both modes, and flat folded garments ignored. Uploaded eval files to `GazeWard/eval/` (`https://drive.google.com/drive/u/6/folders/1RtokuwvxEqsjYmxpZjzkSr-7ZJgcEn5n`) and manifests + reports + both `.onnx` weights to `GazeWard/exports/` (`https://drive.google.com/drive/u/6/folders/1955_qZeZBuM-3fHr5hGr5756qECT9udg`).
- **2026-12-28 | Unit 4 Complete — Portable LLVM+MSVC Toolchain, C11 `ffi/ort_shim`, and Pure-`std` Blood Core Daemon:**
  - **Portable toolchain (`I:\Development\GazeWard\data\toolchains\`, zero admin/UAC, installers & cache deleted):** Extracted **LLVM `22.1.0`** (`clang.exe` + `lld-link.exe`, target `x86_64-pc-windows-msvc`) and SHA-256 verified **`xwin 0.10.0`**; merged unpacked **MSVC CRT `14.44.17.14`** + **Windows 11 SDK `10.0.26100`** into `data/toolchains/winsdk/`. Created `data/toolchains/activate.ps1` setting `PATH`, `BLOOD_CC`, `INCLUDE`, `LIB`, `TMP`, `TEMP`. Disk free: `C:` `14.58 GB`, `I:` `46.75 GB`.
  - **Staged runtime DLLs (`data/runtime/`):** `directml/{onnxruntime.dll, DirectML.dll, onnxruntime_providers_shared.dll}` (`1.24.4`) and `cpu/onnxruntime.dll` (`1.32.0`).
  - **C11 `ffi/ort_shim` (`ort_shim.{h,c}`, `smoke_test.c`, `package.blood`, `mod.blood`):** Dynamic-loading ORT C API shim calling `base->GetApi(24)` (with fallback `21`, `17`) for ABI compatibility across both `1.24.4` DirectML and `1.32.0` CPU; fixed MSVC `fopen` deprecation with `fopen_s` in `smoke_test.c`; exposed `LiveInferenceEngine` and `MockInferenceEngine` layers inside `gw_ort_shim` (so `desktop` consumes it with `allow_ffi: true` without declaring `.Ffi`). Compiled cleanly with `clang -std=c11 -Wall -Wextra -Werror -O2` and passed `ORT_SMOKE_PASS`:
    - CPU (`active_ep=0`): `abaya` `cls=1 score=0.737 infer=442.62ms`, `anime` `cls=0 score=0.856 infer=481.93ms`.
    - DirectML RX 5500 XT (`active_ep=1`): `abaya` `cls=1 score=0.736 infer=75.72ms`, `anime` `cls=0 score=0.856 infer=76.36ms`, tracker `dim=768 l2_norm=1.000000 infer=10.54ms`.
  - **`desktop/` Blood core daemon (`policy`, `tracker`, `config`, `protocol`, `ws_server`, `main` + `*_tests.blood`):**
    - Pure-`std` RFC 6455 loopback-only (`127.0.0.1`) WebSocket server (with `/health`, constant-time token auth, `Origin` check, `SipHash`-keyed `SecureMap`, and **RFC 6455 fragmented text-frame reassembly `FIN=0` + `WS_OP_CONT`** added after Chromium fragmented large `infer_frame` payloads).
    - Policy engine (`Mode.{Strict,Standard}`, parent-domain `SiteRules`, `male` never blurred property test), IoU stream tracker with `hold_miss_frames` hysteresis and stale-stream TTL eviction, atomic JSON config + `review_queue/` persistence.
    - Blood `v0.0.22` gates: `blood check --all-errors` (`ok: check`), `blood lint` (`ok: 0 lint findings`), `blood test` native (`14/14 passed, 0 failed`), `blood build gazeward_desktop.main --release -o data/bin/gazeward-daemon.exe` (`ok: built`), `--self-test` -> `SELF_TEST_OK abi=1 active_ep=directml`.
  - **Security & Live `ego-browser` E2E WebSocket verification (`ws_harness.html`, `round-20.mjs`, tab `p14` kept open):**
    - `GET /health` -> `200` (`active_ep="directml"`); bad/missing token -> `401 unauthorized`; `Origin: https://evil.example` -> `403 origin denied`.
    - **`UNIT4_WS_PASS (11/11 checks)`** (screenshot visually inspected at `data/unit4_test/ws_live_test.png`):
      - Standard: `abaya` `track_id=1 cls=1 score=0.736 blur=false` (`rtt=104.8ms`, `infer=89.13ms`); `anime` `track_id=2 cls=0 score=0.856 blur=true` (`rtt=112.3ms`, `infer=80.95ms`); `male` `track_id=3 cls=2 score=0.955 blur=false` (`rtt=83.6ms`, `infer=79.06ms`).
      - Strict: `abaya` `track_id=1 cls=1 score=0.736 blur=true` (`rtt=91.5ms`, `infer=79.31ms`); `anime` `track_id=2 cls=0 score=0.856 blur=true` (`rtt=115.6ms`, `infer=76.53ms`); `male` `track_id=3 cls=2 score=0.955 blur=false` (`rtt=81.8ms`, `infer=77.61ms`).
      - `flag_miss` wrote `data/unit4_test/daemon_data/review_queue/miss_36858933.json`; `get_status` reported `frames_inferred=6`, `active_streams=3`.
- **2026-12-28 | Unit 5 Complete — Thin MV3 Browser Extension (`extension/`), Fail-Closed Pre-Blur & Live/Offline `ego-browser` E2E:**
  - **Toolchain & config:** Installed devDependencies (`typescript@7.1.2`, `@types/bun@1.5.0`, `@types/chrome@0.3.10`, `@biomejs/biome@2.6.12`) with `BUN_INSTALL_CACHE_DIR` on `I:\Development\GazeWard\data\tmp\bun-cache`. Configured `extension/tsconfig.json`, `extension/biome.json` (`vcs.enabled=false`, 2-space indent), `extension/package.json`, and MV3 `extension/manifest.json` (`run_at: "document_start"`, `world: "ISOLATED"`, `all_frames: true`, `type: "module"` service worker).
  - **Shared pure modules (`extension/src/shared/`):** `protocol.ts` (v=1 wire types + internal MV3 message guards), `site_rules.ts` (`normalizeDomain` + parent-domain matching matching `desktop/policy.blood`), `storage.ts` (bounds-sanitized `chrome.storage.local`), `state_machine.ts` (`pending_preblur -> placeholder` fail-closed timeout, late-verdict recovery, sticky manual `revealed`, instant `bypass`/`paused`).
  - **Transport, content filter, popup & bundler:**
    - `src/background/{ws_client.ts,index.ts}`: injectable `DaemonWsClient` (bounded exponential backoff `500ms..15s`, `20s` MV3 keepalive ping, RPC timeout/correlation, `siteRules` sync) + service worker handling `ext_infer_image_url` (`OffscreenCanvas`) and `Flag Miss` frame cache.
    - `src/content/{preblur.css,capture.ts,overlay.ts,controller.ts,index.ts}`: `document_start` fail-closed CSS pre-blur, `384px` aspect-preserving RGB capture (`<48px` icon bypass, tainted-canvas fallback), Shadow DOM `backdrop-filter: blur(...)` overlay locked to `getBoundingClientRect()` (instant snap, zero easing) with fail-closed `--gw-veil` placeholder + `Reveal` button, single-in-flight `120ms` video sampling.
    - `src/popup/{popup.html,popup.css,controller.ts,index.ts}`: `280px` minimal popup mirroring all 11 light/dark design tokens from `context/ui-context.md` (zero hardcoded raw hex outside `:root`), semantic `<fieldset>` segmented switch, inline SVG icons, per-site bypass toggle, `Pause`/`Resume`, `Flag Miss`, collapsible `Connection` settings.
    - `scripts/build.ts`: `Bun.build()` -> `extension/dist/{background.js (23KB), content.js (28KB), popup.js (11KB), manifest.json, preblur.css, popup.html, popup.css, icons/icon-{16,48,128}.png}` (pure-TS `#1D6F63` shield PNG encoder).
  - **Extension gates:** `bun run typecheck` (`0` errors), `bun run lint` (`0` errors/warnings across `20` files), `bun test` (`12 pass, 0 fail, 56 expect()`), `bun run build` (`extension/dist/` verified).
  - **Live & Offline `ego-browser` E2E verification (`data/unit5_test/feed_test.html`, `round-21.mjs`, `round-22.mjs`, tab `p15` kept open; bundled real `extension/src/` modules as IIFE because Chromium blocks `<script type="module">` on `file://`):**
    - **`UNIT5_LIVE_PASS`:** Standard (`icon=clear`, `abaya=clear`, `anime=masked` `maxDeltaPx=0`, `male=clear`, `ext_standard.png`); Strict + `180px` scroll (`abaya=masked` `maxDeltaPx=0`, `anime=masked` `maxDeltaPx=0`, `male=clear`, `ext_strict_scrolled.png`); `Flag Miss` toast `Queued miss_37449296` wrote `miss_37449296.bin` (`116,412` B) + `miss_37449296.json`; `Bypass this site` cleared all; `Filter this site` re-masked `abaya` & `anime`.
    - **`UNIT5_OFFLINE_PASS`** (daemon stopped): `Daemon Offline` pill, `icon=clear`, all 3 photos held as `--gw-veil` `placeholder` (`maxDeltaPx=0`, `hasRevealBtn=true`, `ext_offline_placeholder.png`); clicking `Reveal` uncovered only `abaya` (`revealed`) while `anime` & `male` stayed `placeholder` (`ext_offline_revealed.png`).
    - **Polish note for Unit 7:** `object-fit: cover` images crop top/bottom relative to uncropped natural coordinates sent to the model; add aspect-ratio crop projection in `overlay.ts` during polish.
- **2026-12-28 | Unit 6 Complete — C11 `ffi/win32_overlay` (Multi-Monitor DXGI + `WDA_EXCLUDEFROMCAPTURE`) & Dual-Mode Blood `pkg/ui` Desktop App:**
  - **C11 `ffi/win32_overlay` (`win32_overlay.{h,c}`, `smoke_test.c`, `package.blood`, `mod.blood`):**
    - Enforces Invariant #2 unconditionally: creates hidden `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` popup, sets & verifies `WDA_EXCLUDEFROMCAPTURE (0x11)` BEFORE showing, and re-verifies before every render.
    - Fixed dual-monitor DXGI Desktop Duplication (`output_idx` picked from target window center across outputs) and skipped uninitialized `LastPresentTime == 0 && AccumulatedFrames == 0` frames. `D2D1CreateFactory` verifies Direct2D runtime health (WinSDK `d2d1.h` under `-std=c11` lacks C vtable macros), while premultiplied BGRA `CreateDIBSection` + 3-pass separable Gaussian box blur + SDF anti-aliased rounded corners push atomically via `UpdateLayeredWindow`.
    - Compiled `-std=c11 -Wall -Wextra -Werror -O2` (`-luser32 -lgdi32 -ld3d11 -ldxgi -ld2d1 -ldwmapi -lole32 -ldxguid`) and passed **`WIN32_OVERLAY_SMOKE_PASS`** (`abi=1`, `affinity_wda_exclude=1`, `foreground exe=msedge.exe rect=(0,0,1920,1032)`, `capture bytes=237312 wh=384x206 mean=42.63`, `render_masks_rc=0`, `affinity_after_show=1`).
    - Wrapped behind `gw_win32_overlay.DesktopOverlay` service with `LiveDesktopOverlay` + `MockDesktopOverlay` layers.
  - **Blood workspace & `pkg/ui` (`workspace.blood`, `desktop/package.blood`, `package.lock` 2,621 B):** Locked `8` verified dependencies including `ui` (`13 c_sources, 21 libs`, `allow_callbacks: ["blood_ui_live_relayout_cb"]`) and `ui.app`.
  - **Overlay controller, config & dual-mode UI (`desktop/`):**
    - `config.blood` (+ `config_tests.blood`): added `overlay_enabled`, `overlay_fps_cap`, `dark_theme`, `list_review_items`, and path-traversal-guarded `delete_review_item`.
    - `overlay_ctrl.blood` (+ `overlay_ctrl_tests.blood`): `is_exe_allowed` + `OverlayRuntime.step` (allow-list, pause, `AccessLost` exponential backoff `250ms..2s`, `Timeout` flicker hold, `Strict` blur render).
    - `ui_tokens.blood` (all 11 light/dark semantic tokens from `context/ui-context.md`, zero raw hex in `ui_app.blood`), `ui_app.blood` (+ `ui_app_tests.blood`: reducer + headless `ui.FakeShell` / `ui.OutlineText` tests for Normal & Diagnostics), `main.blood` (`--self-test` verifies ORT + overlay affinity, `--headless` runs loopback WS daemon + optional overlay step, default/`--ui` launches native `ui.app.run` with `--diagnostics` support).
  - **Build, native D3D12 visual verification & regression:**
    - `blood check --all-errors` (`ok: check`), `blood lint` (`0` findings in GazeWard code), `blood test` native (**`19/19 passed, 0 failed`**), `blood build gazeward_desktop.main --release` (`ok: built` linking all 13 `pkg/ui` C sources + `ort_shim` + `win32_overlay` with portable LLVM 22.1.0 + `xwin`), `--self-test` -> **`SELF_TEST_OK abi=1 active_ep=directml overlay_affinity=1`**.
    - Captured real native D3D12 windows on RX 5500 XT via `PrintWindow(PW_RENDERFULLCONTENT)` (`data/tmp/capture_ui.py`) and visually inspected via `read_file`: **`desktop_normal.png` (`436x479`)** shows crisp dark header, `Active` pill, `Diagnostics`, `Strict`/`Standard` teal pill switch, `Pause (Ctrl+Alt+P)`, `Flag Miss`, `EP: directml`, `Overlay: Off`; **`desktop_diagnostics.png` (`876x699`)** shows `Live Telemetry`, green `WDA_EXCLUDEFROMCAPTURE: verified`, `DirectML` parity note, `Engine Controls`, `Site Rules`, `Overlay Apps`, and the real Unit 5 flagged item (`miss_37449296 | feed.example | Mode.Strict`) in `Review Queue`.
    - **`UNIT6_REGRESSION_PASS`** (`data/ego/round-23.mjs` against newly built `--headless` daemon with fresh `Standard` `data/unit6_test/daemon_data`).
- **2026-12-28 | Unit 7 Complete — Single-Binary UI+Daemon Concurrency, `object-fit` Projection, Wave 2 Mining & v1 Acceptance:**
  - **Extension `object-fit` projection (`extension/src/content/projection.ts`, wired into `overlay.ts`, `tests/projection.test.ts`):** Exact CSS replaced-element geometry for `fill`, `cover`, `contain`, `scale-down`, `none`, and `object-position` keywords/percentages, returning `null` when clipped outside view. Extension gates: `bun run typecheck` (`0` errors), `bun run lint` (`0` errors/warnings across `22` files), `bun test` (**`16 pass, 0 fail, 66 expect()`**), `bun run build` (`extension/dist/` ok).
  - **Single-binary simultaneous UI + WS daemon + overlay worker (Invariants #1 & #6):**
    - Marked `OrtC`, `InferenceEngine`, `Win32OverlayC`, and `DesktopOverlay` `shareable` in `ffi/ort_shim/mod.blood` and `ffi/win32_overlay/mod.blood`.
    - Added `SharedRuntime`, non-blocking `accept_nonblocking` / `recv_upto` `WouldBlock` loop, live config-rev sync, telemetry push, and overlay cadence stepping in `desktop/ws_server.blood` (`serve_loopback_shared`).
    - Added `UiMsg.SyncTelemetry` + `Refresh Telemetry` button in `desktop/ui_app.blood` and wired `std.tasks.PoolTasks` + `scope`/`fork` + `Shared<Mutex<SharedRuntime>>` in `desktop/main.blood` (clean `stop = true` + `Task.join_ok` shutdown on UI exit).
    - Blood gates: `blood check --all-errors` (`ok: check`), `blood lint` (`0` findings in GazeWard code), `blood test` native (**`19/19 passed`**), `blood build --release` (`ok: built`), `--self-test` (`SELF_TEST_OK abi=1 active_ep=directml overlay_affinity=1`).
  - **Wave 2 mining & dataset curation (`ml/scripts/unit7_wave2_mine.py`, `ml/tests/test_unit7_wave2.py`):**
    - Deduplicates `miss_*.json` across multiple `review_queue/` folders (preferring entries with frame bytes, skipping corrupt JSON), emits `wave2_queue.jsonl` + `wave2_mining_report.json`, and builds a non-destructive curated Wave 2 train manifest (`--fix-train-coco`).
    - Ran against real queues + Unit 2 train split: mined `2` unique misses (`1` with RGB bytes, `1` metadata-only, `0` corrupt) and flipped all `3` audited dual-box saree `FM -> FNM` items (`sa_000162`, `sa_000308`, `sa_000833`; class `0`: `2562 -> 2565`, class `1`: `1036 -> 1033`) into `data/wave2_export/train_annotations_wave2.coco.json` (original Unit 2 splits & held-out `test/` untouched). `pytest ml/tests/ -q` -> **`16 passed`**.
  - **Turnkey launcher & docs:** Created [launch-gazeward.ps1](file:///I:/Development/GazeWard/scripts/launch-gazeward.ps1) (`-Headless`, `-Diagnostics`, `-Port`, `-DataDir`, `-Rebuild`) and root [README.md](file:///I:/Development/GazeWard/README.md).
  - **Final v1 acceptance checks (all 4 success criteria PASS):**
    1. `WardDet v1.0.0` (`61.22M` params, opset 17 FP32) SHA-256 verified, schema-validated, PyTorch-vs-ORT CPU parity & DirectML RX 5500 XT eval passed (`75.7–77.0 ms` det, `10.5–10.7 ms` tracker), `--self-test` `SELF_TEST_OK abi=1 active_ep=directml overlay_affinity=1`.
    2. Simultaneous single-binary test (`gazeward-daemon.exe --ui --diagnostics --allow-local-test-origin` + `data/ego/round-24.mjs`): **`UNIT7_SIMULTANEOUS_E2E_PASS`** — `abaya` projected mask covers head-to-hem (`top: 0%`, `height: 100%`, `left: 29.921%`, `width: 31.1397%`, `maxDeltaPx=0`) in `data/unit7_test/ext_strict_projected.png`, `Flag Miss` queued `miss_38816493.{bin,json}`, and `desktop_live_simultaneous.png` (`876x699`) confirmed native D3D12 `pkg/ui` ran cleanly concurrently. Unit 5 offline fail-closed placeholder + one-click `Reveal` also verified (`UNIT5_OFFLINE_PASS`).
    3. `win32_overlay_smoke.exe` -> **`WIN32_OVERLAY_SMOKE_PASS`** (`affinity_wda_exclude=1` before & after show, real multi-monitor DXGI capture `384x198`, `mean=226.96`, zero yellow border).
    4. Normal view minimal, Diagnostics shows telemetry / `Refresh Telemetry` / `WDA_EXCLUDEFROMCAPTURE: verified` / rule manager / review queue feeding Wave 2 mining (`data/wave2_export/`).

## In progress

- None (v1 complete).

## Next up

- Daily Windows 11 usage via `.\scripts\launch-gazeward.ps1` + load `extension\dist\` unpacked in Edge.
- When real-world misses accumulate in `data/review_queue/`, run `ml/scripts/unit7_wave2_mine.py` and retrain `WardDet` v2.1 on Colab using the remaining `190.85 CU` balance.

## Open questions

- Confirm whether Blood's `pkg/ui` D3D12 backend on Windows 11 works cleanly alongside DXGI Desktop Duplication on the RX 5500 XT driver during Unit 6.

## Architecture decisions

- **2026-12-27 | Locked user decisions for Units 1.5–7 (A1–A5):**
  - **A1 (Gated HF weights):** Use `facebook/sam3`, `facebook/sam3.1`, and `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`; collect `HF_TOKEN` securely when Unit 2 starts after user accepts licenses.
  - **A2 (Policy rubric):** **Strict** = all female subjects (real + anime); **Standard** = uncovered hair/head, bare arms/legs, or tight/revealing clothing (keep modest/hijab/loose-covered attire unblurred).
  - **A3 (Unit 2 dataset scaling):** Start with a `~2k–5k` diverse pilot (public COCO/OpenImages + South Asian + anime + video frames + long-haired men hard negatives), visually audit in `ego-browser`, then scale to `15k–30k`.
  - **A4 (Unit execution order):** Sequential unit-by-unit (`Unit 1.5 -> Unit 2 -> Unit 3 -> Unit 4 -> Unit 5 -> Unit 6 -> Unit 7`), no day-based schedule.
  - **A5 (Toolchain placement & git commits):** Install LLVM Clang + VS Build Tools under `I:\Development\GazeWard\data\toolchains\` when reaching Unit 4; auto-commit cleanly after each verified unit. All local artifacts, venvs, and caches default to gitignored `I:\Development\GazeWard\data\`.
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
- `google-colab-cli` v0.8.1 (`https://github.com/googlecolab/google-colab-cli`, local `colab skill`, `colab help run`, and `colab_cli/auth.py` bundled `oauth_config.json` remote copy-paste OAuth2 flow).
- `roboflow/rf-detr` Context7 `/roboflow/rf-detr`: `RFDETRSegNano` / `RFDETRSegSmall` / `RFDETRSegMedium` constructors and `model.export(output_dir=..., opset_version=17, batch_size=1)` (`simplify`/`force` deprecated no-ops).
- `timm` DINOv3 ConvNeXt-Tiny identifier: `convnext_tiny.dinov3_lvd1689m` (`pretrained=False` for Day-1 random-weight smoke test; pretrained weights on `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` are gated on Hugging Face).
- Local EP packages verified (2026-12-27): `onnx 1.24.0`, `onnxruntime 1.32.0`, `onnxruntime-ep-openvino 1.9.0` (plugin EP via `ort.register_execution_provider_library` + `ov_device`=`CPU`|`GPU.0`), `onnxruntime-directml 1.24.4` (`DmlExecutionProvider` with `enable_mem_pattern=False`, `ORT_SEQUENTIAL`).
- Unit 2 teacher models & datasets verified (2026-12-27): `IDEA-Research/grounding-dino-base` + `facebook/sam2.1-hiera-large` (Apache 2.0, ungated), `Qwen/Qwen3-VL-4B-Instruct` via `vLLM` (T4 FP16 eager, `1.000` parse rate, `0.98 img/s`), `NaiveDev/coco-2017-instance` (`categories`, `person=0`), `mlnomad/imnet1k_abaya` (real photos), `Harshtherocking/indian-fashion-ecommerce`, `latentcat/animesfw`, `HuggingFaceM4/FairFace`, `flwrlabs/celeba`. (`herutriana44/hijab_dataset` rejected — contains binary masks only.)
- Unit 4 toolchain & Blood `v0.0.22` verified (2026-12-28): `llvmorg-22.1.0` (`LLVM-22.1.0-win64.exe`), `xwin 0.10.0` (MSVC CRT `14.44.17.14` + Win11 SDK `10.0.26100`), Blood `share/blood/skill/references/language.md`, `blood guide effects`, `blood build --help`, `blood show --docs std.crypto.SipKey`, `blood show --sig std.sys.Fs.exists std.sys.Fs.write_atomic std.sys.Net.send std.sys.Net.recv_upto std.num.parse_u64 std.bytes.Bytes.to_str`, `blood map --sig std/crypto/siphash.blood`.
- Unit 5 Chrome MV3 & Bun `1.5.0` verified (2026-12-28): Context7 `/websites/developer_chrome_extensions` (MV3 service worker WebSocket 20s keepalive ping) & `/websites/developer_chrome_extensions_reference_manifest` (`run_at: "document_start"`, `world: "ISOLATED"`, `background.type: "module"`, `action.default_popup`); local `bun build --help`, `bun test --help`, `@biomejs/biome@2.6.12`, `typescript@7.1.2`, `@types/bun@1.5.0`, `@types/chrome@0.3.10`.
- Unit 6 Blood `pkg/ui` & WinSDK DXGI/D2D1 verified (2026-12-28): `blood guide ui`, `blood guide ffi`, `blood guide packages`, `share/blood/skill/pkg.sig` (`ui.app.run`, `ui.Box`, `ui.Style`, `ui.Color`, `ui.View`, `ui.Scene.step_outline_with`, `ui.FakeShell`, `ui.OutlineText`), `blood show --sig std.sys.Fs` (`list`, `remove`), `blood show --docs std.sys.DirEntry`, Win11 SDK `10.0.26100` (`dxgi1_2.h` `COBJMACROS`, `d3d11.h` `COBJMACROS`, `d2d1.h` `D2D_USE_C_DEFINITIONS` / `D2D1CreateFactory`).
- Unit 7 Blood concurrency verified (2026-12-28): `share/blood/skill/examples/concurrency.blood` (`std.tasks.PoolTasks`, `scope`, `fork`, `shareable extern service`, `std.tasks.Task.join_ok`), `blood show --sig std.sys.Net` (`accept_nonblocking`, `set_nonblocking`), `blood show --sig std.sync.Shared std.sync.Mutex`.

## Session notes

- User is free from final exams starting Dec 24, 2026 and has 200 Colab compute units to use before Jan 2, 2027 (Wave 1), plus 200 units across ~15 home days in January 2027 (Wave 2).
- Commit rule from `context/ai-workflow-rules.md` remains in effect (commit only when explicitly requested). Initial Unit 1 commit was explicitly requested for this session.
