"""Unit 2 Step 1: Build a balanced, deduplicated pilot image dataset from ungated HF datasets.

Buckets (scaled proportionally from --target-total, default 3000):
  - coco_people       (850/3000): NaiveDev/coco-2017-instance with >=1 person
  - coco_bg_neg       (150/3000): NaiveDev/coco-2017-instance with 0 persons (pure background)
  - hijab_abaya       (600/3000): mlnomad/imnet1k_abaya (real photos; herutriana44/hijab_dataset dropped as binary masks)
  - south_asian       (400/3000): Harshtherocking/indian-fashion-ecommerce (round-robin URLs)
  - anime             (500/3000): latentcat/animesfw (female + male hard negatives)
  - portraits_hardneg (500/3000): HuggingFaceM4/FairFace + flwrlabs/celeba (long-haired men)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageOps

MAX_SIDE = 896
MIN_SIDE = 128
JPEG_QUALITY = 90
SEED = 42

NSFW_TAGS = ("nsfw", "explicit", "hentai", "nude", "naked", "nipples", "pussy", "penis", "sex", "rating:explicit")


def compute_quotas(target_total: int) -> dict[str, int]:
    if target_total == 12:
        return {
            "coco_people": 3,
            "coco_bg_neg": 1,
            "hijab_abaya": 2,
            "south_asian": 2,
            "anime": 2,
            "portraits_hardneg": 2,
        }
    weights = [
        ("coco_people", 850),
        ("coco_bg_neg", 150),
        ("hijab_abaya", 600),
        ("south_asian", 400),
        ("anime", 500),
        ("portraits_hardneg", 500),
    ]
    total_w = sum(w for _, w in weights)
    quotas: dict[str, int] = {}
    allocated = 0
    for name, w in weights[:-1]:
        q = max(1 if target_total >= 6 else 0, round(target_total * w / total_w))
        quotas[name] = q
        allocated += q
    quotas[weights[-1][0]] = max(0, target_total - allocated)
    return quotas


def is_valid_photo(rgb: Image.Image) -> bool:
    """Reject flat swatches and binary/segmentation masks (such as corrupted mask datasets)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if float(arr.std()) < 18.0:
        return False
    flat = arr.reshape(-1, 3)
    stride = max(1, flat.shape[0] // 2000)
    uniq = len(np.unique(flat[::stride], axis=0))
    return uniq >= 24


def normalize_and_save_jpeg(
    img: Image.Image,
    images_dir: Path,
    image_id: str,
    seen_hashes: set[str],
    *,
    min_side: int = MIN_SIDE,
    max_side: int = MAX_SIDE,
    allow_synthetic: bool = False,
) -> dict[str, Any] | None:
    try:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        return None
    w, h = rgb.size
    if min(w, h) < min_side:
        return None
    if not allow_synthetic and not is_valid_photo(rgb):
        return None
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    if digest in seen_hashes:
        return None
    seen_hashes.add(digest)
    file_name = f"{image_id}.jpg"
    (images_dir / file_name).write_bytes(raw)
    return {"file_name": file_name, "width": rgb.size[0], "height": rgb.size[1], "sha256": digest}


def load_existing_manifest(manifest_path: Path) -> tuple[list[dict[str, Any]], set[str], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
            seen_hashes.add(row["sha256"])
            counts[row["bucket"]] += 1
    return rows, seen_hashes, counts


def _append_row(fp: Any, row: dict[str, Any], rows: list[dict[str, Any]], counts: dict[str, int]) -> None:
    rows.append(row)
    counts[row["bucket"]] += 1
    fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    if len(rows) <= 20 or len(rows) % 100 == 0:
        fp.flush()
        print(f"[build_pilot] saved={len(rows)} counts={dict(counts)}", flush=True)


def _find_coco_person_ids(ds: Any) -> set[int]:
    try:
        objs = ds.features.get("objects")
        cat_feat = objs.get("categories") or objs.get("category") if isinstance(objs, dict) else (
            objs.feature.get("categories") or objs.feature.get("category") if hasattr(objs, "feature") else None
        )
        names = None
        if hasattr(cat_feat, "feature") and hasattr(cat_feat.feature, "names"):
            names = cat_feat.feature.names
        elif hasattr(cat_feat, "names"):
            names = cat_feat.names
        if names and "person" in names:
            idx = names.index("person")
            print(f"[build_pilot] COCO person category id from schema: {idx}", flush=True)
            return {idx}
    except Exception as exc:
        print(f"[build_pilot] COCO schema inspect note: {exc}", flush=True)
    # NaiveDev/coco-2017-instance uses 0-indexed ClassLabel where 0 == 'person'.
    return {0}


def collect_coco(
    quota_people: int,
    quota_bg: int,
    images_dir: Path,
    fp: Any,
    rows: list[dict[str, Any]],
    seen_hashes: set[str],
    counts: dict[str, int],
) -> None:
    from datasets import load_dataset

    need_p = max(0, quota_people - counts["coco_people"])
    need_b = max(0, quota_bg - counts["coco_bg_neg"])
    if need_p == 0 and need_b == 0:
        return
    print(f"[build_pilot] streaming COCO (need people={need_p}, bg={need_b})...", flush=True)
    for split in ("validation", "train"):
        if need_p == 0 and need_b == 0:
            break
        ds = load_dataset("NaiveDev/coco-2017-instance", split=split, streaming=True)
        person_ids = _find_coco_person_ids(ds)
        for idx, ex in enumerate(ds):
            if need_p == 0 and need_b == 0:
                break
            img = ex.get("image")
            if img is None:
                continue
            objs = ex.get("objects") or {}
            cats = objs.get("categories")
            if cats is None:
                cats = objs.get("category") or objs.get("category_id") or []
            has_person = any(int(c) in person_ids for c in cats) if cats else False
            if has_person and need_p > 0:
                image_id = f"coco_p_{split[:3]}_{idx:06d}"
                saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes)
                if saved:
                    _append_row(
                        fp,
                        {
                            "image_id": image_id,
                            **saved,
                            "bucket": "coco_people",
                            "sub_source": f"NaiveDev/coco-2017-instance:{split}",
                            "hint_tags": ["person"],
                        },
                        rows,
                        counts,
                    )
                    need_p -= 1
            elif not has_person and need_b > 0:
                image_id = f"coco_bg_{split[:3]}_{idx:06d}"
                saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes)
                if saved:
                    _append_row(
                        fp,
                        {
                            "image_id": image_id,
                            **saved,
                            "bucket": "coco_bg_neg",
                            "sub_source": f"NaiveDev/coco-2017-instance:{split}",
                            "hint_tags": ["background_negative"],
                        },
                        rows,
                        counts,
                    )
                    need_b -= 1


def collect_hijab_abaya(
    quota: int,
    images_dir: Path,
    fp: Any,
    rows: list[dict[str, Any]],
    seen_hashes: set[str],
    counts: dict[str, int],
) -> None:
    from datasets import load_dataset

    need = max(0, quota - counts["hijab_abaya"])
    if need == 0:
        return
    print(f"[build_pilot] streaming imnet1k_abaya (need={need}; hijab_dataset removed)...", flush=True)
    for split in ("train", "validation"):
        if need <= 0:
            break
        ds_a = load_dataset("mlnomad/imnet1k_abaya", split=split, streaming=True)
        for idx, ex in enumerate(ds_a):
            if need <= 0:
                break
            img = ex.get("image")
            if img is None:
                continue
            image_id = f"abaya_{split[:3]}_{idx:06d}"
            saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes)
            if saved:
                _append_row(
                    fp,
                    {
                        "image_id": image_id,
                        **saved,
                        "bucket": "hijab_abaya",
                        "sub_source": f"mlnomad/imnet1k_abaya:{split}",
                        "hint_tags": ["abaya", "modest_candidate"],
                    },
                    rows,
                    counts,
                )
                need -= 1

    # Top up from South Asian modest garment classes (salwar/kurta/dupatta) if quota exceeds 1,350 abaya photos
    if need > 0:
        print(f"[build_pilot] abaya shortfall={need}; topping up from indian-fashion-ecommerce salwar/kurta/dupatta...", flush=True)
        ds_sa = load_dataset("Harshtherocking/indian-fashion-ecommerce", split="train", streaming=True)
        candidates: list[tuple[int, str, str]] = []
        for idx, ex in enumerate(ds_sa):
            if idx >= 4000 or len(candidates) >= need * 3:
                break
            cls = str(ex.get("class_label") or "").strip().lower()
            url = ex.get("image_url")
            if any(k in cls for k in ("salwar", "kurta", "dupatta", "burqa", "hijab", "abaya")) and url and str(url).startswith("http"):
                candidates.append((idx, str(url), cls))
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_fetch_url_image, it) for it in candidates]
            for fut in as_completed(futs):
                if need <= 0:
                    break
                idx, _url, cls, img = fut.result()
                if img is None:
                    continue
                image_id = f"modest_sa_{idx:06d}"
                saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes, min_side=160)
                if saved:
                    _append_row(
                        fp,
                        {
                            "image_id": image_id,
                            **saved,
                            "bucket": "hijab_abaya",
                            "sub_source": f"indian-fashion-ecommerce:{cls}",
                            "hint_tags": ["south_asian", cls, "modest_candidate"],
                        },
                        rows,
                        counts,
                    )
                    need -= 1


def _fetch_url_image(item: tuple[int, str, str]) -> tuple[int, str, str, Image.Image | None]:
    idx, url, cls = item
    try:
        r = requests.get(url, timeout=8, headers={"User-Agent": "GazeWard-Pilot/1.0"})
        if r.status_code != 200 or len(r.content) < 2048:
            return idx, url, cls, None
        img = Image.open(io.BytesIO(r.content))
        img.load()
        return idx, url, cls, img
    except Exception:
        return idx, url, cls, None


def collect_south_asian(
    quota: int,
    images_dir: Path,
    fp: Any,
    rows: list[dict[str, Any]],
    seen_hashes: set[str],
    counts: dict[str, int],
) -> None:
    from datasets import load_dataset

    need = max(0, quota - counts["south_asian"])
    if need == 0:
        return
    print(f"[build_pilot] streaming south_asian fashion URLs (need={need})...", flush=True)
    scan_limit = max(300, min(3500, need * 8))
    by_class: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    ds = load_dataset("Harshtherocking/indian-fashion-ecommerce", split="train", streaming=True)
    for idx, ex in enumerate(ds):
        if idx >= scan_limit:
            break
        url = ex.get("image_url")
        cls = str(ex.get("class_label") or "unknown").strip().lower()
        if not url or not str(url).startswith("http"):
            continue
        by_class[cls].append((idx, str(url), cls))

    # Round-robin across garment classes for balanced saree/salwar/kurta/sherwani coverage
    ordered: list[tuple[int, str, str]] = []
    class_keys = sorted(by_class.keys())
    pos = 0
    while len(ordered) < need * 3 and class_keys:
        added = False
        for ck in class_keys:
            if pos < len(by_class[ck]):
                ordered.append(by_class[ck][pos])
                added = True
        if not added:
            break
        pos += 1

    got = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        batch_start = 0
        while got < need and batch_start < len(ordered):
            chunk = ordered[batch_start : batch_start + max(32, (need - got) * 2)]
            batch_start += len(chunk)
            futures = [pool.submit(_fetch_url_image, item) for item in chunk]
            for fut in as_completed(futures):
                if got >= need:
                    break
                idx, _url, cls, img = fut.result()
                if img is None:
                    continue
                image_id = f"sa_{idx:06d}"
                saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes, min_side=160)
                if saved:
                    _append_row(
                        fp,
                        {
                            "image_id": image_id,
                            **saved,
                            "bucket": "south_asian",
                            "sub_source": f"indian-fashion-ecommerce:{cls}",
                            "hint_tags": ["south_asian", cls],
                        },
                        rows,
                        counts,
                    )
                    got += 1

    # Top up from FairFace Indian slice if e-commerce URLs drop out
    if got < need:
        rem = need - got
        print(f"[build_pilot] south_asian URL shortfall={rem}; topping up from FairFace Indian...", flush=True)
        ds_ff = load_dataset("HuggingFaceM4/FairFace", "1.25", split="train", streaming=True)
        for idx, ex in enumerate(ds_ff):
            if rem <= 0:
                break
            if int(ex.get("race", -1)) != 1:  # 1 == Indian
                continue
            img = ex.get("image")
            if img is None:
                continue
            image_id = f"sa_ff_{idx:06d}"
            saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes)
            if saved:
                _append_row(
                    fp,
                    {
                        "image_id": image_id,
                        **saved,
                        "bucket": "south_asian",
                        "sub_source": "FairFace:Indian",
                        "hint_tags": ["south_asian", "fairface_topup"],
                    },
                    rows,
                    counts,
                )
                rem -= 1


def collect_anime(
    quota: int,
    images_dir: Path,
    fp: Any,
    rows: list[dict[str, Any]],
    seen_hashes: set[str],
    counts: dict[str, int],
) -> None:
    from datasets import load_dataset

    need = max(0, quota - counts["anime"])
    if need == 0:
        return
    need_male = max(1 if need >= 2 else 0, round(need * 0.36))
    need_female = need - need_male
    print(f"[build_pilot] streaming anime SFW (female={need_female}, male={need_male})...", flush=True)
    ds = load_dataset("latentcat/animesfw", split="train", streaming=True)
    max_scan = max(400, need * 15)
    for idx, ex in enumerate(ds):
        if (need_female == 0 and need_male == 0) or idx >= max_scan:
            break
        tags_raw = str(ex.get("tags") or "").lower()
        if any(bad in tags_raw for bad in NSFW_TAGS):
            continue
        tags = {t.strip() for t in tags_raw.split(",") if t.strip()}
        is_female = bool(tags & {"1girl", "2girls", "multiple_girls"})
        is_male_only = bool(tags & {"1boy", "2boys"}) and not any("girl" in t for t in tags)
        has_long_hair = "long hair" in tags or "long_hair" in tags
        if is_female and need_female > 0:
            sub = "female"
        elif is_male_only and need_male > 0:
            # Prefer long-haired male anime early when scanning has plenty of budget
            if not has_long_hair and idx < max_scan // 3 and need_male > 5:
                continue
            sub = "male_long_hair" if has_long_hair else "male"
        else:
            continue
        img = ex.get("image")
        if img is None:
            continue
        image_id = f"anime_{sub}_{idx:06d}"
        saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes)
        if saved:
            _append_row(
                fp,
                {
                    "image_id": image_id,
                    **saved,
                    "bucket": "anime",
                    "sub_source": f"latentcat/animesfw:{sub}",
                    "hint_tags": ["anime", sub],
                },
                rows,
                counts,
            )
            if sub == "female":
                need_female -= 1
            else:
                need_male -= 1


def collect_portraits_hardneg(
    quota: int,
    images_dir: Path,
    fp: Any,
    rows: list[dict[str, Any]],
    seen_hashes: set[str],
    counts: dict[str, int],
) -> None:
    from datasets import load_dataset

    need = max(0, quota - counts["portraits_hardneg"])
    if need == 0:
        return
    need_ff = need // 2
    need_celeba = need - need_ff
    print(f"[build_pilot] streaming portraits_hardneg (FairFace={need_ff}, CelebA={need_celeba})...", flush=True)

    if need_ff > 0:
        # FairFace race indices: 0..6, gender: 0=Male, 1=Female
        per_cell = max(1, (need_ff + 13) // 14)
        cell_counts: dict[tuple[int, int], int] = defaultdict(int)
        ds_ff = load_dataset("HuggingFaceM4/FairFace", "1.25", split="train", streaming=True)
        for idx, ex in enumerate(ds_ff):
            if need_ff <= 0:
                break
            g = int(ex.get("gender", -1))
            r = int(ex.get("race", -1))
            if g not in (0, 1) or r < 0:
                continue
            if cell_counts[(r, g)] >= per_cell and idx < 2000:
                continue
            img = ex.get("image")
            if img is None:
                continue
            gname = "male" if g == 0 else "female"
            image_id = f"ff_{gname}_r{r}_{idx:06d}"
            saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes)
            if saved:
                cell_counts[(r, g)] += 1
                _append_row(
                    fp,
                    {
                        "image_id": image_id,
                        **saved,
                        "bucket": "portraits_hardneg",
                        "sub_source": f"FairFace:{gname}_r{r}",
                        "hint_tags": ["portrait", gname],
                    },
                    rows,
                    counts,
                )
                need_ff -= 1

    if need_celeba > 0:
        need_long_m = max(1 if need_celeba >= 2 else 0, round(need_celeba * 0.6))
        need_other_c = need_celeba - need_long_m
        ds_c = load_dataset("flwrlabs/celeba", "img_align+identity+attr", split="train", streaming=True)
        for idx, ex in enumerate(ds_c):
            if need_long_m <= 0 and need_other_c <= 0:
                break
            is_male = bool(ex.get("Male", False))
            long_hint = any(bool(ex.get(k, False)) for k in ("Wavy_Hair", "Straight_Hair", "Bangs", "Wearing_Earrings"))
            if is_male and long_hint and need_long_m > 0:
                sub = "male_hair_hardneg"
            elif need_other_c > 0 and idx % 3 == 0:
                sub = "male_other" if is_male else "female_other"
            else:
                continue
            img = ex.get("image")
            if img is None:
                continue
            image_id = f"celeba_{sub}_{idx:06d}"
            saved = normalize_and_save_jpeg(img, images_dir, image_id, seen_hashes)
            if saved:
                _append_row(
                    fp,
                    {
                        "image_id": image_id,
                        **saved,
                        "bucket": "portraits_hardneg",
                        "sub_source": f"flwrlabs/celeba:{sub}",
                        "hint_tags": ["portrait", sub],
                    },
                    rows,
                    counts,
                )
                if sub == "male_hair_hardneg":
                    need_long_m -= 1
                else:
                    need_other_c -= 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unit 2 Step 1: Build GazeWard pilot dataset")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--target-total", type=int, default=3000)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--exclude-hashes-file", type=Path, default=None)
    p.add_argument("--custom-quotas", type=str, default=None, help="JSON object overriding per-bucket quotas")
    return p.parse_args()


def _resolve_quotas(target_total: int, custom_quotas: str | None) -> dict[str, int]:
    base = compute_quotas(target_total)
    if not custom_quotas:
        return base
    parsed = json.loads(custom_quotas)
    if not isinstance(parsed, dict):
        raise ValueError("--custom-quotas must be a JSON object")
    out = {k: 0 for k in base}
    for k, v in parsed.items():
        if k not in out:
            raise ValueError(f"Unknown bucket in --custom-quotas: {k}")
        out[k] = max(0, int(v))
    return out


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    images_dir = args.out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "pilot_manifest.jsonl"

    quotas = _resolve_quotas(args.target_total, args.custom_quotas)
    rows, seen_hashes, counts = load_existing_manifest(manifest_path)
    excluded_loaded = 0
    if args.exclude_hashes_file and args.exclude_hashes_file.exists():
        for ln in args.exclude_hashes_file.read_text(encoding="utf-8").splitlines():
            h = ln.strip()
            if h and h not in seen_hashes:
                seen_hashes.add(h)
                excluded_loaded += 1
    print(
        f"[build_pilot] target_total={sum(quotas.values())} quotas={quotas} "
        f"existing={len(rows)} excluded_hashes={excluded_loaded}",
        flush=True,
    )

    with manifest_path.open("a", encoding="utf-8") as fp:
        collect_coco(quotas["coco_people"], quotas["coco_bg_neg"], images_dir, fp, rows, seen_hashes, counts)
        collect_hijab_abaya(quotas["hijab_abaya"], images_dir, fp, rows, seen_hashes, counts)
        collect_south_asian(quotas["south_asian"], images_dir, fp, rows, seen_hashes, counts)
        collect_anime(quotas["anime"], images_dir, fp, rows, seen_hashes, counts)
        collect_portraits_hardneg(quotas["portraits_hardneg"], images_dir, fp, rows, seen_hashes, counts)
        fp.flush()

    print(f"[build_pilot] DONE total={len(rows)} counts={dict(counts)}", flush=True)
    # Flush and exit immediately so HF streaming background HTTP threads cannot stall shutdown.
    import os
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
