"""Unit 2 Step 3: Label Set-of-Mark masks with Qwen/Qwen3.5-27B-FP8 (vLLM) & export COCO/Parquet/Audit HTML.

Locked A2 class schema (aligned with models/manifest.schema.json):
  0: female_non_modest (policy_tier: standard) -> blurred in Strict & Standard
  1: female_modest     (policy_tier: strict)   -> blurred in Strict, unblurred in Standard
  2: male              (policy_tier: ignore)   -> kept unblurred (includes long-haired men)
  other -> dropped from foreground annotations
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

CATEGORIES = [
    {"id": 0, "name": "female_non_modest", "supercategory": "standard"},
    {"id": 1, "name": "female_modest", "supercategory": "strict"},
    {"id": 2, "name": "male", "supercategory": "ignore"},
]
LABEL_TO_ID = {c["name"]: c["id"] for c in CATEGORIES}
VALID_LABELS = set(LABEL_TO_ID.keys()) | {"other"}

CLASS_COLORS_RGB = {
    "female_non_modest": (240, 100, 100),  # --gw-error dark
    "female_modest": (227, 164, 59),       # --gw-warn dark
    "male": (53, 176, 157),                # --gw-accent dark
    "other": (148, 160, 176),
}
SOM_COLORS = [
    (255, 80, 80),
    (50, 210, 170),
    (255, 190, 60),
    (110, 170, 255),
    (220, 110, 255),
    (255, 135, 60),
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_som_image(image_pil: Image.Image, instances: list[dict[str, Any]], max_side: int = 768) -> Image.Image:
    """Draw crisp numbered Set-of-Mark boxes [1]..[N] for VLM semantic classification."""
    img = image_pil.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    nw, nh = img.size
    draw = ImageDraw.Draw(img)
    font = _load_font(max(13, min(20, int(min(nw, nh) * 0.04))))

    for inst in instances:
        idx = int(inst["id"])
        bx, by, bw, bh = inst["bbox"]
        x1 = max(0, min(nw - 2, round(bx * scale)))
        y1 = max(0, min(nh - 2, round(by * scale)))
        x2 = max(x1 + 1, min(nw - 1, round((bx + bw) * scale)))
        y2 = max(y1 + 1, min(nh - 1, round((by + bh) * scale)))
        color = SOM_COLORS[(idx - 1) % len(SOM_COLORS)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        tag = f"[{idx}]"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        px = max(0, min(nw - tw - 8, x1))
        py = max(0, min(nh - th - 6, y1))
        draw.rectangle([px, py, px + tw + 6, py + th + 4], fill=(12, 15, 20), outline=color, width=1)
        draw.text((px + 3, py + 1), tag, fill=(255, 255, 255), font=font)
    return img


def build_rubric_prompt(num_instances: int, bucket: str = "") -> str:
    del bucket  # Intentionally unused: source names bias VLM predictions on edge cases.
    ids_str = ", ".join(str(i) for i in range(1, num_instances + 1))
    return (
        f"You are labeling {num_instances} numbered bounding boxes [{ids_str}] in this image.\n"
        "Judge strictly from what is visually inside each box. Classify EACH numbered box using this rubric:\n"
        '- "female_non_modest": ANY female person (real photo or anime/stylized) with ANY visible or uncovered '
        "head hair (even if wearing an abaya, robe, coat, or loose dress), bare arms/shoulders/legs, "
        "OR tight/form-fitting/revealing clothing. NEVER label uncovered hair as female_modest.\n"
        '- "female_modest": female person (real or anime/stylized) ONLY when head/hair is fully covered '
        "(e.g., hijab, niqab, headscarf, or hood hiding hair) AND arms and legs are loosely covered.\n"
        '- "male": ANY male person (real or anime/stylized), including men with long hair '
        "(set long_hair_male=true if a male has long/shoulder-length hair).\n"
        '- "other": flat garment photo, dress on a hanger or mannequin, headless torso or neck stump, '
        "garment-only product collage or cutout with no living human wearing it, statue, doll, background object, "
        "or false positive with no actual person. A living human person must be present for female_non_modest, "
        "female_modest, or male.\n\n"
        "Respond with ONLY a compact single-line JSON array (no newlines, no indentation, no prose, no markdown fences), one object per ID:\n"
        '[{"id":1,"label":"female_non_modest","style":"real","long_hair_male":false,"confidence":0.95}]'
    )


def _normalize_label(raw: Any) -> str:
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if val in VALID_LABELS:
        return val
    if "modest" in val and "non" not in val:
        return "female_modest"
    if "female" in val or "woman" in val or "girl" in val:
        return "female_non_modest"
    if "male" in val or "man" in val or "boy" in val:
        return "male"
    return "other"


def parse_qwen_response(text: str, valid_ids: set[int]) -> list[dict[str, Any]]:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    parsed: Any = None
    for candidate in (cleaned,):
        try:
            parsed = json.loads(candidate)
            break
        except Exception:
            pass
    if parsed is None:
        m = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None
    if parsed is None:
        m_obj = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m_obj:
            try:
                obj = json.loads(m_obj.group(0))
                parsed = [obj]
            except Exception:
                parsed = None

    if isinstance(parsed, dict):
        parsed = parsed.get("items") or parsed.get("labels") or [parsed]
    if not isinstance(parsed, list):
        return []

    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            iid = int(item.get("id"))
        except Exception:
            continue
        if iid not in valid_ids or iid in seen:
            continue
        seen.add(iid)
        label = _normalize_label(item.get("label"))
        style = str(item.get("style") or "real").strip().lower()
        if style not in ("real", "anime"):
            style = "real"
        long_hair_male = bool(item.get("long_hair_male", False)) and label == "male"
        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
        except Exception:
            conf = 0.5
        out.append(
            {
                "id": iid,
                "label": label,
                "style": style,
                "long_hair_male": long_hair_male,
                "confidence": round(conf, 3),
            }
        )
    return out


def _primary_class(inst_labels: list[dict[str, Any]]) -> str:
    labels = [x["label"] for x in inst_labels if x["label"] in LABEL_TO_ID]
    if not labels:
        return "background"
    for prio in ("female_modest", "female_non_modest", "male"):
        if prio in labels:
            return prio
    return "background"


def export_coco_and_parquet(
    manifest_rows: list[dict[str, Any]],
    mask_map: dict[str, dict[str, Any]],
    label_map: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
    teacher_used: str = "unknown",
    qwen_model: str = "Qwen/Qwen3.5-27B-FP8",
) -> dict[str, Any]:
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    parquet_records: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    long_hair_male_count = 0
    dropped_other_count = 0
    bg_images = 0

    for mrow in manifest_rows:
        image_id = mrow["image_id"]
        lbls = label_map.get(image_id, [])
        pcls = _primary_class(lbls)
        strata[(mrow["bucket"], pcls)].append(mrow)
        bucket_counts[mrow["bucket"]] += 1

    train_ids: set[str] = set()
    val_ids: set[str] = set()
    for _key, group in sorted(strata.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_val = round(len(shuffled) * val_ratio) if len(shuffled) >= 2 else 0
        for i, item in enumerate(shuffled):
            if i < n_val:
                val_ids.add(item["image_id"])
            else:
                train_ids.add(item["image_id"])

    def make_coco() -> dict[str, Any]:
        return {"images": [], "annotations": [], "categories": CATEGORIES}

    train_coco = make_coco()
    val_coco = make_coco()
    img_num = 1
    ann_num = 1

    for mrow in manifest_rows:
        image_id = mrow["image_id"]
        split = "val" if image_id in val_ids else "train"
        target_coco = val_coco if split == "val" else train_coco
        mrec = mask_map.get(image_id, {"width": mrow["width"], "height": mrow["height"], "instances": []})
        lbl_by_id = {int(x["id"]): x for x in label_map.get(image_id, [])}

        target_coco["images"].append(
            {
                "id": img_num,
                "file_name": mrow["file_name"],
                "width": int(mrec.get("width", mrow["width"])),
                "height": int(mrec.get("height", mrow["height"])),
                "bucket": mrow["bucket"],
                "sub_source": mrow.get("sub_source", ""),
            }
        )
        kept_here = 0
        for inst in mrec.get("instances", []):
            iid = int(inst["id"])
            lbl = lbl_by_id.get(iid)
            if not lbl:
                continue
            name = lbl["label"]
            if name not in LABEL_TO_ID:
                dropped_other_count += 1
                continue
            cat_id = LABEL_TO_ID[name]
            class_counts[name] += 1
            if lbl.get("long_hair_male"):
                long_hair_male_count += 1
            target_coco["annotations"].append(
                {
                    "id": ann_num,
                    "image_id": img_num,
                    "category_id": cat_id,
                    "bbox": inst["bbox"],
                    "segmentation": inst["segmentation"],
                    "area": inst["area"],
                    "iscrowd": 0,
                    "score": inst.get("score", 1.0),
                    "style": lbl.get("style", "real"),
                    "long_hair_male": bool(lbl.get("long_hair_male", False)),
                    "qwen_confidence": float(lbl.get("confidence", 0.5)),
                }
            )
            parquet_records.append(
                {
                    "image_id": image_id,
                    "file_name": mrow["file_name"],
                    "split": split,
                    "bucket": mrow["bucket"],
                    "sub_source": mrow.get("sub_source", ""),
                    "instance_id": iid,
                    "category_id": cat_id,
                    "label": name,
                    "style": lbl.get("style", "real"),
                    "long_hair_male": bool(lbl.get("long_hair_male", False)),
                    "qwen_confidence": float(lbl.get("confidence", 0.5)),
                    "area": float(inst["area"]),
                    "bbox_x": float(inst["bbox"][0]),
                    "bbox_y": float(inst["bbox"][1]),
                    "bbox_w": float(inst["bbox"][2]),
                    "bbox_h": float(inst["bbox"][3]),
                }
            )
            ann_num += 1
            kept_here += 1
        if kept_here == 0:
            bg_images += 1
        img_num += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot_train_coco.json").write_text(json.dumps(train_coco), encoding="utf-8")
    (out_dir / "pilot_val_coco.json").write_text(json.dumps(val_coco), encoding="utf-8")

    schema = pa.schema(
        [
            ("image_id", pa.string()),
            ("file_name", pa.string()),
            ("split", pa.string()),
            ("bucket", pa.string()),
            ("sub_source", pa.string()),
            ("instance_id", pa.int32()),
            ("category_id", pa.int32()),
            ("label", pa.string()),
            ("style", pa.string()),
            ("long_hair_male", pa.bool_()),
            ("qwen_confidence", pa.float32()),
            ("area", pa.float32()),
            ("bbox_x", pa.float32()),
            ("bbox_y", pa.float32()),
            ("bbox_w", pa.float32()),
            ("bbox_h", pa.float32()),
        ]
    )
    table = pa.Table.from_pylist(parquet_records, schema=schema) if parquet_records else schema.empty_table()
    pq.write_table(table, out_dir / "pilot_labels.parquet")

    stats = {
        "schema_version": 1,
        "mask_teacher": teacher_used,
        "label_teacher": qwen_model,
        "total_images": len(manifest_rows),
        "train_images": len(train_coco["images"]),
        "val_images": len(val_coco["images"]),
        "train_annotations": len(train_coco["annotations"]),
        "val_annotations": len(val_coco["annotations"]),
        "background_images_zero_fg": bg_images,
        "dropped_other_instances": dropped_other_count,
        "long_hair_male_instances": long_hair_male_count,
        "class_counts": dict(class_counts),
        "bucket_counts": dict(bucket_counts),
    }
    (out_dir / "unit2_pilot_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _render_audit_card(
    image_path: Path,
    instances: list[dict[str, Any]],
    lbl_by_id: dict[int, dict[str, Any]],
    dst_path: Path,
    max_side: int = 560,
) -> list[str]:
    base = Image.open(image_path).convert("RGB")
    w, h = base.size
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        base = base.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    tdraw = ImageDraw.Draw(base)
    font = _load_font(12)
    tags: list[str] = []

    for inst in instances:
        iid = int(inst["id"])
        lbl = lbl_by_id.get(iid, {"label": "other"})
        name = lbl["label"]
        color = CLASS_COLORS_RGB.get(name, (148, 160, 176))
        tags.append(name)
        if lbl.get("long_hair_male"):
            tags.append("long_hair_male")
        for poly in inst.get("segmentation", []):
            pts = [(poly[i] * scale, poly[i + 1] * scale) for i in range(0, len(poly) - 1, 2)]
            if len(pts) >= 3:
                odraw.polygon(pts, fill=(*color, 72), outline=(*color, 220))
        bx, by, bw, bh = inst["bbox"]
        x1, y1 = max(0, round(bx * scale)), max(0, round(by * scale))
        x2, y2 = min(base.size[0] - 1, round((bx + bw) * scale)), min(base.size[1] - 1, round((by + bh) * scale))
        odraw.rectangle([x1, y1, x2, y2], outline=(*color, 240), width=2)

    merged = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    tdraw = ImageDraw.Draw(merged)
    for inst in instances:
        iid = int(inst["id"])
        lbl = lbl_by_id.get(iid, {"label": "other"})
        name = lbl["label"]
        short = {"female_non_modest": "FNM", "female_modest": "FM", "male": "M", "other": "OTH"}.get(name, name)
        if lbl.get("long_hair_male"):
            short = "M-LH"
        color = CLASS_COLORS_RGB.get(name, (148, 160, 176))
        bx, by, _, _ = inst["bbox"]
        px = max(0, min(merged.size[0] - 46, round(bx * scale)))
        py = max(0, min(merged.size[1] - 18, round(by * scale)))
        tdraw.rectangle([px, py, px + 44, py + 16], fill=(12, 15, 20), outline=color, width=1)
        tdraw.text((px + 4, py + 1), f"{iid}:{short}", fill=(255, 255, 255), font=font)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(dst_path, format="JPEG", quality=88)
    return sorted(set(tags)) if tags else ["background"]


def build_audit_gallery(
    manifest_rows: list[dict[str, Any]],
    mask_map: dict[str, dict[str, Any]],
    label_map: dict[str, list[dict[str, Any]]],
    images_dir: Path | dict[str, Path],
    out_dir: Path,
    stats: dict[str, Any],
    *,
    per_bucket: int = 16,
    max_cards: int = 96,
    seed: int = 42,
    title: str = "GazeWard Unit 2 Pilot — Pseudo-Label Visual Audit",
    out_filename: str = "unit2_pilot_audit.html",
) -> Path:
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest_rows:
        img_path = images_dir[row["image_id"]] if isinstance(images_dir, dict) else (images_dir / row["file_name"])
        if img_path.exists():
            by_bucket[row["bucket"]].append(row)

    bucket_pools: list[list[dict[str, Any]]] = []
    for _bucket, group in sorted(by_bucket.items()):
        # Prioritize long_hair_male and female_modest examples so edge cases show up in audit
        prioritized = sorted(
            group,
            key=lambda r: (
                0
                if any(x.get("long_hair_male") for x in label_map.get(r["image_id"], []))
                else 1
                if any(x["label"] == "female_modest" for x in label_map.get(r["image_id"], []))
                else 2,
                rng.random(),
            ),
        )
        bucket_pools.append(prioritized[:per_bucket])

    # Interleave round-robin across buckets so the default "All" view shows every bucket immediately.
    selected: list[dict[str, Any]] = []
    max_len = max((len(p) for p in bucket_pools), default=0)
    for i in range(max_len):
        for pool in bucket_pools:
            if i < len(pool):
                selected.append(pool[i])
                if len(selected) >= max_cards:
                    break
        if len(selected) >= max_cards:
            break

    samples_dir = out_dir / "audit_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    cards_html: list[str] = []
    for row in selected:
        image_id = row["image_id"]
        mrec = mask_map.get(image_id, {"instances": []})
        lbl_list = label_map.get(image_id, [])
        lbl_by_id = {int(x["id"]): x for x in lbl_list}
        img_path = images_dir[image_id] if isinstance(images_dir, dict) else (images_dir / row["file_name"])
        dst = samples_dir / f"{image_id}.jpg"
        tags = _render_audit_card(img_path, mrec.get("instances", []), lbl_by_id, dst)
        tag_attr = " ".join(tags)
        badges = "".join(
            f"<span class='tag t-{html.escape(t)}'>{html.escape(t)}</span>" for t in tags
        )
        cards_html.append(
            f"<article class='card' data-bucket='{html.escape(row['bucket'])}' data-tags='{html.escape(tag_attr)}'>"
            f"<img src='audit_samples/{html.escape(image_id)}.jpg' alt='{html.escape(image_id)}' />"
            f"<div class='meta'><div class='id mono'>{html.escape(image_id)}</div>"
            f"<div class='sub'>{html.escape(row['bucket'])} &middot; {html.escape(row.get('sub_source',''))}</div>"
            f"<div class='tags'>{badges}</div></div></article>"
        )

    cc = stats.get("class_counts", {})
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --gw-bg:#121417; --gw-surface:#1B1F24; --gw-surface-alt:#232931;
    --gw-text:#EEF2F6; --gw-text-muted:#94A0B0; --gw-accent:#35B09D;
    --gw-border:#2E3640; --gw-error:#F06464; --gw-warn:#E3A43B; --gw-success:#3CC47A;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:"Segoe UI Variable","Segoe UI",system-ui,sans-serif; background:var(--gw-bg); color:var(--gw-text); font-size:13px; }}
  .wrap {{ max-width:1360px; margin:0 auto; padding:20px 20px 48px; }}
  h1 {{ font-size:20px; margin:0 0 4px; }}
  .subhead {{ color:var(--gw-text-muted); margin-bottom:14px; font-size:12px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:14px; }}
  .stat {{ background:var(--gw-surface); border:1px solid var(--gw-border); border-radius:8px; padding:10px 12px; }}
  .stat-k {{ color:var(--gw-text-muted); font-size:11px; }}
  .stat-v {{ font-family:"Cascadia Mono",Consolas,monospace; font-size:19px; font-weight:600; }}
  .filters {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:16px; }}
  button.pill {{ background:var(--gw-surface); color:var(--gw-text); border:1px solid var(--gw-border); border-radius:999px; padding:6px 12px; cursor:pointer; font-size:12px; }}
  button.pill.active {{ background:var(--gw-accent); color:#0C0F14; border-color:var(--gw-accent); font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(240px,1fr)); gap:12px; }}
  .card {{ background:var(--gw-surface); border:1px solid var(--gw-border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }}
  .card img {{ width:100%; height:220px; object-fit:contain; background:#0C0F14; display:block; }}
  .meta {{ padding:8px 10px; }}
  .id {{ font-size:11px; color:var(--gw-text); word-break:break-all; }}
  .sub {{ font-size:11px; color:var(--gw-text-muted); margin:2px 0 6px; }}
  .tags {{ display:flex; flex-wrap:wrap; gap:4px; }}
  .tag {{ font-size:10px; font-weight:600; padding:2px 6px; border-radius:999px; background:var(--gw-surface-alt); }}
  .t-female_non_modest {{ background:rgba(240,100,100,.2); color:var(--gw-error); }}
  .t-female_modest {{ background:rgba(227,164,59,.2); color:var(--gw-warn); }}
  .t-male {{ background:rgba(53,176,157,.2); color:var(--gw-accent); }}
  .t-long_hair_male {{ background:rgba(60,196,122,.22); color:var(--gw-success); }}
  .mono {{ font-family:"Cascadia Mono",Consolas,monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <div class="subhead">Mask teacher: <span class="mono">{html.escape(str(stats.get("mask_teacher")))}</span> &middot; Label teacher: <span class="mono">{html.escape(str(stats.get("label_teacher")))}</span> &middot; Legend: <span style="color:var(--gw-error)">FNM=female_non_modest</span>, <span style="color:var(--gw-warn)">FM=female_modest</span>, <span style="color:var(--gw-accent)">M=male</span>, <span style="color:var(--gw-success)">M-LH=long_hair_male</span></div>
  <div class="stats">
    <div class="stat"><div class="stat-k">Total Images</div><div class="stat-v">{stats.get("total_images", 0)}</div></div>
    <div class="stat"><div class="stat-k">female_non_modest</div><div class="stat-v" style="color:var(--gw-error)">{cc.get("female_non_modest", 0)}</div></div>
    <div class="stat"><div class="stat-k">female_modest</div><div class="stat-v" style="color:var(--gw-warn)">{cc.get("female_modest", 0)}</div></div>
    <div class="stat"><div class="stat-k">male (neg)</div><div class="stat-v" style="color:var(--gw-accent)">{cc.get("male", 0)}</div></div>
    <div class="stat"><div class="stat-k">long_hair_male</div><div class="stat-v" style="color:var(--gw-success)">{stats.get("long_hair_male_instances", 0)}</div></div>
    <div class="stat"><div class="stat-k">Background (0 fg)</div><div class="stat-v">{stats.get("background_images_zero_fg", 0)}</div></div>
  </div>
  <div class="filters" id="filters">
    <button class="pill active" data-filter="all">All (<span id="shown-count">{len(cards_html)}</span>)</button>
    <button class="pill" data-filter="tag:female_non_modest">female_non_modest</button>
    <button class="pill" data-filter="tag:female_modest">female_modest</button>
    <button class="pill" data-filter="tag:male">male</button>
    <button class="pill" data-filter="tag:long_hair_male">long_hair_male</button>
    <button class="pill" data-filter="tag:background">background</button>
    <button class="pill" data-filter="bucket:hijab_abaya">hijab_abaya</button>
    <button class="pill" data-filter="bucket:south_asian">south_asian</button>
    <button class="pill" data-filter="bucket:anime">anime</button>
    <button class="pill" data-filter="bucket:portraits_hardneg">portraits_hardneg</button>
    <button class="pill" data-filter="bucket:coco_people">coco_people</button>
  </div>
  <div class="grid" id="grid">{"".join(cards_html)}</div>
</div>
<script>
const pills = [...document.querySelectorAll('.pill')];
const cards = [...document.querySelectorAll('.card')];
const shownCount = document.getElementById('shown-count');
for (const btn of pills) {{
  btn.addEventListener('click', () => {{
    pills.forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.filter;
    let shown = 0;
    for (const c of cards) {{
      const tags = (c.dataset.tags || '').split(' ');
      const bucket = c.dataset.bucket || '';
      const ok = f === 'all' || (f.startsWith('tag:') && tags.includes(f.slice(4))) || (f.startsWith('bucket:') && bucket === f.slice(7));
      c.style.display = ok ? '' : 'none';
      if (ok) shown++;
    }}
    shownCount.textContent = String(shown);
  }});
}}
</script>
</body>
</html>
"""
    audit_path = out_dir / out_filename
    audit_path.write_text(html_doc, encoding="utf-8")
    return audit_path


def load_latest_labels(labels_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load qwen_labels.jsonl keeping the latest valid record per image_id."""
    existing: dict[str, list[dict[str, Any]]] = {}
    if labels_path.exists():
        for ln in labels_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if "image_id" in rec and isinstance(rec.get("labels"), list):
                existing[rec["image_id"]] = rec["labels"]
    return existing


def load_relabel_ids(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


def run_vllm_labeling(
    manifest_rows: list[dict[str, Any]],
    mask_map: dict[str, dict[str, Any]],
    images_dir: Path,
    labels_path: Path,
    *,
    model_name: str,
    batch_size: int,
    max_model_len: int,
    dtype: str = "auto",
    enforce_eager: bool = False,
    limit_pending: int = 0,
    relabel_ids: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    existing = load_latest_labels(labels_path)
    force_ids = relabel_ids or set()
    pending = [
        r for r in manifest_rows
        if (r["image_id"] not in existing or r["image_id"] in force_ids)
        and len(mask_map.get(r["image_id"], {}).get("instances", [])) > 0
    ]
    if limit_pending > 0:
        pending = pending[:limit_pending]
    print(
        f"[label_qwen] backend=vllm existing={len(existing)} pending_with_masks={len(pending)} "
        f"model={model_name} enforce_eager={enforce_eager}",
        flush=True,
    )
    if not pending:
        return existing, {"parse_ok": 0, "parse_total": 0, "parse_rate": 1.0}

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.88,
        "max_model_len": max_model_len,
        "limit_mm_per_prompt": {"image": 1},
        "trust_remote_code": True,
        "enforce_eager": enforce_eager,
    }
    if dtype != "auto":
        llm_kwargs["dtype"] = dtype
    if "awq" in model_name.lower():
        major_sm = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        if major_sm >= 8:
            llm_kwargs["quantization"] = "awq_marlin"
        else:
            llm_kwargs["quantization"] = "awq"
            llm_kwargs["dtype"] = "half"
        try:
            llm = LLM(**llm_kwargs)
        except Exception as exc:
            print(f"[label_qwen] {llm_kwargs.get('quantization')} init failed ({exc}); retrying auto quantization...", flush=True)
            llm_kwargs.pop("quantization", None)
            llm = LLM(**llm_kwargs)
    else:
        llm = LLM(**llm_kwargs)
    sampling = SamplingParams(temperature=0.0, max_tokens=1024)

    parse_ok = 0
    parse_total = 0
    t0 = time.perf_counter()
    with labels_path.open("a", encoding="utf-8") as fp:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            reqs: list[dict[str, Any]] = []
            meta: list[tuple[str, list[dict[str, Any]]]] = []
            for row in chunk:
                image_id = row["image_id"]
                insts = mask_map[image_id]["instances"]
                img = Image.open(images_dir / row["file_name"]).convert("RGB")
                som = render_som_image(img, insts, max_side=768)
                prompt_text = build_rubric_prompt(len(insts), row["bucket"])
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": som},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
                try:
                    formatted = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                reqs.append({"prompt": formatted, "multi_modal_data": {"image": som}})
                meta.append((image_id, insts))

            outputs = llm.generate(reqs, sampling_params=sampling)
            for (image_id, insts), out in zip(meta, outputs):
                raw_txt = out.outputs[0].text if out.outputs else ""
                valid_ids = {int(i["id"]) for i in insts}
                parsed = parse_qwen_response(raw_txt, valid_ids)
                parse_total += 1
                if parsed:
                    parse_ok += 1
                existing[image_id] = parsed
                fp.write(json.dumps({"image_id": image_id, "labels": parsed, "raw": raw_txt[:400]}) + "\n")
            fp.flush()
            dt = time.perf_counter() - t0
            done_n = min(start + batch_size, len(pending))
            print(
                f"[label_qwen] batch {done_n}/{len(pending)} | parse_rate={parse_ok/max(1,parse_total):.3f} | "
                f"rate={done_n/max(0.01,dt):.2f} img/s | elapsed={dt:.1f}s",
                flush=True,
            )

    rate = parse_ok / max(1, parse_total)
    return existing, {"parse_ok": parse_ok, "parse_total": parse_total, "parse_rate": round(rate, 4)}


def run_transformers_4bit_labeling(
    manifest_rows: list[dict[str, Any]],
    mask_map: dict[str, dict[str, Any]],
    images_dir: Path,
    labels_path: Path,
    *,
    model_name: str,
    batch_size: int,
    dtype: str = "auto",
    limit_pending: int = 0,
    relabel_ids: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    existing = load_latest_labels(labels_path)
    force_ids = relabel_ids or set()
    pending = [
        r for r in manifest_rows
        if (r["image_id"] not in existing or r["image_id"] in force_ids)
        and len(mask_map.get(r["image_id"], {}).get("instances", [])) > 0
    ]
    if limit_pending > 0:
        pending = pending[:limit_pending]
    print(
        f"[label_qwen] backend=transformers-4bit existing={len(existing)} pending_with_masks={len(pending)} model={model_name}",
        flush=True,
    )
    if not pending:
        return existing, {"parse_ok": 0, "parse_total": 0, "parse_rate": 1.0}

    compute_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None and processor.tokenizer.eos_token_id is not None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
        ).eval()
    except Exception as exc:
        print(f"[label_qwen] AutoModelForImageTextToText fallback ({exc}); trying Qwen3_5ForConditionalGeneration...", flush=True)
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
        ).eval()

    parse_ok = 0
    parse_total = 0
    t0 = time.perf_counter()
    with labels_path.open("a", encoding="utf-8") as fp:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            texts: list[str] = []
            images: list[Image.Image] = []
            meta: list[tuple[str, list[dict[str, Any]]]] = []
            for row in chunk:
                image_id = row["image_id"]
                insts = mask_map[image_id]["instances"]
                img = Image.open(images_dir / row["file_name"]).convert("RGB")
                som = render_som_image(img, insts, max_side=640)
                prompt_text = build_rubric_prompt(len(insts), row["bucket"])
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": som},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
                try:
                    formatted = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                texts.append(formatted)
                images.append(som)
                meta.append((image_id, insts))

            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
            prompt_len = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            gen_trim = gen_ids[:, prompt_len:]
            decoded = processor.batch_decode(gen_trim, skip_special_tokens=True)

            for (image_id, insts), raw_txt in zip(meta, decoded):
                valid_ids = {int(i["id"]) for i in insts}
                parsed = parse_qwen_response(raw_txt, valid_ids)
                parse_total += 1
                if parsed:
                    parse_ok += 1
                existing[image_id] = parsed
                fp.write(json.dumps({"image_id": image_id, "labels": parsed, "raw": raw_txt[:400]}) + "\n")
            fp.flush()
            dt = time.perf_counter() - t0
            done_n = min(start + batch_size, len(pending))
            print(
                f"[label_qwen] batch {done_n}/{len(pending)} | parse_rate={parse_ok/max(1,parse_total):.3f} | "
                f"rate={done_n/max(0.01,dt):.2f} img/s | elapsed={dt:.1f}s",
                flush=True,
            )

    rate = parse_ok / max(1, parse_total)
    return existing, {"parse_ok": parse_ok, "parse_total": parse_total, "parse_rate": round(rate, 4)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unit 2 Step 3: Qwen3.5 labeling & export")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-27B-FP8")
    p.add_argument("--backend", choices=["vllm", "transformers-4bit"], default="vllm")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--limit-pending", type=int, default=0)
    p.add_argument("--skip-vllm", action="store_true")
    p.add_argument("--labels-jsonl", type=Path, default=None)
    p.add_argument("--relabel-ids-file", type=Path, default=None)
    p.add_argument("--per-bucket-audit", type=int, default=16)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    manifest_rows = [
        json.loads(ln)
        for ln in (args.work_dir / "pilot_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    mask_map: dict[str, dict[str, Any]] = {}
    for ln in (args.work_dir / "masks.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            mask_map[rec["image_id"]] = rec

    meta_path = args.work_dir / "masks_meta.json"
    teacher_used = json.loads(meta_path.read_text(encoding="utf-8")).get("teacher_used", "unknown") if meta_path.exists() else "unknown"
    images_dir = args.work_dir / "images"
    labels_path = args.labels_jsonl or (args.work_dir / "qwen_labels.jsonl")
    relabel_ids = load_relabel_ids(args.relabel_ids_file)
    if relabel_ids:
        print(f"[label_qwen] forcing relabel for {len(relabel_ids)} ids from {args.relabel_ids_file}", flush=True)

    if args.skip_vllm:
        label_map = load_latest_labels(labels_path)
        parse_info = {"parse_ok": len(label_map), "parse_total": len(label_map), "parse_rate": 1.0}
    elif args.backend == "transformers-4bit":
        label_map, parse_info = run_transformers_4bit_labeling(
            manifest_rows,
            mask_map,
            images_dir,
            labels_path,
            model_name=args.model,
            batch_size=args.batch_size,
            dtype=args.dtype,
            limit_pending=args.limit_pending,
            relabel_ids=relabel_ids,
        )
    else:
        label_map, parse_info = run_vllm_labeling(
            manifest_rows,
            mask_map,
            images_dir,
            labels_path,
            model_name=args.model,
            batch_size=args.batch_size,
            max_model_len=args.max_model_len,
            dtype=args.dtype,
            enforce_eager=args.enforce_eager,
            limit_pending=args.limit_pending,
            relabel_ids=relabel_ids,
        )

    stats = export_coco_and_parquet(
        manifest_rows,
        mask_map,
        label_map,
        args.work_dir,
        teacher_used=teacher_used,
        qwen_model=args.model,
    )
    stats["qwen_parse"] = parse_info
    (args.work_dir / "unit2_pilot_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    audit_path = build_audit_gallery(
        manifest_rows,
        mask_map,
        label_map,
        images_dir,
        args.work_dir,
        stats,
        per_bucket=args.per_bucket_audit,
    )
    print(f"[label_qwen] STATS: {json.dumps(stats)}", flush=True)
    print(f"[label_qwen] AUDIT_HTML: {audit_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
