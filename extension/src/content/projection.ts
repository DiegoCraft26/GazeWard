export interface NormalizedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  if (v < 0) return 0;
  if (v > 1) return 1;
  return v;
}

function parseAxisPosition(token: string | undefined, axis: "x" | "y"): number {
  if (!token) return 0.5;
  const t = token.trim().toLowerCase();
  if (t === "center") return 0.5;
  if (axis === "x") {
    if (t === "left") return 0;
    if (t === "right") return 1;
  } else {
    if (t === "top") return 0;
    if (t === "bottom") return 1;
  }
  if (t.endsWith("%")) {
    const pct = Number.parseFloat(t.slice(0, -1));
    if (Number.isFinite(pct)) return pct / 100;
  }
  return 0.5;
}

function parseObjectPosition(raw: string): { posX: number; posY: number } {
  const parts = raw.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return { posX: 0.5, posY: 0.5 };
  if (parts.length === 1) {
    const p0 = parts[0]?.toLowerCase() ?? "center";
    if (p0 === "top" || p0 === "bottom") {
      return { posX: 0.5, posY: parseAxisPosition(p0, "y") };
    }
    return { posX: parseAxisPosition(p0, "x"), posY: 0.5 };
  }
  return {
    posX: parseAxisPosition(parts[0], "x"),
    posY: parseAxisPosition(parts[1], "y"),
  };
}

export function projectNormalizedBox(
  box: NormalizedBox,
  natW: number,
  natH: number,
  boxW: number,
  boxH: number,
  objectFit: string,
  objectPosition = "50% 50%",
): NormalizedBox | null {
  const fit = objectFit.trim().toLowerCase();
  if (
    fit === "fill" ||
    !fit ||
    natW <= 0 ||
    natH <= 0 ||
    boxW <= 0 ||
    boxH <= 0
  ) {
    const x1 = clamp01(box.x1);
    const y1 = clamp01(box.y1);
    const x2 = clamp01(box.x2);
    const y2 = clamp01(box.y2);
    if (x2 <= x1 || y2 <= y1) return null;
    return { x1, y1, x2, y2 };
  }

  let scale = 1;
  if (fit === "cover") {
    scale = Math.max(boxW / natW, boxH / natH);
  } else if (fit === "contain") {
    scale = Math.min(boxW / natW, boxH / natH);
  } else if (fit === "scale-down") {
    scale = Math.min(1, boxW / natW, boxH / natH);
  } else if (fit === "none") {
    scale = 1;
  } else {
    const x1 = clamp01(box.x1);
    const y1 = clamp01(box.y1);
    const x2 = clamp01(box.x2);
    const y2 = clamp01(box.y2);
    if (x2 <= x1 || y2 <= y1) return null;
    return { x1, y1, x2, y2 };
  }

  const rw = natW * scale;
  const rh = natH * scale;
  const { posX, posY } = parseObjectPosition(objectPosition);
  const ox = (boxW - rw) * posX;
  const oy = (boxH - rh) * posY;

  const x1 = clamp01((box.x1 * rw + ox) / boxW);
  const y1 = clamp01((box.y1 * rh + oy) / boxH);
  const x2 = clamp01((box.x2 * rw + ox) / boxW);
  const y2 = clamp01((box.y2 * rh + oy) / boxH);
  if (x2 <= x1 || y2 <= y1) return null;
  return { x1, y1, x2, y2 };
}
