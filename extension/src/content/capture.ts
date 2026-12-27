export const MIN_MEDIA_PX = 48;
export const DEFAULT_MAX_SIDE = 384;

export type CaptureResult =
  | {
      ok: true;
      width: number;
      height: number;
      rgbB64: string;
    }
  | {
      ok: false;
      reason: "not_ready" | "too_small" | "tainted" | "no_canvas";
    };

export function u8ToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, i + chunkSize);
    parts.push(String.fromCharCode(...slice));
  }
  return btoa(parts.join(""));
}

function isVideoElement(
  el: HTMLImageElement | HTMLVideoElement,
): el is HTMLVideoElement {
  return el.tagName === "VIDEO";
}

export function getMediaNaturalSize(el: HTMLImageElement | HTMLVideoElement): {
  width: number;
  height: number;
} {
  if (isVideoElement(el)) {
    return { width: el.videoWidth, height: el.videoHeight };
  }
  return { width: el.naturalWidth, height: el.naturalHeight };
}

export function isMediaReady(el: HTMLImageElement | HTMLVideoElement): boolean {
  if (isVideoElement(el)) {
    return el.readyState >= 2 && el.videoWidth > 0 && el.videoHeight > 0;
  }
  return el.complete && el.naturalWidth > 0 && el.naturalHeight > 0;
}

export function isTinyIcon(el: HTMLImageElement | HTMLVideoElement): boolean {
  const nat = getMediaNaturalSize(el);
  const rect = el.getBoundingClientRect();
  const maxNat = Math.max(nat.width, nat.height);
  const maxRect = Math.max(rect.width, rect.height);
  if (nat.width > 0 && nat.height > 0 && maxNat < MIN_MEDIA_PX) {
    return true;
  }
  if (rect.width > 0 && rect.height > 0 && maxRect < MIN_MEDIA_PX) {
    return true;
  }
  return false;
}

export function captureElementRgb(
  el: HTMLImageElement | HTMLVideoElement,
  maxSide = DEFAULT_MAX_SIDE,
): CaptureResult {
  if (!isMediaReady(el)) {
    return { ok: false, reason: "not_ready" };
  }
  if (isTinyIcon(el)) {
    return { ok: false, reason: "too_small" };
  }
  const nat = getMediaNaturalSize(el);
  const longest = Math.max(nat.width, nat.height, 1);
  const scale = Math.min(1, maxSide / longest);
  const width = Math.max(1, Math.round(nat.width * scale));
  const height = Math.max(1, Math.round(nat.height * scale));

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    return { ok: false, reason: "no_canvas" };
  }

  try {
    ctx.drawImage(el, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const rgb = new Uint8Array(width * height * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      rgb[j] = rgba[i] ?? 0;
      rgb[j + 1] = rgba[i + 1] ?? 0;
      rgb[j + 2] = rgba[i + 2] ?? 0;
    }
    return { ok: true, width, height, rgbB64: u8ToBase64(rgb) };
  } catch (err) {
    if (err instanceof DOMException && err.name === "SecurityError") {
      return { ok: false, reason: "tainted" };
    }
    return { ok: false, reason: "tainted" };
  }
}
