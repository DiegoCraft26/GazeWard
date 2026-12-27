import { cp, mkdir, rm } from "node:fs/promises";
import { resolve } from "node:path";
import { deflateSync } from "node:zlib";

const ROOT = resolve(import.meta.dir, "..");
const DIST = resolve(ROOT, "dist");
const ICONS_DIR = resolve(DIST, "icons");

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(data: Uint8Array): number {
  let c = 0xffffffff;
  for (const byte of data) {
    const entry = CRC_TABLE[(c ^ byte) & 0xff] ?? 0;
    c = (entry ^ (c >>> 8)) >>> 0;
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) {
    out[4 + i] = type.charCodeAt(i);
  }
  out.set(data, 8);
  const crc = crc32(out.subarray(4, 8 + data.length));
  view.setUint32(8 + data.length, crc, false);
  return out;
}

function renderShieldPng(size: number): Uint8Array {
  const raw = new Uint8Array(size * (1 + size * 4));
  const cx = (size - 1) / 2;

  for (let y = 0; y < size; y++) {
    const rowStart = y * (1 + size * 4);
    raw[rowStart] = 0; // filter None
    const ny = y / Math.max(1, size - 1);

    for (let x = 0; x < size; x++) {
      const idx = rowStart + 1 + x * 4;
      const nx = Math.abs(x - cx) / Math.max(1, cx);

      // Clean geometric shield silhouette in #1D6F63 with crisp inner eye dot.
      const topLimit = 0.08;
      const botLimit = 0.92;
      let halfWidth = 0;
      if (ny >= topLimit && ny <= 0.55) {
        halfWidth = 0.78;
      } else if (ny > 0.55 && ny <= botLimit) {
        const t = (ny - 0.55) / (botLimit - 0.55);
        halfWidth = 0.78 * (1 - t * t);
      }

      const insideShield = ny >= topLimit && ny <= botLimit && nx <= halfWidth;
      if (!insideShield) {
        raw[idx] = 0;
        raw[idx + 1] = 0;
        raw[idx + 2] = 0;
        raw[idx + 3] = 0;
        continue;
      }

      const dy = (ny - 0.45) / 0.16;
      const dx = nx / 0.22;
      const insideDot = dx * dx + dy * dy <= 1;

      if (insideDot) {
        raw[idx] = 246;
        raw[idx + 1] = 247;
        raw[idx + 2] = 249;
        raw[idx + 3] = 255;
      } else {
        raw[idx] = 0x1d;
        raw[idx + 1] = 0x6f;
        raw[idx + 2] = 0x63;
        raw[idx + 3] = 255;
      }
    }
  }

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, size, false);
  ihdrView.setUint32(4, size, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const compressed = new Uint8Array(deflateSync(raw));
  const parts = [
    sig,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", compressed),
    pngChunk("IEND", new Uint8Array(0)),
  ];
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const png = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    png.set(p, offset);
    offset += p.length;
  }
  return png;
}

async function bundleEntry(
  entry: string,
  outName: string,
  format: "esm" | "iife",
): Promise<void> {
  const res = await Bun.build({
    entrypoints: [resolve(ROOT, entry)],
    outdir: DIST,
    naming: outName,
    target: "browser",
    format,
    minify: false,
  });
  if (!res.success) {
    for (const log of res.logs) {
      console.error(log);
    }
    throw new Error(`Bun.build failed for ${entry}`);
  }
}

async function main(): Promise<void> {
  await rm(DIST, { recursive: true, force: true });
  await mkdir(ICONS_DIR, { recursive: true });

  await bundleEntry("src/background/index.ts", "background.js", "esm");
  await bundleEntry("src/content/index.ts", "content.js", "iife");
  await bundleEntry("src/popup/index.ts", "popup.js", "esm");

  await cp(resolve(ROOT, "manifest.json"), resolve(DIST, "manifest.json"));
  await cp(
    resolve(ROOT, "src/content/preblur.css"),
    resolve(DIST, "preblur.css"),
  );
  await cp(resolve(ROOT, "src/popup/popup.html"), resolve(DIST, "popup.html"));
  await cp(resolve(ROOT, "src/popup/popup.css"), resolve(DIST, "popup.css"));

  for (const size of [16, 48, 128]) {
    await Bun.write(
      resolve(ICONS_DIR, `icon-${size}.png`),
      renderShieldPng(size),
    );
  }

  console.log("Built extension/dist successfully.");
}

await main();
