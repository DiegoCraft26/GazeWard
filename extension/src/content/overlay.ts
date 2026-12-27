import type { MediaSlot } from "../shared/state_machine";
import { getMediaNaturalSize } from "./capture";
import { projectNormalizedBox } from "./projection";

type MediaEl = HTMLImageElement | HTMLVideoElement;

interface OverlayEntry {
  container: HTMLDivElement;
  renderedKey: string;
}

const SHADOW_STYLES = `
:host {
  all: initial;
  position: fixed;
  inset: 0;
  z-index: 2147483646;
  pointer-events: none;
  font-family: "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif;
}

.gw-layer {
  position: fixed;
  overflow: hidden;
  pointer-events: none;
  box-sizing: border-box;
}

.gw-mask {
  position: absolute;
  backdrop-filter: blur(var(--gw-blur-radius, 18px));
  -webkit-backdrop-filter: blur(var(--gw-blur-radius, 18px));
  background: var(--gw-veil, rgba(24, 30, 38, 0.28));
  border-radius: 10px;
  pointer-events: none;
  box-sizing: border-box;
}

.gw-placeholder {
  position: absolute;
  inset: 0;
  backdrop-filter: blur(var(--gw-blur-radius, 18px));
  -webkit-backdrop-filter: blur(var(--gw-blur-radius, 18px));
  background: var(--gw-veil, rgba(12, 15, 20, 0.80));
  display: flex;
  align-items: flex-end;
  justify-content: flex-end;
  padding: 8px;
  box-sizing: border-box;
  pointer-events: none;
}

.gw-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 4px 8px;
  border-radius: 999px;
  background: var(--gw-surface, #1B1F24);
  color: var(--gw-text, #EEF2F6);
  border: 1px solid var(--gw-border, #2E3640);
  font-size: 12px;
  line-height: 1;
  pointer-events: auto;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.28);
}

.gw-pill-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: var(--gw-warn, #E3A43B);
  flex-shrink: 0;
}

.gw-reveal-btn {
  appearance: none;
  border: 1px solid var(--gw-accent, #35B09D);
  background: transparent;
  color: var(--gw-accent, #35B09D);
  border-radius: 999px;
  padding: 4px 10px;
  min-height: 24px;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
  font-family: inherit;
}

.gw-reveal-btn:focus-visible {
  outline: 2px solid var(--gw-accent, #35B09D);
  outline-offset: 2px;
}

@media (prefers-color-scheme: light) {
  .gw-pill {
    background: var(--gw-surface, #FFFFFF);
    color: var(--gw-text, #11161D);
    border-color: var(--gw-border, #D8DFE8);
  }
  .gw-pill-dot {
    background: var(--gw-warn, #B87514);
  }
  .gw-reveal-btn {
    border-color: var(--gw-accent, #1D6F63);
    color: var(--gw-accent, #1D6F63);
  }
  .gw-reveal-btn:focus-visible {
    outline-color: var(--gw-accent, #1D6F63);
  }
}
`;

export class MediaOverlayManager {
  private host: HTMLDivElement | null = null;
  private shadow: ShadowRoot | null = null;
  private entries = new Map<MediaEl, OverlayEntry>();
  private blurRadiusPx = 18;
  private readonly onReveal: (el: MediaEl) => void;

  constructor(onReveal: (el: MediaEl) => void) {
    this.onReveal = onReveal;
  }

  private ensureRoot(): ShadowRoot | null {
    if (this.shadow && this.host?.isConnected) {
      return this.shadow;
    }
    const parent = document.documentElement ?? document.body;
    if (!parent) return null;

    const existing = document.getElementById("gazeward-overlay-root");
    if (existing instanceof HTMLDivElement && existing.shadowRoot) {
      this.host = existing;
      this.shadow = existing.shadowRoot;
      this.applyBlurRadiusVar();
      return this.shadow;
    }

    const host = document.createElement("div");
    host.id = "gazeward-overlay-root";
    const shadow = host.attachShadow({ mode: "open" });
    const style = document.createElement("style");
    style.textContent = SHADOW_STYLES;
    shadow.appendChild(style);
    parent.appendChild(host);
    this.host = host;
    this.shadow = shadow;
    this.applyBlurRadiusVar();
    return shadow;
  }

  setBlurRadius(px: number): void {
    this.blurRadiusPx = px;
    this.applyBlurRadiusVar();
  }

  private applyBlurRadiusVar(): void {
    if (this.host) {
      this.host.style.setProperty("--gw-blur-radius", `${this.blurRadiusPx}px`);
    }
    document.documentElement?.style.setProperty(
      "--gw-preblur-radius",
      `${this.blurRadiusPx}px`,
    );
  }

  syncElement(el: MediaEl, slot: MediaSlot): void {
    if (
      !el.isConnected ||
      slot.state === "clear" ||
      slot.state === "revealed" ||
      slot.state === "pending_preblur"
    ) {
      this.removeElement(el);
      return;
    }

    const rect = el.getBoundingClientRect();
    const visible =
      rect.width > 0 &&
      rect.height > 0 &&
      rect.bottom > 0 &&
      rect.right > 0 &&
      rect.top < window.innerHeight &&
      rect.left < window.innerWidth;

    if (!visible) {
      const existing = this.entries.get(el);
      if (existing) {
        existing.container.style.display = "none";
      }
      return;
    }

    const shadow = this.ensureRoot();
    if (!shadow) return;

    let entry = this.entries.get(el);
    if (!entry) {
      const container = document.createElement("div");
      container.className = "gw-layer";
      shadow.appendChild(container);
      entry = { container, renderedKey: "" };
      this.entries.set(el, entry);
    }

    // Instant snap — never animate overlay coordinates.
    entry.container.style.display = "block";
    entry.container.style.left = `${rect.left}px`;
    entry.container.style.top = `${rect.top}px`;
    entry.container.style.width = `${rect.width}px`;
    entry.container.style.height = `${rect.height}px`;

    const nat = getMediaNaturalSize(el);
    const cs = window.getComputedStyle(el);
    const objectFit = cs.objectFit || "fill";
    const objectPosition = cs.objectPosition || "50% 50%";

    const key =
      slot.state === "placeholder"
        ? "placeholder"
        : `masked:${objectFit}:${objectPosition}:${Math.round(rect.width)}x${Math.round(rect.height)}:${slot.regions
            .filter((r) => r.blur)
            .map(
              (r) =>
                `${r.track_id}:${r.x1.toFixed(3)},${r.y1.toFixed(3)},${r.x2.toFixed(3)},${r.y2.toFixed(3)}`,
            )
            .join("|")}`;

    if (entry.renderedKey === key) return;
    entry.renderedKey = key;
    entry.container.textContent = "";

    if (slot.state === "placeholder") {
      const veil = document.createElement("div");
      veil.className = "gw-placeholder";
      const pill = document.createElement("div");
      pill.className = "gw-pill";
      const dot = document.createElement("span");
      dot.className = "gw-pill-dot";
      dot.setAttribute("aria-hidden", "true");
      const text = document.createElement("span");
      text.textContent = "GazeWard offline";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "gw-reveal-btn";
      btn.textContent = "Reveal";
      btn.setAttribute("data-gw-reveal", "1");
      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        this.onReveal(el);
      });
      pill.appendChild(dot);
      pill.appendChild(text);
      pill.appendChild(btn);
      veil.appendChild(pill);
      entry.container.appendChild(veil);
      return;
    }

    for (const r of slot.regions) {
      if (!r.blur) continue;
      const proj = projectNormalizedBox(
        { x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2 },
        nat.width,
        nat.height,
        rect.width,
        rect.height,
        objectFit,
        objectPosition,
      );
      if (!proj) continue;
      const box = document.createElement("div");
      box.className = "gw-mask";
      box.setAttribute("data-gw-track", String(r.track_id));
      const leftPct = proj.x1 * 100;
      const topPct = proj.y1 * 100;
      const widthPct = (proj.x2 - proj.x1) * 100;
      const heightPct = (proj.y2 - proj.y1) * 100;
      box.style.left = `${leftPct}%`;
      box.style.top = `${topPct}%`;
      box.style.width = `${widthPct}%`;
      box.style.height = `${heightPct}%`;
      entry.container.appendChild(box);
    }
  }

  removeElement(el: MediaEl): void {
    const entry = this.entries.get(el);
    if (!entry) return;
    entry.container.remove();
    this.entries.delete(el);
  }

  getOverlayContainer(el: MediaEl): HTMLDivElement | null {
    return this.entries.get(el)?.container ?? null;
  }

  dispose(): void {
    for (const entry of this.entries.values()) {
      entry.container.remove();
    }
    this.entries.clear();
    this.host?.remove();
    this.host = null;
    this.shadow = null;
  }
}
