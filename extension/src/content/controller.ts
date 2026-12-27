import type { PolicySnapshot, VerdictResp } from "../shared/protocol";
import { lookupSiteRule, normalizeDomain } from "../shared/site_rules";
import {
  createMediaSlot,
  type MediaSlot,
  onManualReveal,
  onPolicyChange,
  onTimeout,
  onVerdict,
  toDataGwState,
} from "../shared/state_machine";
import {
  captureElementRgb,
  DEFAULT_MAX_SIDE,
  isMediaReady,
  isTinyIcon,
} from "./capture";
import { MediaOverlayManager } from "./overlay";

type MediaEl = HTMLImageElement | HTMLVideoElement;

export interface ContentTransport {
  getInitialPolicy(domain: string): Promise<PolicySnapshot | null>;
  inferFrame(
    streamId: string,
    domain: string,
    width: number,
    height: number,
    rgbB64: string,
  ): Promise<VerdictResp>;
  inferImageUrl(
    streamId: string,
    domain: string,
    url: string,
    maxSide: number,
  ): Promise<VerdictResp>;
  onPolicyChanged(handler: (policy: PolicySnapshot) => void): () => void;
}

interface TrackedMedia {
  el: MediaEl;
  streamId: string;
  slot: MediaSlot;
  timeoutId: ReturnType<typeof setTimeout> | null;
  videoIntervalId: ReturnType<typeof setInterval> | null;
  inFlight: boolean;
  generation: number;
  lastLoadSrc: string;
  onLoad: () => void;
}

const VIDEO_SAMPLE_INTERVAL_MS = 120;

export class GazeWardContentController {
  private readonly transport: ContentTransport;
  private readonly domain: string;
  private readonly overlay: MediaOverlayManager;
  private readonly tracked = new Map<MediaEl, TrackedMedia>();
  private observer: MutationObserver | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private unsubPolicy: (() => void) | null = null;
  private rafPending = false;
  private nextStreamNum = 1;
  private disposed = false;

  private policy: PolicySnapshot = {
    connected: false,
    mode: "Standard",
    paused: false,
    activeEp: "",
    framesInferred: 0,
    failClosedTimeoutMs: 150,
    blurRadiusPx: 18,
    siteRules: {},
    wsPort: 17845,
    hasToken: false,
    lastError: "",
  };

  private lastCaptured: { streamId: string; rgbB64: string } | null = null;

  constructor(transport: ContentTransport, domainOverride?: string) {
    this.transport = transport;
    this.domain = normalizeDomain(domainOverride ?? window.location.hostname);
    this.overlay = new MediaOverlayManager((el) => {
      this.handleReveal(el);
    });
  }

  private readonly onScrollOrResize = (): void => {
    if (this.rafPending || this.disposed) return;
    this.rafPending = true;
    requestAnimationFrame(() => {
      this.rafPending = false;
      this.syncOverlays();
    });
  };

  async start(): Promise<void> {
    this.unsubPolicy = this.transport.onPolicyChanged((next) => {
      this.applyPolicy(next);
    });

    window.addEventListener("scroll", this.onScrollOrResize, true);
    window.addEventListener("resize", this.onScrollOrResize, true);

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(() => {
        this.syncOverlays();
      });
    }

    this.observer = new MutationObserver((mutations) => {
      for (const m of mutations) {
        for (const node of m.addedNodes) {
          this.scanNode(node);
        }
        for (const node of m.removedNodes) {
          this.pruneNode(node);
        }
        if (m.type === "attributes" && m.target instanceof Element) {
          if (
            m.target instanceof HTMLImageElement ||
            m.target instanceof HTMLVideoElement
          ) {
            const entry = this.tracked.get(m.target);
            if (entry) {
              const src =
                m.target instanceof HTMLImageElement
                  ? m.target.currentSrc || m.target.src
                  : m.target.currentSrc || m.target.src;
              if (src && src !== entry.lastLoadSrc) {
                entry.lastLoadSrc = src;
                entry.generation += 1;
                entry.slot = createMediaSlot();
                this.setDomState(entry);
                this.evaluateEntry(entry);
              }
            } else {
              this.registerMedia(m.target);
            }
          }
        }
      }
    });

    const root = document.documentElement ?? document;
    this.observer.observe(root, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["src", "srcset"],
    });

    // Register existing elements immediately so fail-closed preblur starts right away.
    this.scanNode(root);

    const initial = await this.transport.getInitialPolicy(this.domain);
    if (initial && !this.disposed) {
      this.applyPolicy(initial);
    } else if (!this.disposed) {
      this.evaluateAll();
    }
  }

  dispose(): void {
    this.disposed = true;
    this.observer?.disconnect();
    this.observer = null;
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.unsubPolicy?.();
    this.unsubPolicy = null;
    window.removeEventListener("scroll", this.onScrollOrResize, true);
    window.removeEventListener("resize", this.onScrollOrResize, true);
    for (const entry of this.tracked.values()) {
      this.cleanupEntry(entry);
    }
    this.tracked.clear();
    this.overlay.dispose();
  }

  getLastCapturedFrame(): { streamId: string; rgbB64: string } | null {
    return this.lastCaptured;
  }

  getStateOf(el: MediaEl): MediaSlot | null {
    return this.tracked.get(el)?.slot ?? null;
  }

  getOverlayContainer(el: MediaEl): HTMLDivElement | null {
    return this.overlay.getOverlayContainer(el);
  }

  syncOverlays(): void {
    for (const entry of this.tracked.values()) {
      if (!entry.el.isConnected) continue;
      this.overlay.syncElement(entry.el, entry.slot);
    }
  }

  private isBypassed(): boolean {
    if (this.policy.paused) return true;
    return lookupSiteRule(this.policy.siteRules, this.domain) === "allow";
  }

  applyPolicy(next: PolicySnapshot): void {
    const prev = this.policy;
    const prevBypass =
      prev.paused || lookupSiteRule(prev.siteRules, this.domain) === "allow";
    const prevRule = lookupSiteRule(prev.siteRules, this.domain);
    this.policy = next;
    this.overlay.setBlurRadius(next.blurRadiusPx);

    const nextBypass = this.isBypassed();
    const nextRule = lookupSiteRule(next.siteRules, this.domain);
    const shouldReeval =
      prevBypass !== nextBypass ||
      prev.mode !== next.mode ||
      prevRule !== nextRule ||
      (!prev.connected && next.connected);

    if (!shouldReeval) return;

    for (const entry of this.tracked.values()) {
      entry.generation += 1;
      entry.inFlight = false;
      this.clearEntryTimeout(entry);
      if (nextBypass) {
        entry.slot = onPolicyChange(entry.slot, true);
        this.setDomState(entry);
        this.overlay.syncElement(entry.el, entry.slot);
      } else {
        entry.slot = onPolicyChange(entry.slot, false);
        this.setDomState(entry);
        this.overlay.syncElement(entry.el, entry.slot);
        this.evaluateEntry(entry);
      }
    }
  }

  private evaluateAll(): void {
    for (const entry of this.tracked.values()) {
      this.evaluateEntry(entry);
    }
  }

  private scanNode(node: Node): void {
    if (node instanceof HTMLImageElement || node instanceof HTMLVideoElement) {
      this.registerMedia(node);
    }
    if (node instanceof Element || node instanceof Document) {
      const list = node.querySelectorAll("img, video");
      for (const el of list) {
        if (el instanceof HTMLImageElement || el instanceof HTMLVideoElement) {
          this.registerMedia(el);
        }
      }
    }
  }

  private pruneNode(node: Node): void {
    if (node instanceof HTMLImageElement || node instanceof HTMLVideoElement) {
      const entry = this.tracked.get(node);
      if (entry && !node.isConnected) {
        this.cleanupEntry(entry);
        this.tracked.delete(node);
      }
    }
    if (node instanceof Element) {
      for (const [el, entry] of this.tracked.entries()) {
        if (!el.isConnected) {
          this.cleanupEntry(entry);
          this.tracked.delete(el);
        }
      }
    }
  }

  private registerMedia(el: MediaEl): void {
    if (this.tracked.has(el)) return;
    const streamId = `tab:${this.domain || "local"}:${this.nextStreamNum++}`;
    const entry: TrackedMedia = {
      el,
      streamId,
      slot: createMediaSlot(),
      timeoutId: null,
      videoIntervalId: null,
      inFlight: false,
      generation: 1,
      lastLoadSrc: el.currentSrc || el.src || "",
      onLoad: () => {
        this.evaluateEntry(entry);
      },
    };
    this.tracked.set(el, entry);
    this.resizeObserver?.observe(el);
    if (el instanceof HTMLImageElement) {
      el.addEventListener("load", entry.onLoad);
    } else {
      el.addEventListener("loadeddata", entry.onLoad);
      el.addEventListener("play", entry.onLoad);
    }
    this.setDomState(entry);
    this.evaluateEntry(entry);
  }

  private cleanupEntry(entry: TrackedMedia): void {
    this.clearEntryTimeout(entry);
    if (entry.videoIntervalId !== null) {
      clearInterval(entry.videoIntervalId);
      entry.videoIntervalId = null;
    }
    if (entry.el instanceof HTMLImageElement) {
      entry.el.removeEventListener("load", entry.onLoad);
    } else {
      entry.el.removeEventListener("loadeddata", entry.onLoad);
      entry.el.removeEventListener("play", entry.onLoad);
    }
    this.resizeObserver?.unobserve(entry.el);
    this.overlay.removeElement(entry.el);
  }

  private clearEntryTimeout(entry: TrackedMedia): void {
    if (entry.timeoutId !== null) {
      clearTimeout(entry.timeoutId);
      entry.timeoutId = null;
    }
  }

  private armTimeout(entry: TrackedMedia): void {
    this.clearEntryTimeout(entry);
    const gen = entry.generation;
    entry.timeoutId = setTimeout(() => {
      entry.timeoutId = null;
      if (this.disposed || entry.generation !== gen) return;
      const next = onTimeout(entry.slot);
      if (next !== entry.slot) {
        entry.slot = next;
        this.setDomState(entry);
        this.overlay.syncElement(entry.el, entry.slot);
      }
    }, this.policy.failClosedTimeoutMs);
  }

  private setDomState(entry: TrackedMedia): void {
    const val = toDataGwState(entry.slot.state);
    if (entry.el.getAttribute("data-gw-state") !== val) {
      entry.el.setAttribute("data-gw-state", val);
    }
  }

  private handleReveal(el: MediaEl): void {
    const entry = this.tracked.get(el);
    if (!entry) return;
    entry.generation += 1;
    this.clearEntryTimeout(entry);
    entry.slot = onManualReveal(entry.slot);
    this.setDomState(entry);
    this.overlay.syncElement(entry.el, entry.slot);
  }

  private evaluateEntry(entry: TrackedMedia): void {
    if (this.disposed || !entry.el.isConnected) return;
    if (entry.slot.state === "revealed") return;

    if (this.isBypassed()) {
      this.clearEntryTimeout(entry);
      entry.slot = onPolicyChange(entry.slot, true);
      this.setDomState(entry);
      this.overlay.syncElement(entry.el, entry.slot);
      return;
    }

    if (!isMediaReady(entry.el)) {
      return;
    }

    if (isTinyIcon(entry.el)) {
      this.clearEntryTimeout(entry);
      entry.slot = onVerdict(entry.slot, [], Date.now());
      this.setDomState(entry);
      this.overlay.syncElement(entry.el, entry.slot);
      return;
    }

    if (
      entry.el instanceof HTMLVideoElement &&
      entry.videoIntervalId === null
    ) {
      entry.videoIntervalId = setInterval(() => {
        if (
          this.disposed ||
          !entry.el.isConnected ||
          !(entry.el instanceof HTMLVideoElement)
        ) {
          return;
        }
        if (
          !entry.el.paused &&
          !entry.el.ended &&
          entry.el.readyState >= 2 &&
          !entry.inFlight &&
          !this.isBypassed() &&
          entry.slot.state !== "revealed"
        ) {
          this.sendFrame(entry);
        }
      }, VIDEO_SAMPLE_INTERVAL_MS);
    }

    if (entry.slot.state === "pending_preblur") {
      this.armTimeout(entry);
    }
    if (!entry.inFlight) {
      this.sendFrame(entry);
    }
  }

  private sendFrame(entry: TrackedMedia): void {
    const cap = captureElementRgb(entry.el, DEFAULT_MAX_SIDE);
    const gen = entry.generation;
    let reqPromise: Promise<VerdictResp> | null = null;

    if (cap.ok) {
      this.lastCaptured = { streamId: entry.streamId, rgbB64: cap.rgbB64 };
      reqPromise = this.transport.inferFrame(
        entry.streamId,
        this.domain,
        cap.width,
        cap.height,
        cap.rgbB64,
      );
    } else if (cap.reason === "too_small") {
      this.clearEntryTimeout(entry);
      entry.slot = onVerdict(entry.slot, [], Date.now());
      this.setDomState(entry);
      this.overlay.syncElement(entry.el, entry.slot);
      return;
    } else if (
      cap.reason === "tainted" &&
      entry.el instanceof HTMLImageElement
    ) {
      const url = entry.el.currentSrc || entry.el.src;
      if (url && (url.startsWith("http://") || url.startsWith("https://"))) {
        reqPromise = this.transport.inferImageUrl(
          entry.streamId,
          this.domain,
          url,
          DEFAULT_MAX_SIDE,
        );
      }
    }

    if (!reqPromise) {
      return;
    }

    entry.inFlight = true;
    void reqPromise
      .then((verdict) => {
        if (this.disposed || entry.generation !== gen) return;
        this.clearEntryTimeout(entry);
        entry.slot = onVerdict(entry.slot, verdict.regions, Date.now());
        this.setDomState(entry);
        this.overlay.syncElement(entry.el, entry.slot);
      })
      .catch(() => {
        // Keep fail-closed state; timeout transitions pending_preblur -> placeholder.
      })
      .finally(() => {
        if (entry.generation === gen) {
          entry.inFlight = false;
        }
      });
  }
}
