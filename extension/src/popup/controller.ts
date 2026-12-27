import type {
  ModeCommand,
  PolicySnapshot,
  SiteAction,
} from "../shared/protocol";
import { lookupSiteRule, normalizeDomain } from "../shared/site_rules";

export interface PopupStateResult {
  policy: PolicySnapshot;
  siteAction: SiteAction;
}

export interface PopupTransport {
  getState(domain: string): Promise<PopupStateResult>;
  setMode(mode: ModeCommand): Promise<PopupStateResult>;
  setSiteRule(domain: string, action: SiteAction): Promise<PopupStateResult>;
  flagMiss(domain: string, note: string): Promise<{ reviewId: string }>;
  saveConnection(wsPort: number, token: string): Promise<PopupStateResult>;
  onPolicyChanged(handler: (policy: PolicySnapshot) => void): () => void;
}

function mustEl<T extends Element>(root: ParentNode, selector: string): T {
  const el = root.querySelector<T>(selector);
  if (!el) {
    throw new Error(`Popup element missing: ${selector}`);
  }
  return el;
}

export class PopupController {
  private readonly transport: PopupTransport;
  private readonly domain: string;
  private unsub: (() => void) | null = null;
  private currentPolicy: PolicySnapshot | null = null;
  private currentSiteAction: SiteAction = "filter";

  private readonly statusPill: HTMLElement;
  private readonly statusText: HTMLElement;
  private readonly strictBtn: HTMLButtonElement;
  private readonly standardBtn: HTMLButtonElement;
  private readonly modeCaption: HTMLElement;
  private readonly epLabel: HTMLElement;
  private readonly framesLabel: HTMLElement;
  private readonly domainLabel: HTMLElement;
  private readonly siteToggleBtn: HTMLButtonElement;
  private readonly pauseBtn: HTMLButtonElement;
  private readonly pauseLabel: HTMLElement;
  private readonly flagBtn: HTMLButtonElement;
  private readonly toastEl: HTMLElement;
  private readonly connDetails: HTMLDetailsElement;
  private readonly connForm: HTMLFormElement;
  private readonly portInput: HTMLInputElement;
  private readonly tokenInput: HTMLInputElement;

  constructor(root: ParentNode, transport: PopupTransport, domain: string) {
    this.transport = transport;
    this.domain = normalizeDomain(domain);

    this.statusPill = mustEl<HTMLElement>(root, "#gw-status-pill");
    this.statusText = mustEl<HTMLElement>(root, "#gw-status-text");
    this.strictBtn = mustEl<HTMLButtonElement>(root, "#gw-mode-strict");
    this.standardBtn = mustEl<HTMLButtonElement>(root, "#gw-mode-standard");
    this.modeCaption = mustEl<HTMLElement>(root, "#gw-mode-caption");
    this.epLabel = mustEl<HTMLElement>(root, "#gw-ep-label");
    this.framesLabel = mustEl<HTMLElement>(root, "#gw-frames-label");
    this.domainLabel = mustEl<HTMLElement>(root, "#gw-domain-label");
    this.siteToggleBtn = mustEl<HTMLButtonElement>(root, "#gw-site-toggle");
    this.pauseBtn = mustEl<HTMLButtonElement>(root, "#gw-pause-btn");
    this.pauseLabel = mustEl<HTMLElement>(root, "#gw-pause-label");
    this.flagBtn = mustEl<HTMLButtonElement>(root, "#gw-flag-btn");
    this.toastEl = mustEl<HTMLElement>(root, "#gw-toast");
    this.connDetails = mustEl<HTMLDetailsElement>(root, "#gw-conn-details");
    this.connForm = mustEl<HTMLFormElement>(root, "#gw-conn-form");
    this.portInput = mustEl<HTMLInputElement>(root, "#gw-port-input");
    this.tokenInput = mustEl<HTMLInputElement>(root, "#gw-token-input");
  }

  async start(): Promise<void> {
    this.domainLabel.textContent = this.domain || "local page";

    this.strictBtn.addEventListener("click", () => {
      void this.runAction(async () => {
        const res = await this.transport.setMode("strict");
        this.render(
          res.policy,
          lookupSiteRule(res.policy.siteRules, this.domain),
        );
        this.setToast("Switched to Strict mode", "success");
      });
    });

    this.standardBtn.addEventListener("click", () => {
      void this.runAction(async () => {
        const res = await this.transport.setMode("standard");
        this.render(
          res.policy,
          lookupSiteRule(res.policy.siteRules, this.domain),
        );
        this.setToast("Switched to Standard mode", "success");
      });
    });

    this.pauseBtn.addEventListener("click", () => {
      const cmd: ModeCommand = this.currentPolicy?.paused ? "resume" : "pause";
      void this.runAction(async () => {
        const res = await this.transport.setMode(cmd);
        this.render(
          res.policy,
          lookupSiteRule(res.policy.siteRules, this.domain),
        );
        this.setToast(
          cmd === "pause" ? "Filtering paused" : "Filtering resumed",
          "success",
        );
      });
    });

    this.siteToggleBtn.addEventListener("click", () => {
      if (!this.domain) {
        this.setToast("No domain on this tab", "error");
        return;
      }
      const nextAction: SiteAction =
        this.currentSiteAction === "allow" ? "filter" : "allow";
      void this.runAction(async () => {
        const res = await this.transport.setSiteRule(this.domain, nextAction);
        this.render(res.policy, res.siteAction);
        this.setToast(
          nextAction === "allow"
            ? `Bypassing ${this.domain}`
            : `Filtering ${this.domain}`,
          "success",
        );
      });
    });

    this.flagBtn.addEventListener("click", () => {
      void this.runAction(async () => {
        const res = await this.transport.flagMiss(
          this.domain,
          "flagged from extension popup",
        );
        this.setToast(`Queued ${res.reviewId}`, "success");
      });
    });

    this.connForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const port = Number.parseInt(this.portInput.value, 10);
      const token = this.tokenInput.value.trim();
      if (!Number.isFinite(port) || port < 1 || port > 65535) {
        this.setToast("Port must be 1-65535", "error");
        return;
      }
      void this.runAction(async () => {
        const res = await this.transport.saveConnection(port, token);
        this.render(
          res.policy,
          lookupSiteRule(res.policy.siteRules, this.domain),
        );
        this.setToast("Connection saved", "success");
      });
    });

    this.unsub = this.transport.onPolicyChanged((policy) => {
      this.render(policy, lookupSiteRule(policy.siteRules, this.domain));
    });

    await this.refresh();
  }

  dispose(): void {
    this.unsub?.();
    this.unsub = null;
  }

  async refresh(): Promise<void> {
    try {
      const res = await this.transport.getState(this.domain);
      this.render(res.policy, res.siteAction);
      if (!res.policy.connected || !res.policy.hasToken) {
        this.connDetails.open = true;
      }
    } catch (err) {
      this.setToast(
        err instanceof Error ? err.message : "Failed reading daemon state",
        "error",
      );
      this.connDetails.open = true;
    }
  }

  private async runAction(fn: () => Promise<void>): Promise<void> {
    try {
      await fn();
    } catch (err) {
      this.setToast(
        err instanceof Error ? err.message : "Action failed",
        "error",
      );
    }
  }

  private setToast(text: string, kind: "info" | "success" | "error"): void {
    this.toastEl.textContent = text;
    this.toastEl.setAttribute("data-kind", kind);
  }

  render(policy: PolicySnapshot, siteAction: SiteAction): void {
    this.currentPolicy = policy;
    this.currentSiteAction = siteAction;

    if (!policy.connected) {
      this.statusPill.setAttribute("data-status", "offline");
      this.statusText.textContent = "Daemon Offline";
    } else if (policy.paused) {
      this.statusPill.setAttribute("data-status", "paused");
      this.statusText.textContent = "Paused";
    } else {
      this.statusPill.setAttribute("data-status", "active");
      this.statusText.textContent = "Connected";
    }

    const isStrict = policy.mode === "Strict";
    this.strictBtn.setAttribute("aria-pressed", String(isStrict));
    this.standardBtn.setAttribute("aria-pressed", String(!isStrict));
    this.modeCaption.textContent = isStrict
      ? "Blur all real and stylized female subjects."
      : "Blur uncovered or revealing attire; keep modest attire clear.";

    this.epLabel.textContent = `EP: ${policy.activeEp || "--"}`;
    this.framesLabel.textContent = `${policy.framesInferred} frames`;

    this.pauseLabel.textContent = policy.paused ? "Resume" : "Pause";
    this.pauseBtn.classList.toggle("gw-btn-warn", policy.paused);

    const bypassed = siteAction === "allow";
    this.siteToggleBtn.textContent = bypassed
      ? "Filter this site"
      : "Bypass this site";
    this.siteToggleBtn.disabled = !this.domain;

    const controlsDisabled = !policy.connected;
    this.strictBtn.disabled = controlsDisabled;
    this.standardBtn.disabled = controlsDisabled;
    this.pauseBtn.disabled = controlsDisabled;
    this.flagBtn.disabled = controlsDisabled;

    this.portInput.value = String(policy.wsPort);
    if (!policy.connected && policy.lastError && !this.toastEl.textContent) {
      this.setToast(policy.lastError, "error");
    }
  }
}
