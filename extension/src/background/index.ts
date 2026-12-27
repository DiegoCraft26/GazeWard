import { u8ToBase64 } from "../content/capture";
import {
  type ExtErrResp,
  type ExtOkFlaggedResp,
  type ExtOkStateResp,
  type ExtOkVerdictResp,
  type ExtPolicyChangedBroadcast,
  isExtRequest,
  isRecord,
  type PolicySnapshot,
} from "../shared/protocol";
import { lookupSiteRule, normalizeDomain } from "../shared/site_rules";
import {
  DEFAULT_SETTINGS,
  type ExtensionSettings,
  loadSettings,
  saveSettings,
} from "../shared/storage";
import { DaemonWsClient } from "./ws_client";

interface CachedFrame {
  streamId: string;
  domain: string;
  rgbB64: string;
}

let settings: ExtensionSettings = { ...DEFAULT_SETTINGS, siteRules: {} };
const latestFrames = new Map<number, CachedFrame>();

function buildPolicySnapshot(): PolicySnapshot {
  const st = client.getState();
  return {
    connected: st.connected,
    mode: st.mode,
    paused: st.paused,
    activeEp: st.activeEp,
    framesInferred: st.framesInferred,
    failClosedTimeoutMs: settings.failClosedTimeoutMs,
    blurRadiusPx: settings.blurRadiusPx,
    siteRules: { ...settings.siteRules },
    wsPort: settings.wsPort,
    hasToken: settings.token.length > 0,
    lastError: st.lastError,
  };
}

function broadcastPolicy(): void {
  const msg: ExtPolicyChangedBroadcast = {
    type: "ext_policy_changed",
    policy: buildPolicySnapshot(),
  };
  void chrome.tabs.query({}).then((tabs) => {
    for (const tab of tabs) {
      if (tab.id !== undefined) {
        void chrome.tabs.sendMessage(tab.id, msg).catch(() => {
          // Tab may not have a content script injected.
        });
      }
    }
  });
  void chrome.runtime.sendMessage(msg).catch(() => {
    // Popup may be closed.
  });
}

const client = new DaemonWsClient({
  wsPort: settings.wsPort,
  token: settings.token,
  siteRules: settings.siteRules,
  onStateChange: () => {
    broadcastPolicy();
  },
});

async function init(): Promise<void> {
  settings = await loadSettings();
  client.updateConnection(settings.wsPort, settings.token, settings.siteRules);
}

void init();

async function fetchUrlAsRgb(
  url: string,
  maxSide: number,
): Promise<{ width: number; height: number; rgbB64: string }> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching image`);
  }
  const blob = await resp.blob();
  const bitmap = await createImageBitmap(blob);
  try {
    const longest = Math.max(bitmap.width, bitmap.height, 1);
    const scale = Math.min(1, maxSide / longest);
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("OffscreenCanvas 2D unavailable");
    }
    ctx.drawImage(bitmap, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const rgb = new Uint8Array(width * height * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      rgb[j] = rgba[i] ?? 0;
      rgb[j + 1] = rgba[i + 1] ?? 0;
      rgb[j + 2] = rgba[i + 2] ?? 0;
    }
    return { width, height, rgbB64: u8ToBase64(rgb) };
  } finally {
    bitmap.close();
  }
}

async function handleRequest(
  raw: unknown,
  sender: chrome.runtime.MessageSender,
): Promise<ExtOkStateResp | ExtOkVerdictResp | ExtOkFlaggedResp | ExtErrResp> {
  if (!isExtRequest(raw)) {
    return { ok: false, error: "Invalid extension message" };
  }
  await ensureReady();

  switch (raw.type) {
    case "ext_get_state": {
      if (client.getState().connected) {
        try {
          await client.getStatus();
        } catch {
          // Return last known snapshot.
        }
      }
      const domain = raw.domain ?? "";
      return {
        ok: true,
        policy: buildPolicySnapshot(),
        siteAction: lookupSiteRule(settings.siteRules, domain),
      };
    }
    case "ext_set_mode": {
      await client.setMode(raw.mode);
      broadcastPolicy();
      return {
        ok: true,
        policy: buildPolicySnapshot(),
        siteAction: "filter",
      };
    }
    case "ext_set_site_rule": {
      const domain = normalizeDomain(raw.domain);
      if (!domain) {
        return { ok: false, error: "Invalid domain" };
      }
      const nextRules = { ...settings.siteRules };
      if (raw.action === "filter") {
        delete nextRules[domain];
      } else {
        nextRules[domain] = raw.action;
      }
      settings = await saveSettings({ siteRules: nextRules });
      client.setLocalSiteRules(settings.siteRules);
      if (client.getState().connected) {
        await client.setSiteRule(domain, raw.action);
      }
      broadcastPolicy();
      return {
        ok: true,
        policy: buildPolicySnapshot(),
        siteAction: lookupSiteRule(settings.siteRules, domain),
      };
    }
    case "ext_set_connection": {
      settings = await saveSettings({
        wsPort: raw.wsPort,
        token: raw.token,
      });
      client.updateConnection(
        settings.wsPort,
        settings.token,
        settings.siteRules,
      );
      return {
        ok: true,
        policy: buildPolicySnapshot(),
        siteAction: "filter",
      };
    }
    case "ext_infer_frame": {
      const tabId = sender.tab?.id;
      if (tabId !== undefined) {
        latestFrames.set(tabId, {
          streamId: raw.streamId,
          domain: raw.domain,
          rgbB64: raw.rgbB64,
        });
      }
      const verdict = await client.inferFrame(
        raw.streamId,
        raw.domain,
        raw.width,
        raw.height,
        raw.rgbB64,
      );
      return { ok: true, verdict };
    }
    case "ext_infer_image_url": {
      const frame = await fetchUrlAsRgb(raw.url, raw.maxSide);
      const tabId = sender.tab?.id;
      if (tabId !== undefined) {
        latestFrames.set(tabId, {
          streamId: raw.streamId,
          domain: raw.domain,
          rgbB64: frame.rgbB64,
        });
      }
      const verdict = await client.inferFrame(
        raw.streamId,
        raw.domain,
        frame.width,
        frame.height,
        frame.rgbB64,
      );
      return { ok: true, verdict };
    }
    case "ext_flag_miss": {
      const tabs = await chrome.tabs.query({
        active: true,
        currentWindow: true,
      });
      const tabId = tabs[0]?.id;
      let cached = tabId !== undefined ? latestFrames.get(tabId) : undefined;
      if (!cached && tabId !== undefined) {
        try {
          const reply: unknown = await chrome.tabs.sendMessage(tabId, {
            type: "ext_capture_active_miss",
          });
          if (
            isRecord(reply) &&
            reply.ok === true &&
            typeof reply.streamId === "string" &&
            typeof reply.rgbB64 === "string"
          ) {
            cached = {
              streamId: reply.streamId,
              domain: raw.domain,
              rgbB64: reply.rgbB64,
            };
          }
        } catch {
          // Proceed with metadata-only flag if tab has no capture.
        }
      }
      const flagged = await client.flagMiss(
        cached?.streamId ?? "popup:manual",
        raw.domain || cached?.domain || "",
        raw.note,
        cached?.rgbB64,
      );
      return { ok: true, reviewId: flagged.review_id };
    }
    case "ext_capture_active_miss": {
      return { ok: false, error: "Unsupported in background" };
    }
  }
}

let readyPromise: Promise<void> | null = null;
function ensureReady(): Promise<void> {
  if (!readyPromise) {
    readyPromise = init();
  }
  return readyPromise;
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  void handleRequest(message, sender)
    .then(sendResponse)
    .catch((err) => {
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    });
  return true;
});

chrome.tabs.onRemoved.addListener((tabId) => {
  latestFrames.delete(tabId);
});
