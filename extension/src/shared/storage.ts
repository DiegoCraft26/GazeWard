import {
  isFiniteNumber,
  isRecord,
  isSiteAction,
  type SiteAction,
} from "./protocol";
import { normalizeDomain } from "./site_rules";

export interface ExtensionSettings {
  wsPort: number;
  token: string;
  failClosedTimeoutMs: number;
  blurRadiusPx: number;
  siteRules: Record<string, SiteAction>;
}

export const DEFAULT_SETTINGS: ExtensionSettings = {
  wsPort: 17845,
  token: "",
  failClosedTimeoutMs: 150,
  blurRadiusPx: 18,
  siteRules: {},
};

const STORAGE_KEY = "gazeward_settings";

function clampInt(
  val: number,
  min: number,
  max: number,
  fallback: number,
): number {
  if (!Number.isFinite(val)) return fallback;
  const rounded = Math.round(val);
  if (rounded < min) return min;
  if (rounded > max) return max;
  return rounded;
}

export function sanitizeSettings(raw: unknown): ExtensionSettings {
  if (!isRecord(raw)) {
    return {
      ...DEFAULT_SETTINGS,
      siteRules: {},
    };
  }

  const wsPort = isFiniteNumber(raw.wsPort)
    ? clampInt(raw.wsPort, 1, 65535, DEFAULT_SETTINGS.wsPort)
    : DEFAULT_SETTINGS.wsPort;

  const token =
    typeof raw.token === "string" ? raw.token.trim() : DEFAULT_SETTINGS.token;

  const failClosedTimeoutMs = isFiniteNumber(raw.failClosedTimeoutMs)
    ? clampInt(
        raw.failClosedTimeoutMs,
        50,
        5000,
        DEFAULT_SETTINGS.failClosedTimeoutMs,
      )
    : DEFAULT_SETTINGS.failClosedTimeoutMs;

  const blurRadiusPx = isFiniteNumber(raw.blurRadiusPx)
    ? clampInt(raw.blurRadiusPx, 4, 64, DEFAULT_SETTINGS.blurRadiusPx)
    : DEFAULT_SETTINGS.blurRadiusPx;

  const siteRules: Record<string, SiteAction> = {};
  if (isRecord(raw.siteRules)) {
    for (const [key, val] of Object.entries(raw.siteRules)) {
      const normalized = normalizeDomain(key);
      if (normalized && isSiteAction(val)) {
        siteRules[normalized] = val;
      }
    }
  }

  return {
    wsPort,
    token,
    failClosedTimeoutMs,
    blurRadiusPx,
    siteRules,
  };
}

export async function loadSettings(): Promise<ExtensionSettings> {
  const result = await chrome.storage.local.get(STORAGE_KEY);
  return sanitizeSettings(result[STORAGE_KEY]);
}

export async function saveSettings(
  patch: Partial<ExtensionSettings>,
): Promise<ExtensionSettings> {
  const current = await loadSettings();
  const merged = sanitizeSettings({
    wsPort: patch.wsPort ?? current.wsPort,
    token: patch.token ?? current.token,
    failClosedTimeoutMs:
      patch.failClosedTimeoutMs ?? current.failClosedTimeoutMs,
    blurRadiusPx: patch.blurRadiusPx ?? current.blurRadiusPx,
    siteRules: patch.siteRules ?? current.siteRules,
  });
  await chrome.storage.local.set({ [STORAGE_KEY]: merged });
  return merged;
}
