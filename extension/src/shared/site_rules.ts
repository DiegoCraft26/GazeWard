import type { SiteAction } from "./protocol";

export function normalizeDomain(input: string): string {
  let raw = input.trim().toLowerCase();
  if (!raw) return "";

  if (raw.includes("://")) {
    try {
      raw = new URL(raw).hostname.toLowerCase();
    } catch {
      return "";
    }
  } else {
    const slash = raw.indexOf("/");
    if (slash >= 0) raw = raw.slice(0, slash);
    const colon = raw.indexOf(":");
    if (colon >= 0) raw = raw.slice(0, colon);
  }

  if (raw.endsWith(".") && raw.length > 1) {
    raw = raw.slice(0, -1);
  }
  if (raw.startsWith("www.") && raw.length > 4) {
    raw = raw.slice(4);
  }
  return raw;
}

export function lookupSiteRule(
  rules: Readonly<Record<string, SiteAction>>,
  domain: string,
): SiteAction {
  const normalized = normalizeDomain(domain);
  if (!normalized) return "filter";

  const exact = rules[normalized];
  if (exact !== undefined) return exact;

  // Walk parent domains: m.youtube.com -> youtube.com
  let cur = normalized;
  while (true) {
    const dot = cur.indexOf(".");
    if (dot < 0 || dot + 1 >= cur.length) {
      return "filter";
    }
    const parent = cur.slice(dot + 1);
    const match = rules[parent];
    if (match !== undefined) return match;
    cur = parent;
  }
}
