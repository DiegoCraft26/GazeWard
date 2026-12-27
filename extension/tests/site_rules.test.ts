import { describe, expect, test } from "bun:test";
import { lookupSiteRule, normalizeDomain } from "../src/shared/site_rules";

describe("site_rules", () => {
  test("normalizes casing, trailing dot, www prefix, and URLs", () => {
    expect(normalizeDomain("WWW.YouTube.COM.")).toBe("youtube.com");
    expect(normalizeDomain("https://www.example.org:8443/watch?v=1")).toBe(
      "example.org",
    );
    expect(normalizeDomain("m.youtube.com/feed")).toBe("m.youtube.com");
    expect(normalizeDomain("   ")).toBe("");
  });

  test("matches exact and parent domains with default filter", () => {
    const rules = {
      "youtube.com": "force_strict" as const,
      "example.org": "allow" as const,
    };
    expect(lookupSiteRule(rules, "youtube.com")).toBe("force_strict");
    expect(lookupSiteRule(rules, "m.youtube.com")).toBe("force_strict");
    expect(lookupSiteRule(rules, "sub.deep.example.org")).toBe("allow");
    expect(lookupSiteRule(rules, "other.net")).toBe("filter");
    expect(lookupSiteRule(rules, "")).toBe("filter");
  });
});
