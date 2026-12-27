import { describe, expect, test } from "bun:test";
import {
  isExtPolicyChangedBroadcast,
  isExtRequest,
  parseDaemonMessage,
} from "../src/shared/protocol";
import { DEFAULT_SETTINGS, sanitizeSettings } from "../src/shared/storage";

describe("protocol runtime guards", () => {
  test("parses valid v=1 pong, verdict, and error responses", () => {
    expect(
      parseDaemonMessage({
        v: 1,
        id: "1",
        type: "pong",
        mode: "Standard",
        paused: false,
        active_ep: "directml",
      }),
    ).toEqual({
      v: 1,
      id: "1",
      type: "pong",
      mode: "Standard",
      paused: false,
      active_ep: "directml",
    });

    const verdict = parseDaemonMessage({
      v: 1,
      id: "2",
      type: "verdict",
      stream_id: "tab:1",
      mode: "Strict",
      paused: false,
      infer_ms: 78.5,
      active_ep: "directml",
      regions: [
        {
          track_id: 1,
          class_id: 1,
          score: 0.74,
          blur: true,
          x1: 0.1,
          y1: 0.2,
          x2: 0.6,
          y2: 0.9,
          held: false,
        },
      ],
    });
    expect(verdict?.type).toBe("verdict");
    if (verdict?.type === "verdict") {
      expect(verdict.regions).toHaveLength(1);
      expect(verdict.regions[0]?.blur).toBe(true);
    }

    expect(
      parseDaemonMessage({
        v: 1,
        id: "3",
        type: "error",
        code: "bad_json",
        message: "malformed",
      }),
    )?.toMatchObject({ type: "error", code: "bad_json" });
  });

  test("rejects wrong version, unknown type, and malformed region", () => {
    expect(
      parseDaemonMessage({
        v: 2,
        id: "1",
        type: "pong",
        mode: "Standard",
        paused: false,
        active_ep: "cpu",
      }),
    ).toBeNull();

    expect(parseDaemonMessage({ v: 1, id: "1", type: "unknown" })).toBeNull();

    expect(
      parseDaemonMessage({
        v: 1,
        id: "1",
        type: "verdict",
        stream_id: "s",
        mode: "Standard",
        paused: false,
        infer_ms: 10,
        active_ep: "cpu",
        regions: [{ track_id: "bad" }],
      }),
    ).toBeNull();
  });

  test("validates internal extension messages and policy broadcasts", () => {
    expect(isExtRequest({ type: "ext_set_mode", mode: "strict" })).toBe(true);
    expect(isExtRequest({ type: "ext_set_mode", mode: "bogus" })).toBe(false);
    expect(
      isExtPolicyChangedBroadcast({
        type: "ext_policy_changed",
        policy: {
          connected: true,
          mode: "Standard",
          paused: false,
          activeEp: "directml",
          framesInferred: 2,
          failClosedTimeoutMs: 150,
          blurRadiusPx: 18,
          siteRules: { "example.com": "allow" },
          wsPort: 17845,
          hasToken: true,
          lastError: "",
        },
      }),
    ).toBe(true);
  });

  test("sanitizes storage settings with safe bounds", () => {
    const clean = sanitizeSettings({
      wsPort: 99999,
      token: "  abc123  ",
      failClosedTimeoutMs: 5,
      blurRadiusPx: 200,
      siteRules: {
        "WWW.YouTube.COM.": "force_strict",
        "bad.example": "invalid",
      },
    });
    expect(clean.wsPort).toBe(65535);
    expect(clean.token).toBe("abc123");
    expect(clean.failClosedTimeoutMs).toBe(50);
    expect(clean.blurRadiusPx).toBe(64);
    expect(clean.siteRules).toEqual({ "youtube.com": "force_strict" });
    expect(sanitizeSettings(null)).toEqual(DEFAULT_SETTINGS);
  });
});
