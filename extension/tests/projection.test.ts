import { describe, expect, test } from "bun:test";
import { projectNormalizedBox } from "../src/content/projection";

describe("projectNormalizedBox", () => {
  test("passes clamped coordinates through for fill", () => {
    const out = projectNormalizedBox(
      { x1: -0.1, y1: 0.2, x2: 0.8, y2: 1.2 },
      375,
      500,
      300,
      320,
      "fill",
    );
    expect(out).toEqual({ x1: 0, y1: 0.2, x2: 0.8, y2: 1 });
  });

  test("projects portrait image inside object-fit: cover landscape card", () => {
    // 375x500 scaled to width 300 => rendered 300x400, centered oy=-40 inside 300x320.
    const out = projectNormalizedBox(
      { x1: 0.3, y1: 0.25, x2: 0.6, y2: 0.95 },
      375,
      500,
      300,
      320,
      "cover",
      "50% 50%",
    );
    expect(out).not.toBeNull();
    expect(out?.x1).toBeCloseTo(0.3, 5);
    expect(out?.x2).toBeCloseTo(0.6, 5);
    // y1 = (0.25*400 - 40)/320 = 60/320 = 0.1875; y2 = (0.95*400 - 40)/320 = 340/320 => clamped 1
    expect(out?.y1).toBeCloseTo(0.1875, 5);
    expect(out?.y2).toBeCloseTo(1, 5);
  });

  test("returns null when region is completely cropped out under cover", () => {
    // Top 40px of 400px rendered height is normalized y in [0, 0.1].
    const out = projectNormalizedBox(
      { x1: 0.2, y1: 0, x2: 0.8, y2: 0.09 },
      375,
      500,
      300,
      320,
      "cover",
      "50% 50%",
    );
    expect(out).toBeNull();
  });

  test("projects letterboxed object-fit: contain and object-position top", () => {
    // Portrait 200x400 in 400x400 => contain renders 200x400 centered at ox=100, oy=0.
    const contained = projectNormalizedBox(
      { x1: 0, y1: 0, x2: 1, y2: 1 },
      200,
      400,
      400,
      400,
      "contain",
    );
    expect(contained).toEqual({ x1: 0.25, y1: 0, x2: 0.75, y2: 1 });

    // object-position: 50% 0% keeps top aligned (oy=0).
    const topAligned = projectNormalizedBox(
      { x1: 0.2, y1: 0.25, x2: 0.8, y2: 0.75 },
      375,
      500,
      300,
      320,
      "cover",
      "50% 0%",
    );
    expect(topAligned?.y1).toBeCloseTo(100 / 320, 5);
    expect(topAligned?.y2).toBeCloseTo(300 / 320, 5);
  });
});
