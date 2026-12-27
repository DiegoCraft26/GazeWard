import { describe, expect, test } from "bun:test";
import type { TrackedRegion } from "../src/shared/protocol";
import {
  createMediaSlot,
  onManualReveal,
  onPolicyChange,
  onTimeout,
  onVerdict,
  toDataGwState,
} from "../src/shared/state_machine";

const BLUR_REGION: TrackedRegion = {
  track_id: 1,
  class_id: 0,
  score: 0.9,
  blur: true,
  x1: 0.1,
  y1: 0.1,
  x2: 0.6,
  y2: 0.9,
  held: false,
};

const KEEP_REGION: TrackedRegion = {
  track_id: 2,
  class_id: 2,
  score: 0.95,
  blur: false,
  x1: 0.2,
  y1: 0.1,
  x2: 0.8,
  y2: 0.9,
  held: false,
};

describe("fail-closed media state machine", () => {
  test("starts pending_preblur and degrades to placeholder on timeout", () => {
    const s0 = createMediaSlot();
    expect(s0.state).toBe("pending_preblur");
    expect(toDataGwState(s0.state)).toBe("pending");

    const s1 = onTimeout(s0);
    expect(s1.state).toBe("placeholder");
    expect(toDataGwState(s1.state)).toBe("placeholder");
  });

  test("upgrades placeholder cleanly on late daemon verdict", () => {
    const s0 = onTimeout(createMediaSlot());
    const masked = onVerdict(s0, [BLUR_REGION], 100);
    expect(masked.state).toBe("masked");
    expect(masked.regions).toHaveLength(1);

    const cleared = onVerdict(s0, [KEEP_REGION], 200);
    expect(cleared.state).toBe("clear");
    expect(toDataGwState(cleared.state)).toBe("clear");
  });

  test("timeout does not overwrite resolved clear/masked/revealed slots", () => {
    const clear = onVerdict(createMediaSlot(), [KEEP_REGION], 10);
    expect(onTimeout(clear).state).toBe("clear");

    const masked = onVerdict(createMediaSlot(), [BLUR_REGION], 10);
    expect(onTimeout(masked).state).toBe("masked");

    const revealed = onManualReveal(onTimeout(createMediaSlot()));
    expect(revealed.state).toBe("revealed");
    expect(onVerdict(revealed, [BLUR_REGION], 50).state).toBe("revealed");
    expect(onPolicyChange(revealed, false).state).toBe("revealed");
  });

  test("policy change bypasses immediately and re-arms preblur on resume", () => {
    const masked = onVerdict(createMediaSlot(), [BLUR_REGION], 10);
    const bypassed = onPolicyChange(masked, true);
    expect(bypassed.state).toBe("clear");
    expect(bypassed.regions).toHaveLength(0);

    const resumed = onPolicyChange(bypassed, false);
    expect(resumed.state).toBe("pending_preblur");
  });
});
