import type { TrackedRegion } from "./protocol";

export type MediaState =
  "pending_preblur" | "clear" | "masked" | "placeholder" | "revealed";

export type DataGwState =
  "pending" | "clear" | "masked" | "placeholder" | "revealed";

export interface MediaSlot {
  state: MediaState;
  regions: TrackedRegion[];
  lastVerdictMs: number | null;
}

export function createMediaSlot(): MediaSlot {
  return {
    state: "pending_preblur",
    regions: [],
    lastVerdictMs: null,
  };
}

export function onTimeout(slot: MediaSlot): MediaSlot {
  if (slot.state === "pending_preblur") {
    return {
      state: "placeholder",
      regions: [],
      lastVerdictMs: slot.lastVerdictMs,
    };
  }
  return slot;
}

export function onVerdict(
  slot: MediaSlot,
  regions: readonly TrackedRegion[],
  nowMs: number,
): MediaSlot {
  if (slot.state === "revealed") {
    return {
      state: "revealed",
      regions: [...regions],
      lastVerdictMs: nowMs,
    };
  }
  const hasBlur = regions.some((r) => r.blur);
  return {
    state: hasBlur ? "masked" : "clear",
    regions: [...regions],
    lastVerdictMs: nowMs,
  };
}

export function onManualReveal(slot: MediaSlot): MediaSlot {
  return {
    state: "revealed",
    regions: slot.regions,
    lastVerdictMs: slot.lastVerdictMs,
  };
}

export function onPolicyChange(
  slot: MediaSlot,
  bypassOrPaused: boolean,
): MediaSlot {
  if (bypassOrPaused) {
    return {
      state: "clear",
      regions: [],
      lastVerdictMs: slot.lastVerdictMs,
    };
  }
  if (slot.state === "revealed") {
    return slot;
  }
  if (slot.state === "clear" || slot.state === "masked") {
    return {
      state: "pending_preblur",
      regions: [],
      lastVerdictMs: slot.lastVerdictMs,
    };
  }
  return slot;
}

export function toDataGwState(state: MediaState): DataGwState {
  return state === "pending_preblur" ? "pending" : state;
}
