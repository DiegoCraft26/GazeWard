export const PROTOCOL_VERSION = 1 as const;

export type Mode = "Strict" | "Standard";
export type ModeCommand = "strict" | "standard" | "pause" | "resume";
export type SiteAction = "allow" | "filter" | "force_strict";

export interface TrackedRegion {
  track_id: number;
  class_id: number;
  score: number;
  blur: boolean;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  held: boolean;
}

export interface PingReq {
  v: 1;
  id: string;
  type: "ping";
}

export interface GetStatusReq {
  v: 1;
  id: string;
  type: "get_status";
}

export interface SetModeReq {
  v: 1;
  id: string;
  type: "set_mode";
  mode: ModeCommand;
}

export interface SetSiteRuleReq {
  v: 1;
  id: string;
  type: "set_site_rule";
  domain: string;
  action: SiteAction;
}

export interface InferFrameReq {
  v: 1;
  id: string;
  type: "infer_frame";
  stream_id: string;
  domain: string;
  width: number;
  height: number;
  rgb_b64: string;
}

export interface FlagMissReq {
  v: 1;
  id: string;
  type: "flag_miss";
  stream_id: string;
  domain: string;
  note: string;
  rgb_b64?: string;
}

export type DaemonReq =
  | PingReq
  | GetStatusReq
  | SetModeReq
  | SetSiteRuleReq
  | InferFrameReq
  | FlagMissReq;

export interface PongResp {
  v: 1;
  type: "pong";
  id: string;
  mode: Mode;
  paused: boolean;
  active_ep: string;
}

export interface StatusResp {
  v: 1;
  type: "status";
  id: string;
  mode: Mode;
  paused: boolean;
  active_ep: string;
  frames_inferred: number;
  active_streams: number;
  score_threshold: number;
}

export interface AckResp {
  v: 1;
  type: "ack";
  id: string;
  mode: Mode;
  paused: boolean;
}

export interface VerdictResp {
  v: 1;
  type: "verdict";
  id: string;
  stream_id: string;
  mode: Mode;
  paused: boolean;
  infer_ms: number;
  active_ep: string;
  regions: TrackedRegion[];
}

export interface FlaggedResp {
  v: 1;
  type: "flagged";
  id: string;
  review_id: string;
}

export interface ErrResp {
  v: 1;
  type: "error";
  id: string;
  code: string;
  message: string;
}

export type DaemonResp =
  PongResp | StatusResp | AckResp | VerdictResp | FlaggedResp | ErrResp;

export interface PolicySnapshot {
  connected: boolean;
  mode: Mode;
  paused: boolean;
  activeEp: string;
  framesInferred: number;
  failClosedTimeoutMs: number;
  blurRadiusPx: number;
  siteRules: Record<string, SiteAction>;
  wsPort: number;
  hasToken: boolean;
  lastError: string;
}

export interface ExtGetStateReq {
  type: "ext_get_state";
  domain?: string;
}

export interface ExtSetModeReq {
  type: "ext_set_mode";
  mode: ModeCommand;
}

export interface ExtSetSiteRuleReq {
  type: "ext_set_site_rule";
  domain: string;
  action: SiteAction;
}

export interface ExtSetConnectionReq {
  type: "ext_set_connection";
  wsPort: number;
  token: string;
}

export interface ExtInferFrameReq {
  type: "ext_infer_frame";
  streamId: string;
  domain: string;
  width: number;
  height: number;
  rgbB64: string;
}

export interface ExtInferImageUrlReq {
  type: "ext_infer_image_url";
  streamId: string;
  domain: string;
  url: string;
  maxSide: number;
}

export interface ExtFlagMissReq {
  type: "ext_flag_miss";
  domain: string;
  note: string;
}

export interface ExtCaptureActiveMissReq {
  type: "ext_capture_active_miss";
}

export interface ExtPolicyChangedBroadcast {
  type: "ext_policy_changed";
  policy: PolicySnapshot;
}

export type ExtRequest =
  | ExtGetStateReq
  | ExtSetModeReq
  | ExtSetSiteRuleReq
  | ExtSetConnectionReq
  | ExtInferFrameReq
  | ExtInferImageUrlReq
  | ExtFlagMissReq
  | ExtCaptureActiveMissReq;

export interface ExtOkStateResp {
  ok: true;
  policy: PolicySnapshot;
  siteAction: SiteAction;
}

export interface ExtOkVerdictResp {
  ok: true;
  verdict: VerdictResp;
}

export interface ExtOkFlaggedResp {
  ok: true;
  reviewId: string;
}

export interface ExtOkFrameResp {
  ok: true;
  streamId: string;
  rgbB64: string;
}

export interface ExtErrResp {
  ok: false;
  error: string;
}

export function isRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

export function isFiniteNumber(val: unknown): val is number {
  return typeof val === "number" && Number.isFinite(val);
}

export function isMode(val: unknown): val is Mode {
  return val === "Strict" || val === "Standard";
}

export function isModeCommand(val: unknown): val is ModeCommand {
  return (
    val === "strict" ||
    val === "standard" ||
    val === "pause" ||
    val === "resume"
  );
}

export function isSiteAction(val: unknown): val is SiteAction {
  return val === "allow" || val === "filter" || val === "force_strict";
}

export function isTrackedRegion(val: unknown): val is TrackedRegion {
  if (!isRecord(val)) return false;
  return (
    isFiniteNumber(val.track_id) &&
    isFiniteNumber(val.class_id) &&
    isFiniteNumber(val.score) &&
    typeof val.blur === "boolean" &&
    isFiniteNumber(val.x1) &&
    isFiniteNumber(val.y1) &&
    isFiniteNumber(val.x2) &&
    isFiniteNumber(val.y2) &&
    typeof val.held === "boolean"
  );
}

export function parseDaemonMessage(raw: unknown): DaemonResp | null {
  if (!isRecord(raw)) return null;
  if (raw.v !== PROTOCOL_VERSION) return null;
  if (typeof raw.id !== "string" || typeof raw.type !== "string") return null;

  switch (raw.type) {
    case "pong": {
      if (
        !isMode(raw.mode) ||
        typeof raw.paused !== "boolean" ||
        typeof raw.active_ep !== "string"
      ) {
        return null;
      }
      return {
        v: 1,
        type: "pong",
        id: raw.id,
        mode: raw.mode,
        paused: raw.paused,
        active_ep: raw.active_ep,
      };
    }
    case "status": {
      if (
        !isMode(raw.mode) ||
        typeof raw.paused !== "boolean" ||
        typeof raw.active_ep !== "string" ||
        !isFiniteNumber(raw.frames_inferred) ||
        !isFiniteNumber(raw.active_streams) ||
        !isFiniteNumber(raw.score_threshold)
      ) {
        return null;
      }
      return {
        v: 1,
        type: "status",
        id: raw.id,
        mode: raw.mode,
        paused: raw.paused,
        active_ep: raw.active_ep,
        frames_inferred: raw.frames_inferred,
        active_streams: raw.active_streams,
        score_threshold: raw.score_threshold,
      };
    }
    case "ack": {
      if (!isMode(raw.mode) || typeof raw.paused !== "boolean") {
        return null;
      }
      return {
        v: 1,
        type: "ack",
        id: raw.id,
        mode: raw.mode,
        paused: raw.paused,
      };
    }
    case "verdict": {
      if (
        typeof raw.stream_id !== "string" ||
        !isMode(raw.mode) ||
        typeof raw.paused !== "boolean" ||
        !isFiniteNumber(raw.infer_ms) ||
        typeof raw.active_ep !== "string" ||
        !Array.isArray(raw.regions)
      ) {
        return null;
      }
      const regions: TrackedRegion[] = [];
      for (const item of raw.regions) {
        if (!isTrackedRegion(item)) return null;
        regions.push(item);
      }
      return {
        v: 1,
        type: "verdict",
        id: raw.id,
        stream_id: raw.stream_id,
        mode: raw.mode,
        paused: raw.paused,
        infer_ms: raw.infer_ms,
        active_ep: raw.active_ep,
        regions,
      };
    }
    case "flagged": {
      if (typeof raw.review_id !== "string") return null;
      return {
        v: 1,
        type: "flagged",
        id: raw.id,
        review_id: raw.review_id,
      };
    }
    case "error": {
      if (typeof raw.code !== "string" || typeof raw.message !== "string") {
        return null;
      }
      return {
        v: 1,
        type: "error",
        id: raw.id,
        code: raw.code,
        message: raw.message,
      };
    }
    default:
      return null;
  }
}

export function isExtRequest(raw: unknown): raw is ExtRequest {
  if (!isRecord(raw) || typeof raw.type !== "string") return false;
  switch (raw.type) {
    case "ext_get_state":
      return raw.domain === undefined || typeof raw.domain === "string";
    case "ext_set_mode":
      return isModeCommand(raw.mode);
    case "ext_set_site_rule":
      return typeof raw.domain === "string" && isSiteAction(raw.action);
    case "ext_set_connection":
      return isFiniteNumber(raw.wsPort) && typeof raw.token === "string";
    case "ext_infer_frame":
      return (
        typeof raw.streamId === "string" &&
        typeof raw.domain === "string" &&
        isFiniteNumber(raw.width) &&
        isFiniteNumber(raw.height) &&
        typeof raw.rgbB64 === "string"
      );
    case "ext_infer_image_url":
      return (
        typeof raw.streamId === "string" &&
        typeof raw.domain === "string" &&
        typeof raw.url === "string" &&
        isFiniteNumber(raw.maxSide)
      );
    case "ext_flag_miss":
      return typeof raw.domain === "string" && typeof raw.note === "string";
    case "ext_capture_active_miss":
      return true;
    default:
      return false;
  }
}

export function isPolicySnapshot(raw: unknown): raw is PolicySnapshot {
  if (!isRecord(raw)) return false;
  if (
    typeof raw.connected !== "boolean" ||
    !isMode(raw.mode) ||
    typeof raw.paused !== "boolean" ||
    typeof raw.activeEp !== "string" ||
    !isFiniteNumber(raw.framesInferred) ||
    !isFiniteNumber(raw.failClosedTimeoutMs) ||
    !isFiniteNumber(raw.blurRadiusPx) ||
    !isRecord(raw.siteRules) ||
    !isFiniteNumber(raw.wsPort) ||
    typeof raw.hasToken !== "boolean" ||
    typeof raw.lastError !== "string"
  ) {
    return false;
  }
  for (const val of Object.values(raw.siteRules)) {
    if (!isSiteAction(val)) return false;
  }
  return true;
}

export function isExtPolicyChangedBroadcast(
  raw: unknown,
): raw is ExtPolicyChangedBroadcast {
  return (
    isRecord(raw) &&
    raw.type === "ext_policy_changed" &&
    isPolicySnapshot(raw.policy)
  );
}
