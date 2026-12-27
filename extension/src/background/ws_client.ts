import {
  type DaemonReq,
  type DaemonResp,
  type Mode,
  type ModeCommand,
  PROTOCOL_VERSION,
  parseDaemonMessage,
  type SiteAction,
  type StatusResp,
  type VerdictResp,
} from "../shared/protocol";

export interface WebSocketLike {
  readonly readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { readonly data: unknown }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

export type WebSocketCtor = new (url: string) => WebSocketLike;

export interface DaemonClientState {
  connected: boolean;
  mode: Mode;
  paused: boolean;
  activeEp: string;
  framesInferred: number;
  lastError: string;
  wsPort: number;
  hasToken: boolean;
}

export type TimerHandle = ReturnType<typeof setTimeout>;

export interface DaemonWsClientOptions {
  wsPort: number;
  token: string;
  siteRules?: Readonly<Record<string, SiteAction>>;
  wsCtor?: WebSocketCtor;
  rpcTimeoutMs?: number;
  keepaliveMs?: number;
  setTimeoutFn?: (fn: () => void, ms: number) => TimerHandle;
  clearTimeoutFn?: (id: TimerHandle) => void;
  setIntervalFn?: (fn: () => void, ms: number) => TimerHandle;
  clearIntervalFn?: (id: TimerHandle) => void;
  onStateChange?: (state: DaemonClientState) => void;
}

interface PendingRpc {
  resolve: (resp: DaemonResp) => void;
  reject: (err: Error) => void;
  timer: TimerHandle;
}

const WS_OPEN = 1;
export const DEFAULT_KEEPALIVE_MS = 20_000;
export const DEFAULT_RPC_TIMEOUT_MS = 4_000;
export const BACKOFF_STEPS_MS = [500, 1000, 2000, 4000, 8000, 15000] as const;

function defaultWsCtor(url: string): WebSocketLike {
  return new WebSocket(url) as unknown as WebSocketLike;
}

export class DaemonWsClient {
  private wsPort: number;
  private token: string;
  private siteRules: Record<string, SiteAction>;
  private readonly wsCtor: WebSocketCtor;
  private readonly rpcTimeoutMs: number;
  private readonly keepaliveMs: number;
  private readonly setTimeoutFn: (fn: () => void, ms: number) => TimerHandle;
  private readonly clearTimeoutFn: (id: TimerHandle) => void;
  private readonly setIntervalFn: (fn: () => void, ms: number) => TimerHandle;
  private readonly clearIntervalFn: (id: TimerHandle) => void;
  private readonly onStateChange:
    | ((state: DaemonClientState) => void)
    | undefined;

  private ws: WebSocketLike | null = null;
  private nextId = 1;
  private pending = new Map<string, PendingRpc>();
  private reconnectTimer: TimerHandle | null = null;
  private keepaliveTimer: TimerHandle | null = null;
  private backoffIdx = 0;
  private stopped = false;

  private state: DaemonClientState;

  constructor(options: DaemonWsClientOptions) {
    this.wsPort = options.wsPort;
    this.token = options.token;
    this.siteRules = options.siteRules ? { ...options.siteRules } : {};
    this.wsCtor = options.wsCtor ?? (defaultWsCtor as unknown as WebSocketCtor);
    this.rpcTimeoutMs = options.rpcTimeoutMs ?? DEFAULT_RPC_TIMEOUT_MS;
    this.keepaliveMs = options.keepaliveMs ?? DEFAULT_KEEPALIVE_MS;
    this.setTimeoutFn =
      options.setTimeoutFn ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimeoutFn = options.clearTimeoutFn ?? ((id) => clearTimeout(id));
    this.setIntervalFn =
      options.setIntervalFn ?? ((fn, ms) => setInterval(fn, ms));
    this.clearIntervalFn =
      options.clearIntervalFn ?? ((id) => clearInterval(id));
    this.onStateChange = options.onStateChange;

    this.state = {
      connected: false,
      mode: "Standard",
      paused: false,
      activeEp: "",
      framesInferred: 0,
      lastError: options.token ? "" : "Token required",
      wsPort: options.wsPort,
      hasToken: options.token.length > 0,
    };
  }

  getState(): DaemonClientState {
    return { ...this.state };
  }

  start(): void {
    this.stopped = false;
    this.connectNow();
  }

  stop(): void {
    this.stopped = true;
    this.clearReconnect();
    this.clearKeepalive();
    if (this.ws) {
      const sock = this.ws;
      this.ws = null;
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      try {
        sock.close();
      } catch {
        // Ignore close errors during shutdown.
      }
    }
    this.rejectAllPending("Daemon client stopped");
    this.updateState({ connected: false });
  }

  updateConnection(
    wsPort: number,
    token: string,
    siteRules?: Readonly<Record<string, SiteAction>>,
  ): void {
    this.wsPort = wsPort;
    this.token = token;
    if (siteRules) {
      this.siteRules = { ...siteRules };
    }
    this.backoffIdx = 0;
    this.stop();
    this.updateState({
      wsPort,
      hasToken: token.length > 0,
      lastError: token ? "" : "Token required",
    });
    this.stopped = false;
    this.connectNow();
  }

  setLocalSiteRules(siteRules: Readonly<Record<string, SiteAction>>): void {
    this.siteRules = { ...siteRules };
  }

  private updateState(patch: Partial<DaemonClientState>): void {
    this.state = { ...this.state, ...patch };
    this.onStateChange?.(this.getState());
  }

  private clearReconnect(): void {
    if (this.reconnectTimer !== null) {
      this.clearTimeoutFn(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private clearKeepalive(): void {
    if (this.keepaliveTimer !== null) {
      this.clearIntervalFn(this.keepaliveTimer);
      this.keepaliveTimer = null;
    }
  }

  private startKeepalive(): void {
    this.clearKeepalive();
    this.keepaliveTimer = this.setIntervalFn(() => {
      if (this.ws && this.ws.readyState === WS_OPEN) {
        void this.ping().catch(() => {
          // Disconnect handler will schedule reconnect.
        });
      }
    }, this.keepaliveMs);
  }

  private scheduleReconnect(): void {
    if (this.stopped || !this.token) return;
    if (this.reconnectTimer !== null) return;
    const step =
      BACKOFF_STEPS_MS[
        Math.min(this.backoffIdx, BACKOFF_STEPS_MS.length - 1)
      ] ?? 15000;
    this.backoffIdx = Math.min(
      this.backoffIdx + 1,
      BACKOFF_STEPS_MS.length - 1,
    );
    this.reconnectTimer = this.setTimeoutFn(() => {
      this.reconnectTimer = null;
      this.connectNow();
    }, step);
  }

  private connectNow(): void {
    if (this.stopped) return;
    if (!this.token) {
      this.updateState({ connected: false, lastError: "Token required" });
      return;
    }
    this.clearReconnect();
    const url = `ws://127.0.0.1:${this.wsPort}/ws?token=${encodeURIComponent(this.token)}`;
    let sock: WebSocketLike;
    try {
      sock = new this.wsCtor(url);
    } catch (err) {
      this.updateState({
        connected: false,
        lastError: err instanceof Error ? err.message : String(err),
      });
      this.scheduleReconnect();
      return;
    }
    this.ws = sock;

    sock.onopen = () => {
      if (this.ws !== sock) return;
      this.backoffIdx = 0;
      this.updateState({ connected: true, lastError: "" });
      this.startKeepalive();
      void this.syncOnOpen();
    };

    sock.onmessage = (ev) => {
      if (this.ws !== sock) return;
      if (typeof ev.data !== "string") return;
      let parsedJson: unknown;
      try {
        parsedJson = JSON.parse(ev.data);
      } catch {
        return;
      }
      const resp = parseDaemonMessage(parsedJson);
      if (!resp) return;

      if (resp.type === "pong" || resp.type === "ack") {
        this.updateState({
          mode: resp.mode,
          paused: resp.paused,
          ...(resp.type === "pong" ? { activeEp: resp.active_ep } : {}),
        });
      } else if (resp.type === "status") {
        this.updateState({
          mode: resp.mode,
          paused: resp.paused,
          activeEp: resp.active_ep,
          framesInferred: resp.frames_inferred,
        });
      } else if (resp.type === "verdict") {
        this.updateState({
          mode: resp.mode,
          paused: resp.paused,
          activeEp: resp.active_ep,
        });
      }

      const pending = this.pending.get(resp.id);
      if (!pending) return;
      this.pending.delete(resp.id);
      this.clearTimeoutFn(pending.timer);
      if (resp.type === "error") {
        pending.reject(new Error(`${resp.code}: ${resp.message}`));
      } else {
        pending.resolve(resp);
      }
    };

    sock.onerror = () => {
      if (this.ws !== sock) return;
      this.updateState({ lastError: "Daemon unreachable" });
    };

    sock.onclose = () => {
      if (this.ws !== sock) return;
      this.ws = null;
      this.clearKeepalive();
      this.rejectAllPending("Daemon disconnected");
      this.updateState({ connected: false });
      this.scheduleReconnect();
    };
  }

  private async syncOnOpen(): Promise<void> {
    try {
      await this.getStatus();
      for (const [domain, action] of Object.entries(this.siteRules)) {
        await this.setSiteRule(domain, action);
      }
    } catch {
      // Keep socket usable; error surfaces on next state read.
    }
  }

  private rejectAllPending(reason: string): void {
    for (const [id, entry] of this.pending.entries()) {
      this.clearTimeoutFn(entry.timer);
      entry.reject(new Error(reason));
      this.pending.delete(id);
    }
  }

  private sendRpc<T extends DaemonResp>(
    makeReq: (id: string) => DaemonReq,
    expectedType: T["type"],
  ): Promise<T> {
    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      return Promise.reject(new Error("Daemon offline"));
    }
    const id = String(this.nextId++);
    const req = makeReq(id);
    return new Promise<T>((resolve, reject) => {
      const timer = this.setTimeoutFn(() => {
        if (this.pending.delete(id)) {
          reject(new Error(`RPC timeout for ${req.type}`));
        }
      }, this.rpcTimeoutMs);
      this.pending.set(id, {
        resolve: (resp) => {
          if (resp.type !== expectedType) {
            reject(
              new Error(
                `Unexpected response type ${resp.type} (expected ${expectedType})`,
              ),
            );
            return;
          }
          resolve(resp as T);
        },
        reject,
        timer,
      });
      try {
        this.ws?.send(JSON.stringify(req));
      } catch (err) {
        this.pending.delete(id);
        this.clearTimeoutFn(timer);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  ping(): Promise<DaemonResp> {
    return this.sendRpc(
      (id) => ({ v: PROTOCOL_VERSION, id, type: "ping" }),
      "pong",
    );
  }

  getStatus(): Promise<StatusResp> {
    return this.sendRpc<StatusResp>(
      (id) => ({ v: PROTOCOL_VERSION, id, type: "get_status" }),
      "status",
    );
  }

  setMode(mode: ModeCommand): Promise<DaemonResp> {
    return this.sendRpc(
      (id) => ({ v: PROTOCOL_VERSION, id, type: "set_mode", mode }),
      "ack",
    );
  }

  setSiteRule(domain: string, action: SiteAction): Promise<DaemonResp> {
    return this.sendRpc(
      (id) => ({
        v: PROTOCOL_VERSION,
        id,
        type: "set_site_rule",
        domain,
        action,
      }),
      "ack",
    );
  }

  inferFrame(
    streamId: string,
    domain: string,
    width: number,
    height: number,
    rgbB64: string,
  ): Promise<VerdictResp> {
    return this.sendRpc<VerdictResp>(
      (id) => ({
        v: PROTOCOL_VERSION,
        id,
        type: "infer_frame",
        stream_id: streamId,
        domain,
        width,
        height,
        rgb_b64: rgbB64,
      }),
      "verdict",
    );
  }

  flagMiss(
    streamId: string,
    domain: string,
    note: string,
    rgbB64?: string,
  ): Promise<Extract<DaemonResp, { type: "flagged" }>> {
    return this.sendRpc<Extract<DaemonResp, { type: "flagged" }>>(
      (id) => ({
        v: PROTOCOL_VERSION,
        id,
        type: "flag_miss",
        stream_id: streamId,
        domain,
        note,
        ...(rgbB64 ? { rgb_b64: rgbB64 } : {}),
      }),
      "flagged",
    );
  }
}
