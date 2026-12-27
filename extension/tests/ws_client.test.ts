import { describe, expect, test } from "bun:test";
import {
  BACKOFF_STEPS_MS,
  DaemonWsClient,
  type TimerHandle,
  type WebSocketLike,
} from "../src/background/ws_client";

class MockSocket implements WebSocketLike {
  static instances: MockSocket[] = [];
  readonly url: string;
  readyState = 0;
  sent: string[] = [];
  closed = false;
  onopen: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { readonly data: unknown }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onclose: ((ev: unknown) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    MockSocket.instances.push(this);
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.closed = true;
    this.readyState = 3;
  }

  emitOpen(): void {
    this.readyState = 1;
    this.onopen?.({});
  }

  emitJson(obj: unknown): void {
    this.onmessage?.({ data: JSON.stringify(obj) });
  }

  emitClose(): void {
    this.readyState = 3;
    this.onclose?.({});
  }
}

interface ScheduledTimer {
  fn: () => void;
  ms: number;
  repeat: boolean;
  cleared: boolean;
}

function createFakeTimers() {
  let next = 1;
  const timers = new Map<number, ScheduledTimer>();
  return {
    timers,
    setTimeoutFn: (fn: () => void, ms: number): TimerHandle => {
      const id = next++;
      timers.set(id, { fn, ms, repeat: false, cleared: false });
      return id as unknown as TimerHandle;
    },
    clearTimeoutFn: (handle: TimerHandle): void => {
      const entry = timers.get(handle as unknown as number);
      if (entry) entry.cleared = true;
    },
    setIntervalFn: (fn: () => void, ms: number): TimerHandle => {
      const id = next++;
      timers.set(id, { fn, ms, repeat: true, cleared: false });
      return id as unknown as TimerHandle;
    },
    clearIntervalFn: (handle: TimerHandle): void => {
      const entry = timers.get(handle as unknown as number);
      if (entry) entry.cleared = true;
    },
  };
}

describe("DaemonWsClient", () => {
  test("authenticates URL, syncs status/rules on open, and sends 20s keepalive ping", async () => {
    MockSocket.instances = [];
    const clock = createFakeTimers();
    const client = new DaemonWsClient({
      wsPort: 17845,
      token: "tok abc",
      siteRules: { "example.com": "allow" },
      wsCtor: MockSocket,
      keepaliveMs: 20_000,
      ...clock,
    });
    client.start();

    const sock = MockSocket.instances[0];
    expect(sock).toBeDefined();
    expect(sock?.url).toBe("ws://127.0.0.1:17845/ws?token=tok%20abc");

    sock?.emitOpen();
    expect(client.getState().connected).toBe(true);

    // First message sent on open is get_status
    const first = JSON.parse(sock?.sent[0] ?? "{}") as {
      id: string;
      type: string;
    };
    expect(first.type).toBe("get_status");
    sock?.emitJson({
      v: 1,
      id: first.id,
      type: "status",
      mode: "Strict",
      paused: false,
      active_ep: "directml",
      frames_inferred: 4,
      active_streams: 1,
      score_threshold: 0.35,
    });
    await Promise.resolve();
    expect(client.getState().mode).toBe("Strict");
    expect(client.getState().activeEp).toBe("directml");

    // 20s keepalive interval exists and fires ping
    const keepalive = [...clock.timers.values()].find(
      (t) => t.repeat && t.ms === 20_000 && !t.cleared,
    );
    expect(keepalive).toBeDefined();
    const beforeLen = sock?.sent.length ?? 0;
    keepalive?.fn();
    expect((sock?.sent.length ?? 0) > beforeLen).toBe(true);
    const pingMsg = JSON.parse(sock?.sent.at(-1) ?? "{}") as { type: string };
    expect(pingMsg.type).toBe("ping");

    client.stop();
  });

  test("rejects RPC on timeout and reconnects with bounded exponential backoff", async () => {
    MockSocket.instances = [];
    const clock = createFakeTimers();
    const client = new DaemonWsClient({
      wsPort: 17845,
      token: "secret",
      wsCtor: MockSocket,
      rpcTimeoutMs: 100,
      ...clock,
    });
    client.start();

    const sock1 = MockSocket.instances[0];
    sock1?.emitOpen();

    const rpcPromise = client.ping();
    const rpcTimer = [...clock.timers.values()]
      .filter((t) => !t.repeat && t.ms === 100 && !t.cleared)
      .at(-1);
    expect(rpcTimer).toBeDefined();
    rpcTimer?.fn();
    await expect(rpcPromise).rejects.toThrow("RPC timeout for ping");

    // Close triggers bounded exponential backoff (500ms -> 1000ms)
    sock1?.emitClose();
    const r1 = [...clock.timers.values()].find(
      (t) => !t.repeat && t.ms === BACKOFF_STEPS_MS[0] && !t.cleared,
    );
    expect(r1).toBeDefined();
    r1?.fn();
    expect(MockSocket.instances).toHaveLength(2);

    MockSocket.instances[1]?.emitClose();
    const r2 = [...clock.timers.values()].find(
      (t) => !t.repeat && t.ms === BACKOFF_STEPS_MS[1] && !t.cleared,
    );
    expect(r2).toBeDefined();
    client.stop();
  });
});
