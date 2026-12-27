import {
  isExtPolicyChangedBroadcast,
  isPolicySnapshot,
  isRecord,
  isSiteAction,
  type ModeCommand,
  type PolicySnapshot,
  type SiteAction,
} from "../shared/protocol";
import { normalizeDomain } from "../shared/site_rules";
import {
  PopupController,
  type PopupStateResult,
  type PopupTransport,
} from "./controller";

function unwrapState(resp: unknown): PopupStateResult {
  if (
    isRecord(resp) &&
    resp.ok === true &&
    isPolicySnapshot(resp.policy) &&
    isSiteAction(resp.siteAction)
  ) {
    return { policy: resp.policy, siteAction: resp.siteAction };
  }
  const msg =
    isRecord(resp) && typeof resp.error === "string"
      ? resp.error
      : "Daemon request failed";
  throw new Error(msg);
}

function createRuntimePopupTransport(): PopupTransport {
  return {
    async getState(domain: string): Promise<PopupStateResult> {
      const resp: unknown = await chrome.runtime.sendMessage({
        type: "ext_get_state",
        domain,
      });
      return unwrapState(resp);
    },
    async setMode(mode: ModeCommand): Promise<PopupStateResult> {
      const resp: unknown = await chrome.runtime.sendMessage({
        type: "ext_set_mode",
        mode,
      });
      return unwrapState(resp);
    },
    async setSiteRule(
      domain: string,
      action: SiteAction,
    ): Promise<PopupStateResult> {
      const resp: unknown = await chrome.runtime.sendMessage({
        type: "ext_set_site_rule",
        domain,
        action,
      });
      return unwrapState(resp);
    },
    async flagMiss(
      domain: string,
      note: string,
    ): Promise<{ reviewId: string }> {
      const resp: unknown = await chrome.runtime.sendMessage({
        type: "ext_flag_miss",
        domain,
        note,
      });
      if (
        isRecord(resp) &&
        resp.ok === true &&
        typeof resp.reviewId === "string"
      ) {
        return { reviewId: resp.reviewId };
      }
      const msg =
        isRecord(resp) && typeof resp.error === "string"
          ? resp.error
          : "Flag Miss failed";
      throw new Error(msg);
    },
    async saveConnection(
      wsPort: number,
      token: string,
    ): Promise<PopupStateResult> {
      const resp: unknown = await chrome.runtime.sendMessage({
        type: "ext_set_connection",
        wsPort,
        token,
      });
      return unwrapState(resp);
    },
    onPolicyChanged(handler: (policy: PolicySnapshot) => void): () => void {
      const listener = (message: unknown): void => {
        if (isExtPolicyChangedBroadcast(message)) {
          handler(message.policy);
        }
      };
      chrome.runtime.onMessage.addListener(listener);
      return () => {
        chrome.runtime.onMessage.removeListener(listener);
      };
    },
  };
}

async function boot(): Promise<void> {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const activeUrl = tabs[0]?.url ?? "";
  const domain = normalizeDomain(activeUrl);
  const controller = new PopupController(
    document,
    createRuntimePopupTransport(),
    domain,
  );
  await controller.start();
}

void boot();
