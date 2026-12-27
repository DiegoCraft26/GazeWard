import {
  isExtPolicyChangedBroadcast,
  isRecord,
  type PolicySnapshot,
  type VerdictResp,
} from "../shared/protocol";
import { type ContentTransport, GazeWardContentController } from "./controller";

function createRuntimeTransport(): ContentTransport {
  return {
    async getInitialPolicy(domain: string): Promise<PolicySnapshot | null> {
      try {
        const resp: unknown = await chrome.runtime.sendMessage({
          type: "ext_get_state",
          domain,
        });
        if (isRecord(resp) && resp.ok === true && isRecord(resp.policy)) {
          return resp.policy as unknown as PolicySnapshot;
        }
        return null;
      } catch {
        return null;
      }
    },
    async inferFrame(
      streamId: string,
      domain: string,
      width: number,
      height: number,
      rgbB64: string,
    ): Promise<VerdictResp> {
      const resp: unknown = await chrome.runtime.sendMessage({
        type: "ext_infer_frame",
        streamId,
        domain,
        width,
        height,
        rgbB64,
      });
      if (isRecord(resp) && resp.ok === true && isRecord(resp.verdict)) {
        return resp.verdict as unknown as VerdictResp;
      }
      const msg =
        isRecord(resp) && typeof resp.error === "string"
          ? resp.error
          : "Inference failed";
      throw new Error(msg);
    },
    async inferImageUrl(
      streamId: string,
      domain: string,
      url: string,
      maxSide: number,
    ): Promise<VerdictResp> {
      const resp: unknown = await chrome.runtime.sendMessage({
        type: "ext_infer_image_url",
        streamId,
        domain,
        url,
        maxSide,
      });
      if (isRecord(resp) && resp.ok === true && isRecord(resp.verdict)) {
        return resp.verdict as unknown as VerdictResp;
      }
      const msg =
        isRecord(resp) && typeof resp.error === "string"
          ? resp.error
          : "Image URL inference failed";
      throw new Error(msg);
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

const controller = new GazeWardContentController(createRuntimeTransport());
void controller.start();

chrome.runtime.onMessage.addListener(
  (message: unknown, _sender, sendResponse) => {
    if (isRecord(message) && message.type === "ext_capture_active_miss") {
      const frame = controller.getLastCapturedFrame();
      if (frame) {
        sendResponse({
          ok: true,
          streamId: frame.streamId,
          rgbB64: frame.rgbB64,
        });
      } else {
        sendResponse({ ok: false, error: "No captured frame available" });
      }
    }
    return false;
  },
);
