import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { registerVctx } from "../runtime/index.ts";
import { describePiCall } from "./pi-capsule.ts";

export { formatAutoFlushNotification, formatFlushReason, registerVctx } from "../runtime/index.ts";
export { describePiCall } from "./pi-capsule.ts";

export default function piVctxExtension(pi: ExtensionAPI): void {
  registerVctx(pi, undefined, describePiCall);
}
