/**
 * Places a 4th Anthropic prompt-caching breakpoint on the last frozen VCTX
 * `gen_###` capsule in `anthropic-messages` payloads.
 *
 * Pi/OMP normally uses 3 of Anthropic's 4 allowed `cache_control` breakpoints
 * (`tools[last]`, `system[0]`, and `messages[last]`). When VCTX folds a cold
 * batch into a new `gen_###` capsule, the trailing messages change so
 * `messages[last]` misses; without a mid-conversation breakpoint at the end of
 * the frozen prefix, Anthropic drops all the way back to `system + tools`.
 *
 * Pinning the 4th breakpoint onto the last frozen `gen_###` tool_result block
 * (stepping by <= 18 blocks to stay within Anthropic's 20-block lookback
 * window) keeps the entire immutable `[system][tools][gen_001..gen_k]` prefix
 * cached across every flush.
 */

const ANTHROPIC_MAX_BREAKPOINTS = 4;
const ANTHROPIC_SAFE_LOOKBACK_STEP = 18;
const VCTX_GEN_TOOL_ID_RE = /^vctx_(gen_\d+)_\d+$/;
const VCTX_GEN_TEXT_RE = /^\[(gen_\d+):/;

export interface AnthropicCacheControl {
  type: "ephemeral";
  ttl?: string;
}

export interface AnthropicCapsulePin {
  genId: string;
  absBlock: number;
}

export interface PinAnthropicCapsuleResult<T> {
  payload: T;
  pinned: boolean;
  nextPin: AnthropicCapsulePin | undefined;
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isCacheControl(value: unknown): value is AnthropicCacheControl {
  return isObjectRecord(value) && value.type === "ephemeral";
}

function cloneCacheControl(cc: AnthropicCacheControl): AnthropicCacheControl {
  return cc.ttl !== undefined ? { type: "ephemeral", ttl: cc.ttl } : { type: "ephemeral" };
}

function inspectExistingCacheControl(payload: Record<string, unknown>): {
  count: number;
  template: AnthropicCacheControl | undefined;
} {
  let count = 0;
  let template: AnthropicCacheControl | undefined;

  const visit = (item: unknown): void => {
    if (!isObjectRecord(item)) return;
    if (isCacheControl(item.cache_control)) {
      count += 1;
      template = item.cache_control;
    }
  };

  if (Array.isArray(payload.tools)) {
    for (const tool of payload.tools) visit(tool);
  }
  if (Array.isArray(payload.system)) {
    for (const block of payload.system) visit(block);
  }
  if (Array.isArray(payload.messages)) {
    for (const msg of payload.messages) {
      if (!isObjectRecord(msg) || !Array.isArray(msg.content)) continue;
      for (const block of msg.content) visit(block);
    }
  }
  return { count, template };
}

function extractFrozenCapsuleGenId(block: Record<string, unknown>): string | undefined {
  if (block.type !== "tool_result") return undefined;
  if (typeof block.tool_use_id === "string") {
    const idMatch = VCTX_GEN_TOOL_ID_RE.exec(block.tool_use_id);
    if (idMatch?.[1]) return idMatch[1];
  }
  if (typeof block.content === "string") {
    const textMatch = VCTX_GEN_TEXT_RE.exec(block.content);
    if (textMatch?.[1]) return textMatch[1];
  } else if (Array.isArray(block.content)) {
    for (const part of block.content) {
      if (!isObjectRecord(part) || part.type !== "text" || typeof part.text !== "string") continue;
      const textMatch = VCTX_GEN_TEXT_RE.exec(part.text);
      if (textMatch?.[1]) return textMatch[1];
    }
  }
  return undefined;
}

export function isAnthropicCapsulePinEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  const raw = env.VCTX_ANTHROPIC_PIN_CAPSULES?.trim().toLowerCase();
  if (!raw) return true;
  return raw !== "0" && raw !== "false" && raw !== "off" && raw !== "no";
}

export function pinAnthropicFrozenCapsule<T>(
  payload: T,
  lastPin: AnthropicCapsulePin | undefined,
): PinAnthropicCapsuleResult<T> {
  if (!isObjectRecord(payload) || !Array.isArray(payload.messages) || payload.messages.length < 2) {
    return { payload, pinned: false, nextPin: lastPin };
  }

  const { count, template } = inspectExistingCacheControl(payload);
  // Respect cacheRetention === "none" (count === 0) and never exceed Anthropic's 4-breakpoint limit.
  if (count === 0 || count >= ANTHROPIC_MAX_BREAKPOINTS || !template) {
    return { payload, pinned: false, nextPin: lastPin };
  }

  const messages = payload.messages as unknown[];
  const lastMsgIdx = messages.length - 1;
  const capsules: Array<{ msgIdx: number; blockIdx: number; absBlock: number; genId: string }> = [];

  let absBlock = 0;
  for (let m = 0; m < messages.length; m++) {
    const msg = messages[m];
    if (!isObjectRecord(msg) || !Array.isArray(msg.content)) continue;
    for (let b = 0; b < msg.content.length; b++) {
      const block = msg.content[b];
      if (m < lastMsgIdx && msg.role === "user" && isObjectRecord(block)) {
        const genId = extractFrozenCapsuleGenId(block);
        if (genId && !isCacheControl(block.cache_control)) {
          capsules.push({ msgIdx: m, blockIdx: b, absBlock, genId });
        }
      }
      absBlock += 1;
    }
  }

  if (capsules.length === 0) {
    return { payload, pinned: false, nextPin: undefined };
  }

  let target = capsules[capsules.length - 1]!;
  if (lastPin) {
    const prevIdx = capsules.findIndex((c) => c.genId === lastPin.genId);
    if (prevIdx >= 0) {
      const prev = capsules[prevIdx]!;
      if (target.absBlock - prev.absBlock > ANTHROPIC_SAFE_LOOKBACK_STEP) {
        let stepped = prev;
        for (let i = prevIdx + 1; i < capsules.length; i++) {
          if (capsules[i]!.absBlock - prev.absBlock <= ANTHROPIC_SAFE_LOOKBACK_STEP) {
            stepped = capsules[i]!;
          } else {
            break;
          }
        }
        target = stepped;
      }
    }
  }

  const origMsg = messages[target.msgIdx] as Record<string, unknown>;
  const origContent = origMsg.content as unknown[];
  const origBlock = origContent[target.blockIdx] as Record<string, unknown>;

  const nextBlock = { ...origBlock, cache_control: cloneCacheControl(template) };
  const nextContent = origContent.slice();
  nextContent[target.blockIdx] = nextBlock;

  const nextMessages = messages.slice();
  nextMessages[target.msgIdx] = { ...origMsg, content: nextContent };

  const nextPayload = { ...payload, messages: nextMessages } as T;
  return {
    payload: nextPayload,
    pinned: true,
    nextPin: { genId: target.genId, absBlock: target.absBlock },
  };
}
