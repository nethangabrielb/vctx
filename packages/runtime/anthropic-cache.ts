import { createHash } from "node:crypto";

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
const VCTX_GEN_TEXT_RE = /^\[(gen_\d+)(?::|, continued\])/;

export interface AnthropicCacheControl {
  type: "ephemeral";
  ttl?: string;
}

export interface AnthropicCapsulePin {
  genId: string;
  toolUseId?: string;
  absBlock: number;
  prefixHash?: string;
}

export interface PinAnthropicCapsuleResult<T> {
  payload: T;
  pinned: boolean;
  nextPin: AnthropicCapsulePin | undefined;
  reseeded?: boolean;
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

interface CacheControlMarker {
  /** Message index in `payload.messages`, or `-1` for `tools` / `system` (which precede all messages). */
  msgIdx: number;
  blockIdx: number;
  control: AnthropicCacheControl;
}

function inspectExistingCacheControl(payload: Record<string, unknown>): {
  automatic: boolean;
  count: number;
  markers: CacheControlMarker[];
} {
  // Conservatively skip when top-level automatic caching is configured.
  if (isObjectRecord(payload.cache_control)) {
    return { automatic: true, count: 0, markers: [] };
  }

  const markers: CacheControlMarker[] = [];

  const visit = (item: unknown, msgIdx: number, blockIdx: number): void => {
    if (!isObjectRecord(item)) return;
    if (isCacheControl(item.cache_control)) {
      markers.push({ msgIdx, blockIdx, control: item.cache_control });
    }
  };

  // Anthropic evaluates cache prefix in wire order: tools -> system -> messages.
  if (Array.isArray(payload.tools)) {
    for (const tool of payload.tools) visit(tool, -1, -1);
  }
  if (Array.isArray(payload.system)) {
    for (const block of payload.system) visit(block, -1, -1);
  }
  if (Array.isArray(payload.messages)) {
    for (let m = 0; m < payload.messages.length; m++) {
      const msg = payload.messages[m];
      if (!isObjectRecord(msg) || !Array.isArray(msg.content)) continue;
      for (let b = 0; b < msg.content.length; b++) {
        visit(msg.content[b], m, b);
      }
    }
  }
  return { automatic: false, count: markers.length, markers };
}

function resolvePinTemplate(
  markers: readonly CacheControlMarker[],
  targetMsgIdx: number,
  targetBlockIdx: number,
): AnthropicCacheControl | undefined {
  // Copy the nearest marker before the pin so TTL ordering stays monotonically non-increasing
  // (e.g. 1h tools + 5m system -> 1h, 5m, 5m, 5m instead of 1h, 5m, 1h, 5m).
  // If no marker precedes the pin, copy the nearest following marker to avoid placing a shorter TTL before it.
  let nearestBefore: AnthropicCacheControl | undefined;
  let nearestAfter: AnthropicCacheControl | undefined;
  for (const marker of markers) {
    const isBefore =
      marker.msgIdx < targetMsgIdx ||
      (marker.msgIdx === targetMsgIdx && marker.blockIdx < targetBlockIdx);
    if (isBefore) {
      nearestBefore = marker.control;
    } else if (!nearestAfter) {
      nearestAfter = marker.control;
    }
  }
  return nearestBefore ?? nearestAfter;
}

function extractFrozenCapsule(
  block: Record<string, unknown>,
): { genId: string; toolUseId?: string } | undefined {
  if (block.type !== "tool_result") return undefined;

  if (typeof block.tool_use_id === "string" && block.tool_use_id.length > 0) {
    const idMatch = VCTX_GEN_TOOL_ID_RE.exec(block.tool_use_id);
    // Reject non-synthetic tool_use_ids (e.g. an ordinary read_ref call quoting a capsule).
    if (!idMatch?.[1]) return undefined;
    return { genId: idMatch[1], toolUseId: block.tool_use_id };
  }

  // Fallback for synthetic ID-less fixtures: recognize both real VCTX header forms.
  if (typeof block.content === "string") {
    const textMatch = VCTX_GEN_TEXT_RE.exec(block.content);
    if (textMatch?.[1]) return { genId: textMatch[1] };
  } else if (Array.isArray(block.content)) {
    for (const part of block.content) {
      if (!isObjectRecord(part) || part.type !== "text" || typeof part.text !== "string") continue;
      const textMatch = VCTX_GEN_TEXT_RE.exec(part.text);
      if (textMatch?.[1]) return { genId: textMatch[1] };
      break;
    }
  }
  return undefined;
}

function stripCacheControl(value: unknown): unknown {
  if (!isObjectRecord(value) || !("cache_control" in value)) return value;
  const copy: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value)) {
    if (k !== "cache_control") copy[k] = v;
  }
  return copy;
}

function stableJson(value: unknown): string {
  try {
    return JSON.stringify(value) ?? "";
  } catch {
    return String(value);
  }
}

export function isAnthropicCapsulePinEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  const raw = env.VCTX_ANTHROPIC_PIN_CAPSULES?.trim().toLowerCase();
  if (!raw) return true;
  return raw !== "0" && raw !== "false" && raw !== "off" && raw !== "no";
}

interface CapsuleCandidate {
  msgIdx: number;
  blockIdx: number;
  absBlock: number;
  genId: string;
  toolUseId?: string;
  prefixHash: string;
}

function findPriorAnchor(
  capsules: readonly CapsuleCandidate[],
  lastPin: AnthropicCapsulePin,
): number {
  const matches: number[] = [];
  for (let i = 0; i < capsules.length; i++) {
    const c = capsules[i]!;
    if (c.absBlock !== lastPin.absBlock) continue;
    if (lastPin.prefixHash && c.prefixHash !== lastPin.prefixHash) continue;
    if (lastPin.toolUseId) {
      if (c.toolUseId === lastPin.toolUseId) matches.push(i);
    } else if (!c.toolUseId && c.genId === lastPin.genId) {
      matches.push(i);
    }
  }
  return matches.length === 1 ? matches[0]! : -1;
}

export function pinAnthropicFrozenCapsule<T>(
  payload: T,
  lastPin: AnthropicCapsulePin | undefined,
): PinAnthropicCapsuleResult<T> {
  if (!isObjectRecord(payload) || !Array.isArray(payload.messages) || payload.messages.length < 2) {
    return { payload, pinned: false, nextPin: lastPin };
  }

  const { automatic, count, markers } = inspectExistingCacheControl(payload);
  // Respect cacheRetention === "none" (count === 0), automatic mode, and Anthropic's 4-breakpoint limit.
  if (automatic || count === 0 || count >= ANTHROPIC_MAX_BREAKPOINTS) {
    return { payload, pinned: false, nextPin: lastPin };
  }

  const messages = payload.messages as unknown[];
  const lastMsgIdx = messages.length - 1;
  const capsules: CapsuleCandidate[] = [];

  // Rolling prefix hash (excluding cache_control markers) detects any earlier rewrite/shift.
  const hasher = createHash("sha256");
  if (Array.isArray(payload.tools)) {
    hasher.update("T:");
    for (const tool of payload.tools) hasher.update(stableJson(stripCacheControl(tool)));
  }
  if (Array.isArray(payload.system)) {
    hasher.update("S:");
    for (const blk of payload.system) hasher.update(stableJson(stripCacheControl(blk)));
  } else if (typeof payload.system === "string") {
    hasher.update("S:");
    hasher.update(payload.system);
  }

  let absBlock = 0;
  for (let m = 0; m < messages.length; m++) {
    const msg = messages[m];
    if (!isObjectRecord(msg)) continue;
    hasher.update(`|M${m}:${String(msg.role ?? "")}:`);

    if (typeof msg.content === "string") {
      hasher.update(msg.content);
      absBlock += 1;
      continue;
    }

    if (!Array.isArray(msg.content)) continue;
    for (let b = 0; b < msg.content.length; b++) {
      const block = msg.content[b];
      hasher.update(`#B${b}:`);
      hasher.update(stableJson(stripCacheControl(block)));

      if (m < lastMsgIdx && msg.role === "user" && isObjectRecord(block)) {
        const extracted = extractFrozenCapsule(block);
        if (extracted && !isCacheControl(block.cache_control)) {
          const prefixHash = hasher.copy().digest("hex").slice(0, 16);
          capsules.push({
            msgIdx: m,
            blockIdx: b,
            absBlock,
            genId: extracted.genId,
            toolUseId: extracted.toolUseId,
            prefixHash,
          });
        }
      }
      absBlock += 1;
    }
  }

  if (capsules.length === 0) {
    return { payload, pinned: false, nextPin: undefined };
  }

  const latest = capsules[capsules.length - 1]!;
  let target = latest;
  let reseeded = false;

  if (lastPin) {
    const prevIdx = findPriorAnchor(capsules, lastPin);
    if (prevIdx >= 0) {
      const prev = capsules[prevIdx]!;
      if (latest.absBlock - prev.absBlock > ANTHROPIC_SAFE_LOOKBACK_STEP) {
        let stepped: CapsuleCandidate | undefined;
        for (let i = prevIdx + 1; i < capsules.length; i++) {
          if (capsules[i]!.absBlock - prev.absBlock <= ANTHROPIC_SAFE_LOOKBACK_STEP) {
            stepped = capsules[i]!;
          } else {
            break;
          }
        }
        if (stepped) {
          target = stepped;
        } else {
          // No later capsule fits inside the 18-block step; reseed at latest rather than stalling.
          target = latest;
          reseeded = true;
        }
      }
    } else {
      // Prior anchor disappeared, shifted, or its preceding prefix changed.
      reseeded = true;
    }
  }

  const template = resolvePinTemplate(markers, target.msgIdx, target.blockIdx);
  if (!template) {
    return { payload, pinned: false, nextPin: lastPin };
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
  const nextPin: AnthropicCapsulePin = {
    genId: target.genId,
    ...(target.toolUseId ? { toolUseId: target.toolUseId } : {}),
    absBlock: target.absBlock,
    prefixHash: target.prefixHash,
  };
  return {
    payload: nextPayload,
    pinned: true,
    nextPin,
    ...(reseeded ? { reseeded: true } : {}),
  };
}
