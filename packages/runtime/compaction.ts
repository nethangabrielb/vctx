import type { ContextEngine, RuntimeContextInfo, VctxMessageLike } from "../core/index.ts";

/**
 * Pi's compaction serializer (`serializeConversation`) truncates every `toolResult` message
 * at 2,000 characters. Keep projected VCTX capsule chunks safely under that limit so multi-turn
 * capsules are summarized intact rather than chopped off after the first ~2k chars.
 */
export const COMPACTION_CAPSULE_MAX_CHARS = 1_900;

export interface CompactionPreparationLike {
  messagesToSummarize?: VctxMessageLike[];
  turnPrefixMessages?: VctxMessageLike[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function sliceSafely(text: string, start: number, maxLen: number): number {
  let end = Math.min(text.length, start + maxLen);
  // Avoid splitting a UTF-16 surrogate pair across chunk boundaries.
  if (end < text.length && end > start) {
    const code = text.charCodeAt(end - 1);
    if (code >= 0xd800 && code <= 0xdbff) end -= 1;
  }
  return end > start ? end : Math.min(text.length, start + 1);
}

/** Splits text into chunks of at most `maxChars`, preferring line boundaries. */
export function splitCapsuleText(text: string, maxChars = COMPACTION_CAPSULE_MAX_CHARS): string[] {
  if (maxChars <= 0 || text.length <= maxChars) return [text];
  const chunks: string[] = [];
  let current = "";

  const pushOversizedLine = (line: string) => {
    let offset = 0;
    while (offset < line.length) {
      const end = sliceSafely(line, offset, maxChars);
      chunks.push(line.slice(offset, end));
      offset = end;
    }
  };

  for (const line of text.split("\n")) {
    if (line.length > maxChars) {
      if (current) {
        chunks.push(current);
        current = "";
      }
      pushOversizedLine(line);
      continue;
    }
    if (!current) {
      current = line;
    } else if (current.length + 1 + line.length <= maxChars) {
      current += `\n${line}`;
    } else {
      chunks.push(current);
      current = line;
    }
  }
  if (current) chunks.push(current);
  return chunks.length > 0 ? chunks : [""];
}

function extractCapsulePair(
  callMsg: VctxMessageLike,
  resultMsg: VctxMessageLike | undefined,
): { callBlock: Record<string, unknown>; callId: string; text: string } | undefined {
  if (callMsg.role !== "assistant" || !Array.isArray(callMsg.content) || callMsg.content.length !== 1) {
    return undefined;
  }
  const block = callMsg.content[0];
  if (!isRecord(block) || block.type !== "toolCall" || block.name !== "read_ref") return undefined;
  const callId = typeof block.id === "string" ? block.id : undefined;
  if (!callId || !callId.startsWith("vctx_")) return undefined;

  if (!resultMsg || resultMsg.role !== "toolResult" || resultMsg.toolCallId !== callId || resultMsg.toolName !== "read_ref") {
    return undefined;
  }
  if (!Array.isArray(resultMsg.content) || resultMsg.content.length !== 1) return undefined;
  const textBlock = resultMsg.content[0];
  if (!isRecord(textBlock) || textBlock.type !== "text" || typeof textBlock.text !== "string") return undefined;

  return { callBlock: block, callId, text: textBlock.text };
}

/**
 * Splits oversized VCTX capsule `read_ref` pairs into paired `(toolCall, toolResult)` chunks
 * under Pi's 2,000-character compaction tool-result limit, preserving strict call/result pairing.
 */
export function expandCapsulesForCompaction<T extends VctxMessageLike>(
  messages: readonly T[],
  maxChars = COMPACTION_CAPSULE_MAX_CHARS,
): T[] {
  const out: T[] = [];
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]!;
    const next = messages[i + 1];
    const capsule = extractCapsulePair(msg, next);
    if (!capsule || capsule.text.length <= maxChars) {
      out.push(msg);
      continue;
    }

    const chunks = splitCapsuleText(capsule.text, maxChars);
    const baseArgs = isRecord(capsule.callBlock.arguments) ? capsule.callBlock.arguments : {};
    for (let k = 0; k < chunks.length; k++) {
      const chunkId = k === 0 ? capsule.callId : `${capsule.callId}_p${k + 1}`;
      const chunkArgs = k === 0 ? baseArgs : { ...baseArgs, part: k + 1 };
      out.push(
        {
          ...msg,
          content: [{ ...capsule.callBlock, id: chunkId, arguments: chunkArgs }],
        } as T,
        {
          ...next!,
          toolCallId: chunkId,
          content: [{ type: "text", text: chunks[k]! }],
        } as T,
      );
    }
    i += 1; // consumed `next`
  }
  return out;
}

function projectMessageListInPlace(
  list: VctxMessageLike[] | undefined,
  engine: ContextEngine,
  runtimeInfo: RuntimeContextInfo,
): boolean {
  if (!Array.isArray(list) || list.length === 0) return false;
  const projected = engine.projectMessages(list, { ...runtimeInfo, allowFlush: false });
  if (!projected.didModify) return false;
  const compactionReady = expandCapsulesForCompaction(projected.messages);
  try {
    list.splice(0, list.length, ...compactionReady);
    return true;
  } catch {
    // If a host freezes preparation arrays, degrade gracefully to raw compaction.
    return false;
  }
}

/**
 * Projects Pi's compaction preparation message lists in place using VCTX's already-committed
 * folds (`allowFlush: false`), so built-in or extension compaction summarizes the folded history
 * instead of re-reading hundreds of thousands of raw folded tokens across many LLM chunk cycles.
 */
export function projectCompactionPreparation(
  preparation: CompactionPreparationLike | undefined,
  engine: ContextEngine,
  runtimeInfo: RuntimeContextInfo,
): boolean {
  if (!preparation || engine.getStats().flushCount === 0) return false;
  const changedHistory = projectMessageListInPlace(preparation.messagesToSummarize, engine, runtimeInfo);
  const changedPrefix = projectMessageListInPlace(preparation.turnPrefixMessages, engine, runtimeInfo);
  return changedHistory || changedPrefix;
}
