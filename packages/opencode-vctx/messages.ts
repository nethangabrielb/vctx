import type { SessionRequestMessage as Message } from "@opencode/plugin/promise/session";
import type { VctxContentBlock, VctxMessageLike } from "../core/types.ts";

type ToolMessage = Extract<Message, { role: "tool" }>;
type Result = ToolMessage["content"][number]["result"];
type Turn = VctxMessageLike & { source?: Message; timestamp?: string };

function output(result: Result): VctxContentBlock[] | undefined {
  if (result.type !== "content") {
    const text = typeof result.value === "string" ? result.value : JSON.stringify(result.value);
    return text === undefined ? undefined : [{ type: "text", text }];
  }
  const blocks: VctxContentBlock[] = [];
  for (const part of result.value) {
    if (part.type === "text") {
      blocks.push(part);
    } else {
      const prefix = "data:" + part.mime + ";base64,";
      if (!part.mime.startsWith("image/") || !part.uri.startsWith(prefix)) return undefined;
      blocks.push({ type: "image", mimeType: part.mime, data: part.uri.slice(prefix.length) });
    }
  }
  return blocks;
}

// One assistant can have many calls and one or more grouped result messages.
// Treat the whole group as opaque if any part cannot safely round-trip.
function appendGroup(turns: Turn[], assistant: Extract<Message, { role: "assistant" }>,
  messages: readonly Message[], start: number, end: number): boolean {
  const pending = new Set<string>();
  const content = [];
  for (const part of assistant.content) {
    if (part.type === "text" || part.type === "reasoning") {
      content.push(part);
    } else if (part.type === "tool-call" && !part.providerExecuted && !pending.has(part.id)) {
      pending.add(part.id);
      const args = part.input && typeof part.input === "object" ? part.input : { input: part.input };
      content.push({ type: "toolCall", id: part.id, name: part.name, arguments: args });
    } else {
      return false;
    }
  }
  turns.push({ source: assistant, role: "assistant", timestamp: assistant.id, content });
  for (let i = start; i < end; i++) {
    const source = messages[i] as ToolMessage;
    if (!source.content.length) return false;
    for (const part of source.content) {
      if (part.providerExecuted || !pending.delete(part.id)) return false;
      const blocks = output(part.result);
      if (!blocks) return false;
      turns.push({ source, role: "toolResult", toolName: part.name, toolCallId: part.id,
        content: blocks, isError: part.result.type === "error" });
    }
  }
  return pending.size === 0;
}

export function toTurns(messages: readonly Message[]): Turn[] {
  const turns: Turn[] = [];
  for (let i = 0; i < messages.length;) {
    const first = i;
    const source = messages[i++]!;
    if (source.role !== "assistant") {
      turns.push({ source, role: source.role, timestamp: source.id, content: source.content });
      continue;
    }
    while (messages[i]?.role === "tool") i++;
    const start = turns.length;
    if (!appendGroup(turns, source, messages, first + 1, i)) {
      turns.length = start;
      for (let j = first; j < i; j++) {
        const original = messages[j]!;
        turns.push({ source: original, role: "protected", timestamp: original.id, content: original.content });
      }
    }
  }
  return turns;
}

// Untouched messages keep their original provider metadata and grouping. The
// only new messages the generational engine emits are read_ref call/result pairs.
export function fromTurns(turns: readonly Turn[]): Message[] {
  const messages: Message[] = [];
  for (const turn of turns) {
    if (turn.source) {
      if (messages.at(-1) !== turn.source) messages.push(turn.source);
    } else if (turn.role === "assistant") {
      const [call] = turn.content as [{ id: string; arguments: { id: string } }];
      messages.push({ role: "assistant", content: [
        { type: "tool-call", id: call.id, name: "read_ref", input: call.arguments },
      ] });
    } else {
      const [block] = turn.content as [{ text: string }];
      messages.push({ role: "tool", content: [
        { type: "tool-result", id: turn.toolCallId!, name: "read_ref", result: { type: "text", value: block.text } },
      ] });
    }
  }
  return messages;
}
