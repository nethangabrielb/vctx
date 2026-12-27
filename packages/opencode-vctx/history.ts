import type { Plugin } from "@opencode/plugin";
import type { SessionRequestMessage as Message } from "@opencode/plugin/promise/session";
import { toTurns } from "./messages.ts";

type History = Awaited<ReturnType<Plugin.Context["session"]["context"]>>;

// Manual flush runs between requests. Lower completed calls the same way as
// OpenCode's context hook, using the original IDs so the next request can
// locate the capsule. Unsupported or interrupted groups stay in the prompt.
export function closedTurns(history: History) {
  const messages: Message[] = [];
  for (const item of history) {
    if (item.type === "user" || item.type === "synthetic") {
      messages.push({ role: "user", id: item.id, content: [{ type: "text", text: item.text }] });
      continue;
    }
    if (item.type !== "assistant") continue;
    const content: Extract<Message, { role: "assistant" }>["content"][number][] = [];
    const results: Extract<Message, { role: "tool" }>["content"][number][] = [];
    let complete = !!item.finish && !item.error;
    for (const part of item.content) {
      if (part.type !== "tool") {
        if (part.text) content.push({ type: part.type, text: part.text });
        continue;
      }
      const { state, id, name } = part;
      if (part.executed || (state.status !== "completed" && state.status !== "error")) {
        complete = false;
        break;
      }
      content.push({ type: "tool-call", id, name, input: state.input });
      if (state.status === "error") {
        results.push({ type: "tool-result", id, name, result: { type: "error", value: state.error } });
      } else {
        const value = state.content.map(p => p.type === "file" ? { ...p, name: p.name ?? undefined } : p);
        results.push({ type: "tool-result", id, name, result: { type: "content", value } });
      }
    }
    if (!complete) {
      // A boundary, never a candidate for replacement. This message is only
      // used for planning and is never sent to a model.
      messages.push({ role: "user", id: item.id, content: [] });
      continue;
    }
    if (content.length) messages.push({ id: item.id, role: "assistant", content });
    if (results.length) messages.push({ role: "tool", content: results });
  }
  return toTurns(messages);
}
