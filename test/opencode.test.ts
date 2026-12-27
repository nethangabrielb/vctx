import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import type { SessionRequestMessage as Message } from "@opencode/plugin/promise/session";
import { GenerationalEngine } from "../packages/core/index.ts";
import { closedTurns } from "../packages/opencode-vctx/history.ts";
import { fromTurns, toTurns } from "../packages/opencode-vctx/messages.ts";

const user: Message = { role: "user", content: [{ type: "text", text: "diagnose the failure" }] };
const call = (id: string) => ({ type: "tool-call" as const, id, name: "read", input: { path: id } });
const result = (id: string, value: string) => ({
  type: "tool-result" as const, id, name: "read", result: { type: "text" as const, value },
});
const cold = "archived output\n".repeat(3000);
const pair: Message[] = [
  { role: "assistant", id: "msg_1", content: [call("a"), call("b")] },
  { role: "tool", content: [result("a", cold), { ...result("b", ""), result: { type: "error", value: "ENOENT" } }] },
];
const hot: Message[] = [
  { role: "assistant", id: "msg_2", content: [call("c")] },
  { role: "tool", content: [result("c", "latest output")] },
  { role: "assistant", id: "msg_3", content: [{ type: "text", text: "fix ready" }] },
];

test("OpenCode keeps native grouped calls intact until a flush and restores the same capsule on resume", (t) => {
  const storageRoot = mkdtempSync(path.join(tmpdir(), "vctx-opencode-test-"));
  t.after(() => rmSync(storageRoot, { recursive: true, force: true }));
  const config = { sessionId: "session", storageRoot, hotWindowTurns: 2 };
  const engine = new GenerationalEngine(config);
  const history = [user, ...pair, user, ...hot];
  const before = JSON.stringify(history);
  const turns = toTurns(history);
  assert.deepEqual(fromTurns(turns), history);
  const batch = engine.projectMessages(turns, { contextWindow: 8192 });
  assert.ok(batch.checkpoint);
  const prompt = fromTurns(batch.messages);
  assert.deepEqual(prompt.map((m) => m.role), ["user", "assistant", "tool", "user", "assistant", "tool", "assistant"]);
  assert.strictEqual(prompt[0], user);
  assert.deepEqual(prompt.slice(3), [user, ...hot]);
  const archived = prompt[1]!.content[0];
  const capsule = prompt[2]!.content[0];
  assert.ok(archived?.type === "tool-call" && capsule?.type === "tool-result");
  assert.equal(archived.name, "read_ref");
  assert.equal(archived.id, capsule.id);
  assert.deepEqual(archived.input, { id: "gen_001" });
  assert.match(String(capsule.result.value), /obs_001/);
  assert.match(String(capsule.result.value), /ENOENT/);
  assert.equal(JSON.stringify(history), before);

  const resumed = new GenerationalEngine(config);
  resumed.restoreFromCheckpoints([batch.checkpoint]);
  const ref = resumed.pageInAndPin("obs_001", 4, 4);
  assert.match(ref.text, /\narchived output$/);
  const next = resumed.projectMessages(toTurns([...history, user]), { contextWindow: 8192, allowFlush: false });
  assert.equal(JSON.stringify(fromTurns(next.messages).slice(0, -1)), JSON.stringify(prompt));
});

test("OpenCode never splits a partial, out-of-band, or unsupported multimodal tool group", () => {
  const file = { type: "file" as const, mime: "text/plain", uri: "file:///tmp/report.txt" };
  const groups: Message[][] = [
    [pair[0]!, { role: "tool", content: [result("a", cold)] }],
    [{ role: "assistant", content: [{ ...call("a"), providerExecuted: true }] }, { role: "tool", content: [result("a", cold)] }],
    [pair[0]!, { role: "tool", content: [result("a", cold)] },
      { role: "tool", content: [{ ...result("b", ""), result: { type: "content", value: [file] } }] }],
  ];
  for (const group of groups) {
    const turns = toTurns(group);
    assert.ok(turns.every((turn) => turn.role !== "assistant" && turn.role !== "toolResult"));
    assert.deepEqual(fromTurns(turns), group);
  }
});

test("manual OpenCode flush preserves an interrupted group and projects the same archive on the next request", (t) => {
  const storageRoot = mkdtempSync(path.join(tmpdir(), "vctx-opencode-test-"));
  t.after(() => rmSync(storageRoot, { recursive: true, force: true }));
  const engine = new GenerationalEngine({ sessionId: "manual", storageRoot, hotWindowTurns: 2 });
  const assistant = {
    type: "assistant", agent: "build", model: { providerID: "local", id: "fixture" },
    time: { created: 1 }, finish: "tool-calls",
  } as const;
  const read = { type: "tool", name: "read", id: "a", time: { created: 1 } } as const;
  const history = closedTurns([
    { type: "user", id: "msg_root", text: "diagnose the failure", time: { created: 0 } },
    { ...assistant, id: "msg_1", content: [{ ...read, state: {
      status: "completed", input: { path: "a" }, content: [{ type: "text", text: cold }],
    } }] },
    { ...assistant, id: "msg_pending", content: [{ ...read, id: "pending", state: { status: "running", input: {}, metadata: {} } }] },
    { ...assistant, id: "msg_2", content: [{ ...read, id: "c", state: {
      status: "completed", input: { path: "c" }, content: [{ type: "text", text: "latest output" }],
    } }] },
    { ...assistant, id: "msg_3", finish: "stop", content: [{ type: "text", text: "fix ready" }] },
  ]);
  const runtime = { contextWindow: 128000 };
  const flushed = engine.forceBatchFold(history, runtime);
  assert.equal(flushed.foldedCount, 1);
  const pending: Message = { role: "assistant", id: "msg_pending", content: [call("pending")] };
  const request: Message[] = [user, { role: "assistant", id: "msg_1", content: [call("a")] },
    { role: "tool", content: [result("a", cold)] }, pending, ...hot];
  const next = fromTurns(engine.projectMessages(toTurns(request), runtime).messages);
  assert.deepEqual(next.slice(3), [pending, ...hot]);
  assert.strictEqual(next[0], user);
  assert.match(JSON.stringify(next[2]), /gen_001/);
  assert.ok(!JSON.stringify(next).includes(cold));
  assert.match(engine.pageInAndPin("obs_001", 5, 5).text, /\narchived output$/);
});
