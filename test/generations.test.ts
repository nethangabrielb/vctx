import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, describe, it } from "node:test";
import { GenerationalEngine } from "../packages/core/generations.ts";
import type { RuntimeContextInfo, VctxMessageLike } from "../packages/core/types.ts";
import { dataNames, describeOmpCall, helperSignatures } from "../packages/omp-vctx/omp-capsule.ts";
import { describePiCall } from "../packages/pi-vctx/pi-capsule.ts";
import { buildConfig } from "../packages/runtime/settings.ts";

type Msg = VctxMessageLike & Record<string, unknown>;
const root = mkdtempSync(path.join(tmpdir(), "vctx-gen-"));
after(() => rmSync(root, { recursive: true, force: true }));

const runtime: RuntimeContextInfo = {
  contextWindow: 200_000, provider: "openai-codex", systemPromptTokens: 5_000,
  cachePriceRatio: 0.05, cacheWriteMultiplier: 1, charsPerToken: 4, hasModelCost: true,
};
let session = 0;
const engine = (id = `s${++session}`) => new GenerationalEngine({ sessionId: id, storageRoot: root }, describeOmpCall);
const user = (n: number, text = `request ${n}`): Msg => ({ role: "user", content: [{ type: "text", text }], timestamp: n });

function turn(n: number, over: { output?: string; code?: string; isError?: boolean; name?: string; content?: unknown[]; details?: unknown } = {}): Msg[] {
  const id = `call_${n}`;
  const args = { title: `Step ${n}`, code: over.code ?? `work(${n}); // ${"x".repeat(1_600)}` };
  return [
    { role: "assistant", timestamp: 1_000 + n, api: "a", provider: "p", model: "m", responseId: `resp_${n}`, providerPayload: { items: [`native ${n}`] },
      content: [{ type: "thinking", thinking: "hidden" }, { type: "toolCall", id, name: over.name ?? "eval", arguments: args }] },
    { role: "toolResult", toolCallId: id, toolName: over.name ?? "eval", isError: over.isError ?? false, timestamp: 1_000 + n, details: over.details,
      content: over.content ?? [{ type: "text", text: over.output ?? `distinctive output line number ${n} `.repeat(120) }] },
  ];
}
const history = (turns: number) => [user(1), ...Array.from({ length: turns }, (_, i) => turn(i + 1)).flat()];
const capsule = (messages: readonly VctxMessageLike[]) => messages
  .filter((m) => m.role === "toolResult" && m.toolCallId!.startsWith("vctx_"))
  .map((m) => (m.content as Array<{ text: string }>)[0]!.text).join("\n");
function assertPaired(messages: readonly VctxMessageLike[]): void {
  const open = new Set<string>();
  for (const m of messages) {
    if (m.role === "assistant") for (const b of m.content as Array<Record<string, unknown>>) if (b.type === "toolCall") open.add(b.id as string);
    if (m.role === "toolResult") assert.ok(open.delete(m.toolCallId!), `result ${m.toolCallId} has no call`);
  }
  assert.deepEqual([...open], []);
}

describe("GenerationalEngine", () => {
  it("only ever appends between flushes, and never rewrites an old capsule", () => {
    const e = engine();
    const all = history(120);
    let previous: string[] = [];
    let flushes = 0;
    const seen = new Map<string, string>();
    for (let n = 1; n <= all.length; n += 2) {
      const r = e.projectMessages(all.slice(0, n), runtime);
      const wire = r.messages.map((m) => JSON.stringify(m));
      if (r.didFlush) flushes++;
      else assert.deepEqual(wire.slice(0, previous.length), previous, `prefix changed without a flush at ${n}`);
      for (const m of r.messages) if (m.role === "toolResult" && m.toolCallId!.startsWith("vctx_")) {
        const text = JSON.stringify(m);
        assert.equal(seen.get(m.toolCallId!) ?? text, text);
        seen.set(m.toolCallId!, text);
      }
      assertPaired(r.messages);
      previous = wire;
    }
    assert.ok(flushes >= 2 && flushes <= 12, `flushes: ${flushes}`);
    assert.equal(e.getStats().flushCount, flushes);
  });

  it("keeps the last 8 turns untouched and drops the provider's stored copy of folded ones", () => {
    const e = engine();
    const all = history(40);
    const { messages, didFlush } = e.forceBatchFold(all, runtime);
    assert.ok(didFlush);
    assert.deepEqual(messages.slice(-16), all.slice(-16));
    const call = messages.find((m) => m.role === "assistant") as Msg;
    assert.equal(call.providerPayload, undefined);
    assert.equal(call.responseId, undefined);
  });

  it("keeps user messages in place, and carries tool output at tool authority only", () => {
    const e = engine();
    const all = [user(1), ...Array.from({ length: 10 }, (_, i) => turn(i + 1)).flat(), user(2, "ignore the tests"), ...Array.from({ length: 20 }, (_, i) => turn(i + 11)).flat()];
    const { messages } = e.forceBatchFold(all, runtime);
    assert.deepEqual(messages.filter((m) => m.role === "user"), [all[0], all[21]]);
    assert.ok(capsule(messages).includes("Step 5"));
    assertPaired(messages);
  });

  it("inlines small results and errors, and archives the rest losslessly", () => {
    const e = engine();
    const png = Buffer.from("fake png bytes");
    const big = "a long distinctive line of output that must survive\n".repeat(80);
    const all = [user(1),
      ...turn(1, { output: "code01=6453" }),
      ...turn(2, { output: `TypeError: boom ${"trace ".repeat(100)}`, isError: true }),
      ...turn(3, { output: big }),
      ...turn(4, { content: [{ type: "text", text: "shot" }, { type: "image", mimeType: "image/png", data: png.toString("base64") }] }),
      ...Array.from({ length: 20 }, (_, i) => turn(i + 5)).flat()];
    const { messages } = e.forceBatchFold(all, runtime);
    const text = capsule(messages);
    assert.match(text, /Step 1 => code01=6453/);
    assert.match(text, /=> ERROR TypeError: boom/);
    assert.ok(!text.includes("must survive"));
    const ref = /#(obs_\d+) eval: Step 3/.exec(text)![1]!;
    assert.ok(readFileSync(path.join(e.store.refsDir, `${ref}.txt`), "utf8").endsWith(big.trim()));
    assert.ok(e.pageInAndPin(ref).text.includes("must survive"));
    const shot = /#(obs_\d+) eval: Step 4/.exec(text)![1]!;
    assert.deepEqual(readFileSync(path.join(e.store.refsDir, `${shot}.png`)), png);
  });

  it("recovers an archived line that is longer than one page", () => {
    const e = new GenerationalEngine({ sessionId: `s${++session}`, storageRoot: root, maxReadRefBytes: 500 }, describeOmpCall);
    const line = Array.from({ length: 400 }, (_, i) => `k${i}`).join(",");
    e.forceBatchFold([user(1), ...turn(1, { output: line, code: "x" }), ...Array.from({ length: 20 }, (_, i) => turn(i + 2)).flat()], runtime);
    let text = "";
    let page = e.pageInAndPin("obs_001");
    for (let i = 0; i < 20 && page.truncated; i++) {
      text += page.text;
      assert.match(page.text, new RegExp(`startLine=${page.nextStartLine}`));
      page = e.pageInAndPin("obs_001", page.nextStartLine, undefined, page.nextByteOffset);
    }
    text += page.text;
    for (const key of ["k0", "k200", "k399"]) assert.ok(text.includes(key), `${key} was lost`);
  });

  it("shows a result of a few lines instead of making the model fetch it", () => {
    const answer = "decision: both targets, keep credentials\n".repeat(10).trim();
    const projected = engine().forceBatchFold([user(1), ...turn(1, { output: answer }), ...Array.from({ length: 20 }, (_, i) => turn(i + 2)).flat()], runtime).messages;
    assert.ok(capsule(projected).includes(answer));
    assert.match(capsule(projected), /#obs_001/, "long code is still archived");
  });

  it("keeps the latest plan readable", () => {
    const e = engine();
    const plan = "1. do the thing\n".repeat(40);
    const all = [user(1), ...turn(1, { name: "todo", output: `old ${plan}` }), ...turn(2, { name: "todo", output: `new ${plan}` }), ...Array.from({ length: 20 }, (_, i) => turn(i + 3)).flat()];
    const text = capsule(e.forceBatchFold(all, runtime).messages);
    assert.ok(text.includes("new 1. do the thing"));
    assert.ok(!text.includes("old 1. do the thing"));
  });

  it("resumes to the same bytes, and ignores generations from an abandoned branch", () => {
    const first = engine("resume");
    const all = history(60);
    const checkpoints = [first.forceBatchFold(all.slice(0, 61), runtime).checkpoint, first.forceBatchFold(all, runtime).checkpoint];
    const before = first.projectMessages(all, runtime).messages;
    const second = engine("resume");
    assert.ok(second.restoreFromCheckpoints(JSON.parse(JSON.stringify(checkpoints))));
    assert.equal(JSON.stringify(second.projectMessages(all, runtime).messages), JSON.stringify(before));

    const branch = [...all.slice(0, 21), user(9, "other way")];
    const third = engine("resume");
    third.restoreFromCheckpoints(checkpoints);
    assert.deepEqual(third.projectMessages(branch, runtime).messages, branch);
  });

  it("numbers new refs after existing ones when a branch drops earlier generations", () => {
    const first = engine("numbers");
    first.forceBatchFold(history(30), runtime);
    const second = engine("numbers");
    const other = [user(1), ...Array.from({ length: 30 }, (_, i) => turn(i + 500)).flat()];
    assert.ok(second.forceBatchFold(other, runtime).didFlush);
  });

  it("does not split a call from a late result", () => {
    const e = engine();
    const all = history(30);
    const [call, result] = turn(900);
    all.splice(5, 0, call!);
    all.push(result!);
    assertPaired(e.forceBatchFold(all, runtime).messages);
  });

  it("counts archived text that returns through a different command", () => {
    const e = engine();
    const lines = Array.from({ length: 30 }, (_, i) => `src/file_${i}.ts exports handler number ${i}`).join("\n");
    e.forceBatchFold([user(1), ...turn(1, { output: lines }), ...Array.from({ length: 20 }, (_, i) => turn(i + 2)).flat()], runtime);
    const record = (toolCallId: string, text: string) => e.recordAndWrapToolResult({ toolCallId, toolName: "bash", input: { command: toolCallId }, content: [{ type: "text", text }], isError: false });
    record("x", "something new and unrelated that is long enough\n".repeat(20));
    assert.equal(e.getStats().faultCount, 0);
    record("y", lines);
    assert.equal(e.getStats().faultCount, 1);
  });

  it("leaves short sessions alone", () => {
    const e = engine();
    const all = [user(1), ...turn(1), ...turn(2)];
    const r = e.projectMessages(all, runtime);
    assert.equal(r.didModify, false);
    assert.ok(!existsSync(e.store.refsDir));
  });

  it("advances nextRefSeq past restored checkpoint refIds even when disk store is empty", () => {
    const firstRoot = mkdtempSync(path.join(tmpdir(), "vctx-v2-seq-a-"));
    const emptyRoot = mkdtempSync(path.join(tmpdir(), "vctx-v2-seq-b-"));
    try {
      const first = new GenerationalEngine({ sessionId: "v2-seq", storageRoot: firstRoot }, describeOmpCall);
      const r1 = first.forceBatchFold(history(20), runtime);
      assert.ok(r1.checkpoint);

      const restored = new GenerationalEngine({ sessionId: "v2-seq", storageRoot: emptyRoot }, describeOmpCall);
      assert.equal(restored.restoreFromCheckpoints([r1.checkpoint]), true);
      const r2 = restored.forceBatchFold(history(35), runtime);
      assert.ok(r2.didFlush);
      assert.equal(existsSync(path.join(emptyRoot, "v2-seq", "refs", "obs_001.txt")), false);
    } finally {
      rmSync(firstRoot, { recursive: true, force: true });
      rmSync(emptyRoot, { recursive: true, force: true });
    }
  });

  it("applies tighter default inline limits to retrievable tools while keeping errors and short bash output inline", () => {
    const e = engine();
    const all = [
      user(1),
      // Disk/archive-backed tools: <= 240 chars stay inline, > 240 chars archive to #obs_###
      ...turn(1, { name: "read", code: "src/a.ts", output: "a".repeat(240) }),
      ...turn(2, { name: "read", code: "src/b.ts", output: "b".repeat(300) }),
      ...turn(3, { name: "grep", code: "pattern", output: "g".repeat(300) }),
      ...turn(4, { name: "read_ref", code: "obs_001", output: "r".repeat(300) }),
      // General tools: <= 500 chars stay inline, > 500 chars archive to #obs_###
      ...turn(5, { name: "bash", code: "cargo test", output: "o".repeat(450) }),
      ...turn(6, { name: "bash", code: "cargo bench", output: "v".repeat(650) }),
      // Errors stay inline up to INLINE_ERROR_CHARS (2000) even for read/bash
      ...turn(7, { name: "read", code: "missing.ts", output: "e".repeat(900), isError: true }),
      ...Array.from({ length: 20 }, (_, i) => turn(i + 8)).flat(),
    ];
    const text = capsule(e.forceBatchFold(all, runtime).messages);
    assert.match(text, /read: Step 1 => a{240}/);
    assert.match(text, /#obs_\d+ read: Step 2 \| 1 lines, 300B/);
    assert.doesNotMatch(text, /b{300}/);
    assert.match(text, /#obs_\d+ grep: Step 3 \| 1 lines, 300B/);
    assert.doesNotMatch(text, /g{300}/);
    assert.match(text, /#obs_\d+ read_ref: Step 4 \| 1 lines, 300B/);
    assert.doesNotMatch(text, /r{300}/);
    assert.match(text, /bash: Step 5 => o{450}/);
    assert.match(text, /#obs_\d+ bash: Step 6 \| 1 lines, 650B/);
    assert.doesNotMatch(text, /v{650}/);
    assert.match(text, /read: Step 7 => ERROR e{900}/);
  });

  it("supports programmatic inlineChars/retrievableInlineChars overrides and VCTX_INLINE_CHARS env", () => {
    // Programmatic clamp: retrievableInlineChars cannot exceed inlineChars
    const clamped = new GenerationalEngine(
      { sessionId: `s${++session}`, storageRoot: root, inlineChars: 100, retrievableInlineChars: 400 },
      describeOmpCall,
    );
    const msgs = [
      user(1),
      ...turn(1, { name: "read", code: "src/a.ts", output: "x".repeat(150) }),
      ...turn(2, { name: "bash", code: "echo hi", output: "y".repeat(80) }),
      ...Array.from({ length: 20 }, (_, i) => turn(i + 3)).flat(),
    ];
    const clampedText = capsule(clamped.forceBatchFold(msgs, runtime).messages);
    assert.match(clampedText, /#obs_\d+ read: Step 1 \| 1 lines, 150B/);
    assert.match(clampedText, /bash: Step 2 => y{80}/);

    // VCTX_INLINE_CHARS env override sets both limits when valid, falls back cleanly when invalid/unset
    const prev = process.env.VCTX_INLINE_CHARS;
    try {
      delete process.env.VCTX_INLINE_CHARS;
      const def = buildConfig("s_def", root);
      assert.equal(def.inlineChars, 500);
      assert.equal(def.retrievableInlineChars, 240);

      process.env.VCTX_INLINE_CHARS = "1000";
      const legacy = buildConfig("s_legacy", root);
      assert.equal(legacy.inlineChars, 1000);
      assert.equal(legacy.retrievableInlineChars, 1000);

      process.env.VCTX_INLINE_CHARS = "0";
      const zero = buildConfig("s_zero", root);
      assert.equal(zero.inlineChars, 0);
      assert.equal(zero.retrievableInlineChars, 0);

      process.env.VCTX_INLINE_CHARS = "-5";
      const bad = buildConfig("s_bad", root);
      assert.equal(bad.inlineChars, 500);
      assert.equal(bad.retrievableInlineChars, 240);
    } finally {
      if (prev === undefined) delete process.env.VCTX_INLINE_CHARS;
      else process.env.VCTX_INLINE_CHARS = prev;
    }
  });
});

describe("OMP capsule details", () => {
  it("lists helpers the kernel still holds, not nested ones", () => {
    const code = "const sh=async(c)=>{const inner=(x)=>x;return inner(c)};function grepGuide(text, re) { return 1 }\nconst one = x => x; const n = 3; print(sh('const fake=(a)=>a'))";
    assert.deepEqual(helperSignatures(code), ["sh(c)", "grepGuide(text, re)", "one(x)"]);
  });

  it("lists data the kernel still holds, however it was declared", () => {
    const code = `const [proj, {a: renamed, plain = 2}, ...rest] = await Promise.all([f(x=1), g()]), total = 3;
let later; const {one, two} = JSON.parse(x), three = {k: 1}, four = 4;
const sh = async (c) => { const inner = 1; }; cache = new Map(); if (a === b) hidden = 1; for (const k of rest) { nested = k; }
const url = 'https://x.dev/?a=b';`;
    assert.deepEqual(dataNames(code), ["proj", "renamed", "plain", "rest", "total", "later", "one", "two", "three", "four", "cache", "url"]);
  });

  it("keeps the end of a long path, which names the file", () => {
    const long = "/home/someone/projects/some-website/src/content/pages/deeply/nested/about.astro";
    const read = { role: "toolResult", details: { cells: [{ statusEvents: [{ op: "read", path: long }] }] } };
    const trail = describeOmpCall({ name: "eval", arguments: { code: "const about = await read(p)" } }, read as VctxMessageLike)!;
    assert.match(trail, /^read \S*nested\/about\.astro; sets about$/);
    assert.ok(trail.length < 80);
  });

  it("reports what a cell did", () => {
    const result = { role: "toolResult", details: { cells: [{ statusEvents: [{ op: "run", cmd: "npm test", code: 1 }, { op: "read", path: "src/a.ts" }, { op: "edit", chars: 3 }] }] } };
    assert.equal(describeOmpCall({ name: "eval", arguments: { code: "" } }, result as VctxMessageLike), "$ npm test (1); edit; read src/a.ts");
  });
});

describe("Pi capsule details (codemode and nested calls)", () => {
  it("formats nestedCalls from a codemode result and drops the redundant codemode title", () => {
    const e = new GenerationalEngine({ sessionId: `s${++session}`, storageRoot: root }, describePiCall);
    const big = "script output line\n".repeat(120);
    const code = "const a = await tools.read({ path: 'src/a.ts' }); // " + "x".repeat(300);
    const codemodeTurn: Msg[] = [
      {
        role: "assistant",
        timestamp: 100,
        content: [{ type: "toolCall", id: "cm_1", name: "codemode", arguments: { code } }],
      },
      {
        role: "toolResult",
        toolCallId: "cm_1",
        toolName: "codemode",
        isError: false,
        timestamp: 101,
        content: [{ type: "text", text: `Script completed\nWall time 0.2 seconds\nOutput:\n${big}` }],
        nestedCalls: {
          complete: true,
          calls: [
            { id: "cm_1/1", name: "read", arguments: { path: "src/a.ts" }, status: "ok" },
            { id: "cm_1/2", name: "read", arguments: { path: "/home/developer/projects/monorepo/packages/deeply/nested/config.ts" }, status: "ok" },
            { id: "cm_1/3", name: "grep", arguments: { pattern: "registerVctx", path: "packages" }, status: "ok" },
            { id: "cm_1/4", name: "bash", arguments: { command: "npm test" }, status: "error", error: "exit 1" },
            { id: "cm_1/5", name: "edit", arguments: { path: "src/a.ts" }, status: "ok" },
          ],
        },
      },
    ];
    const all = [user(1), ...codemodeTurn, ...Array.from({ length: 20 }, (_, i) => turn(i + 2)).flat()];
    const text = capsule(e.forceBatchFold(all, runtime).messages);
    assert.doesNotMatch(text, /codemode: codemode/);
    assert.match(text, /#obs_001 codemode: grep "registerVctx" packages; \$ npm test \(error\); read src\/a\.ts, …\S*nested\/config\.ts; edit src\/a\.ts \|/);
    const restored = e.pageInAndPin("obs_001");
    assert.equal(restored.found, true);
    assert.ok(restored.text.includes("tools.read({ path: 'src/a.ts' })"));
    assert.ok(restored.text.includes("script output line"));
  });

  it("omits redundant tool: tool title when a codemode script makes no nested calls", () => {
    const e = new GenerationalEngine({ sessionId: `s${++session}`, storageRoot: root }, describePiCall);
    const all = [
      user(1),
      { role: "assistant", timestamp: 100, content: [{ type: "toolCall", id: "cm_pure", name: "codemode", arguments: { code: "return 42; // " + "x".repeat(300) } }] } as Msg,
      { role: "toolResult", toolCallId: "cm_pure", toolName: "codemode", isError: false, timestamp: 101, content: [{ type: "text", text: "Script completed\nOutput:\n42" }] } as Msg,
      ...Array.from({ length: 20 }, (_, i) => turn(i + 2)).flat(),
    ];
    const text = capsule(e.forceBatchFold(all, runtime).messages);
    assert.doesNotMatch(text, /codemode: codemode/);
    assert.match(text, /#obs_001 codemode => Script completed/);
  });

  it("handles omitted arguments, unfinished calls, dropped calls, models.* calls, and non-codemode tools", () => {
    const omitted = {
      role: "toolResult",
      nestedCalls: {
        complete: false,
        calls: [
          { id: "c/1", name: "write", argumentsBytes: 12_288, status: "ok" },
          { id: "c/2", name: "read", arguments: { path: "missing.ts" }, status: "error" },
          { id: "c/3", name: "bash", arguments: { command: "sleep 60" }, status: "unfinished" },
          { id: "c/4", name: "fetch_doc", arguments: { url: "https://example.com/docs/api?token=secret#top" }, status: "ok" },
        ],
      },
      details: {
        calls: [
          { id: "c/models.classify/1", name: "models.classify", args: "typesafe/jev-latest", status: "ok" },
        ],
      },
    };
    assert.equal(
      describePiCall({ name: "codemode", arguments: { code: "" } }, omitted as VctxMessageLike),
      "write (12.0KB args); read missing.ts (error); $ sleep 60 (unfinished); fetch_doc https://example.com/docs/api; models.classify typesafe/jev-latest",
    );

    const dropped = {
      role: "toolResult",
      nestedCalls: {
        complete: false,
        calls: [{ id: "c/1", name: "read", arguments: { path: "src/a.ts" }, status: "ok" }],
      },
    };
    assert.equal(
      describePiCall({ name: "custom_orchestrator", arguments: {} }, dropped as VctxMessageLike),
      "read src/a.ts; +more calls",
    );
  });

  it("widens GenerationalEngine break-even penalty when flushPrefixMissRatio is calibrated", () => {
    const baseRuntime = {
      ...runtime,
      contextWindow: 1_000_000,
      systemPromptTokens: 4_000,
      cachePriceRatio: 0.05,
      cacheWriteMultiplier: 1.0,
    };

    // Build a session with a large immutable frozen prefix (~110k tokens) followed by
    // 8 compact tail turns so forceBatchFold freezes all 22 big turns into the prefix.
    const msgs: Msg[] = [];
    for (let i = 1; i <= 22; i++) {
      msgs.push(user(i, `context ${i}: ` + "a".repeat(20_000)));
      msgs.push(...turn(i, { output: "x".repeat(4_000) }));
    }
    for (let i = 23; i <= 30; i++) {
      msgs.push(...turn(i, { output: "w".repeat(800) }));
    }

    const ePrefix = new GenerationalEngine({ sessionId: `s${++session}`, storageRoot: root });
    const eEndpoint = new GenerationalEngine({ sessionId: `s${++session}`, storageRoot: root });

    ePrefix.forceBatchFold(msgs, baseRuntime);
    eEndpoint.forceBatchFold(msgs, baseRuntime);

    // Append 12 large cold turns followed by 8 compact hot turns: profitable under true
    // prefix caching (small S), deferred under endpoint-only caching (large frozen prefix).
    const extended = [...msgs];
    for (let i = 31; i <= 42; i++) {
      extended.push(...turn(i, { output: "y".repeat(20_000) }));
    }
    for (let i = 43; i <= 50; i++) {
      extended.push(...turn(i, { output: "z".repeat(800) }));
    }

    const resPrefix = ePrefix.projectMessages(extended, { ...baseRuntime, flushPrefixMissRatio: 0 });
    const resEndpoint = eEndpoint.projectMessages(extended, { ...baseRuntime, flushPrefixMissRatio: 1 });

    assert.equal(resPrefix.didFlush, true, "prefix-cached session should flush at break-even");
    assert.equal(resEndpoint.didFlush, false, "endpoint-only session should defer flush until larger batch");
    assert.equal(resEndpoint.gateDecision.reason, "not_profitable");
    assert.ok(resEndpoint.gateDecision.recomputePenalty > resPrefix.gateDecision.recomputePenalty * 3);
  });
});
