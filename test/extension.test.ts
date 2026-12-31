import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, it } from "node:test";
import { convertToLlm, serializeConversation, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import { VirtualContextStore } from "../packages/core/store.ts";
import piVctxExtension, {
  formatAutoFlushNotification,
  formatFlushReason,
  registerVctx,
} from "../packages/pi-vctx/index.ts";
import {
  COMPACTION_CAPSULE_MAX_CHARS,
  expandCapsulesForCompaction,
  splitCapsuleText,
} from "../packages/runtime/compaction.ts";

type EventHandler = (event: unknown, ctx: ExtensionContext) => unknown;
type RegisteredTool = {
  name: string;
  exposure?: string;
  loadMode?: string;
  execute: (
    toolCallId: string,
    params: Record<string, unknown>,
    signal: unknown,
    onUpdate: unknown,
    ctx: ExtensionContext,
  ) => Promise<{ content: Array<{ type: string; text: string }>; details: Record<string, unknown>; isError?: boolean }>;
};
type RegisteredCommand = {
  handler: (args: string, ctx: ExtensionContext) => Promise<void>;
};

interface MockHarnessOptions {
  cwd: string;
  sessionId: string;
  hasUI: boolean;
  contextWindow?: number;
  reserveTokens?: number;
  usageTokens?: number;
  provider?: string;
  baseUrl?: string;
  cost?: { input: number; cacheRead: number; cacheWrite: number };
  branchEntries?: Array<{
    type: string; customType?: string; data?: unknown; message?: unknown;
    fromHook?: boolean; details?: unknown; tokensBefore?: number;
  }>;
  projectionMessages?: Array<Record<string, unknown>>;
  ompThreshold?: number;
  activeTools?: string[];
}

function createMockHarness(options: MockHarnessOptions) {
  const handlers = new Map<string, EventHandler>();
  const tools = new Map<string, RegisteredTool>();
  const commands = new Map<string, RegisteredCommand>();
  const notifications: Array<{ message: string; level: string }> = [];
  const statuses: Array<{ key: string; text: string }> = [];
  const appendedEntries: Array<{ customType: string; data: unknown }> = [];

  let currentSessionId = options.sessionId;
  let branchEntries = options.branchEntries ?? [];
  let projectionMessages = options.projectionMessages ?? [];

  const pi = {
    on(event: string, handler: EventHandler) {
      handlers.set(event, handler);
    },
    appendEntry(customType: string, data: unknown) {
      appendedEntries.push({ customType, data });
    },
    getSettings() {
      return { compaction: { reserveTokens: options.reserveTokens ?? 0 } };
    },
    registerTool(tool: RegisteredTool) {
      tools.set(tool.name, tool);
    },
    registerCommand(name: string, cmd: RegisteredCommand) {
      commands.set(name, cmd);
    },
    getActiveTools() {
      return options.activeTools ?? [...tools.keys()];
    },
  } as unknown as ExtensionAPI;

  const ctx = {
    cwd: options.cwd,
    hasUI: options.hasUI,
    model: {
      provider: options.provider ?? "anthropic",
      baseUrl: options.baseUrl,
      id: "claude-test",
      contextWindow: options.contextWindow ?? 40_000,
      cost: options.cost ?? { input: 3, cacheRead: 0.3, cacheWrite: 3.75 },
    },
    getSystemPrompt() {
      return options.ompThreshold ? ["First section", "Second section"] : "You are a coding assistant.";
    },
    getContextUsage() {
      return { tokens: options.usageTokens };
    },
    sessionManager: {
      getSessionId() {
        return currentSessionId;
      },
      getBranch() {
        return branchEntries;
      },
      [options.ompThreshold ? "buildSessionContext" : "buildSessionProjection"]() {
        return { messages: projectionMessages };
      },
    },
    ui: {
      setStatus(key: string, text: string) {
        statuses.push({ key, text });
      },
      notify(message: string, level: string) {
        notifications.push({ message, level });
      },
    },
  } as unknown as ExtensionContext;

  const omp = {
    storageRoot: path.join(options.cwd, "agent", "vctx"),
    thresholdTokens: options.ompThreshold,
    thresholdCompaction: false,
  };
  if (options.ompThreshold) {
    registerVctx(pi, omp);
  } else {
    piVctxExtension(pi);
  }

  return {
    omp,
    emit(eventName: string, event: unknown) {
      const handler = handlers.get(eventName);
      assert.ok(handler, `expected handler for ${eventName}`);
      return handler(event, ctx);
    },
    async callTool(name: string, params: Record<string, unknown>) {
      const tool = tools.get(name);
      assert.ok(tool, `expected tool ${name}`);
      return tool.execute("tc_tool", params, undefined, undefined, ctx);
    },
    async runCommand(name: string, args: string) {
      const cmd = commands.get(name);
      assert.ok(cmd, `expected command ${name}`);
      return cmd.handler(args, ctx);
    },
    setSessionId(id: string) {
      currentSessionId = id;
    },
    setBranchEntries(entries: NonNullable<MockHarnessOptions["branchEntries"]>) {
      branchEntries = entries;
    },
    setProjectionMessages(msgs: Array<Record<string, unknown>>) {
      projectionMessages = msgs;
    },
    getTool(name: string) {
      return tools.get(name);
    },
    notifications,
    statuses,
    appendedEntries,
  };
}

function buildFlushMessages(turns: number, linesPerTool: number, prefix = "tc") {
  const messages: Array<Record<string, unknown>> = [
    { role: "system", content: "Leading system prompt" },
    { role: "user", content: [{ type: "text", text: "Inspect the codebase" }] },
  ];
  const toolEvents: Array<Record<string, unknown>> = [];

  for (let i = 1; i <= turns; i++) {
    const toolCallId = `${prefix}_${i}`;
    const body = Array.from(
      { length: linesPerTool },
      (_, line) => `file_${i}.ts line ${line + 1}: ${"x".repeat(60)}`,
    ).join("\n");

    messages.push({
      role: "assistant",
      content: [
        { type: "text", text: `Reading file_${i}.ts` },
        { type: "toolCall", id: toolCallId, name: "read", arguments: { path: `src/file_${i}.ts` } },
      ],
    });
    const content = [{ type: "text", text: body }];
    toolEvents.push({
      toolCallId,
      toolName: "read",
      input: { path: `src/file_${i}.ts` },
      content,
      isError: false,
    });
    messages.push({
      role: "toolResult",
      toolCallId,
      toolName: "read",
      content,
      isError: false,
    });
  }

  return { messages, toolEvents };
}

function withEnv(vars: Record<string, string | undefined>, fn: () => void | Promise<void>) {
  const prev: Record<string, string | undefined> = {};
  for (const [k, v] of Object.entries(vars)) {
    prev[k] = process.env[k];
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  const restore = () => {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  };
  try {
    const res = fn();
    if (res && typeof (res as Promise<void>).finally === "function") {
      return (res as Promise<void>).finally(restore);
    }
    restore();
  } catch (err) {
    restore();
    throw err;
  }
}

let suiteAgentDir = "";
let prevAgentDir: string | undefined;
let prevStorageRoot: string | undefined;
let prevEngine: string | undefined;

beforeEach(() => {
  prevAgentDir = process.env.PI_CODING_AGENT_DIR;
  prevStorageRoot = process.env.VCTX_STORAGE_ROOT;
  prevEngine = process.env.VCTX_ENGINE;
  delete process.env.VCTX_ENGINE;
  suiteAgentDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-agent-"));
  process.env.PI_CODING_AGENT_DIR = suiteAgentDir;
  delete process.env.VCTX_STORAGE_ROOT;
});

afterEach(() => {
  if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
  if (prevStorageRoot === undefined) delete process.env.VCTX_STORAGE_ROOT;
  else process.env.VCTX_STORAGE_ROOT = prevStorageRoot;
  if (prevEngine === undefined) delete process.env.VCTX_ENGINE;
  else process.env.VCTX_ENGINE = prevEngine;
  if (suiteAgentDir) {
    rmSync(suiteAgentDir, { recursive: true, force: true });
    suiteAgentDir = "";
  }
});

describe("automatic flush notifications and context_with_system", () => {
  it("formats singular, plural, and gate reasons cleanly", () => {
    assert.equal(formatFlushReason("break_even"), "break-even");
    assert.equal(formatFlushReason("hard_ceiling"), "safety ceiling");
    assert.equal(formatFlushReason("local_high_water"), "local high-water");

    assert.equal(
      formatAutoFlushNotification(1, 5200, "break_even"),
      `⚡ VCTX folded 1 tool result (~${(5200).toLocaleString()} tokens reclaimed, break-even)`,
    );
    assert.equal(
      formatAutoFlushNotification(80, 104768, "hard_ceiling"),
      `⚡ VCTX folded 80 tool results (~${(104768).toLocaleString()} tokens reclaimed, safety ceiling)`,
    );
  });

  it("notifies once on automatic flush when UI is available, preserves system messages, and stays silent on subsequent non-flush turns", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-notify-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "auto-flush-ui",
        hasUI: true,
        contextWindow: 40_000,
      });

      const { messages, toolEvents } = buildFlushMessages(18, 120);
      const midSystem = { role: "system", content: "Mid-conversation tool delta" };
      messages.splice(6, 0, midSystem);

      for (const toolEvent of toolEvents) {
        harness.emit("tool_result", toolEvent);
      }

      const firstProjection = harness.emit("context_with_system", { messages }) as
        | { messages: unknown[] }
        | undefined;
      assert.ok(firstProjection, "expected context_with_system projection to modify messages on flush");
      assert.equal(firstProjection.messages[0], messages[0], "leading system message preserved");
      assert.equal(firstProjection.messages.find((m) => m === midSystem), midSystem, "mid-conversation system message preserved");
      assert.equal(harness.notifications.length, 1);
      assert.equal(harness.notifications[0]!.level, "info");
      assert.match(
        harness.notifications[0]!.message,
        /^◇ VCTX · ~[\d.]+k tokens saved · \d+ folded$/,
      );

      // Next turn with no new flush must not re-notify.
      const followUpMessages = [
        ...messages,
        { role: "assistant", content: [{ type: "text", text: "Continuing work." }] },
        { role: "user", content: [{ type: "text", text: "Next step?" }] },
      ];
      harness.emit("context_with_system", { messages: followUpMessages });
      assert.equal(harness.notifications.length, 1);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("does not call ctx.ui.notify when hasUI is false", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-headless-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "auto-flush-headless",
        hasUI: false,
        contextWindow: 40_000,
      });

      const { messages, toolEvents } = buildFlushMessages(18, 120);
      for (const toolEvent of toolEvents) {
        harness.emit("tool_result", toolEvent);
      }

      const projected = harness.emit("context_with_system", { messages }) as
        | { messages: unknown[] }
        | undefined;
      assert.ok(projected, "expected flush to still occur in headless mode");
      assert.equal(harness.notifications.length, 0);
      assert.equal(harness.appendedEntries.length, 1);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });
});

describe("extension integration hooks (read_ref, compaction, rehydration, calibration, toggles)", () => {
  it("executes read_ref with byte cap, pagination, manifest view, and checkpoint pinning", async () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-readref-"));
    try {
      await withEnv({ VCTX_ENGINE: "legacy", VCTX_READ_REF_MAX_BYTES: "512" }, async () => {
        const harness = createMockHarness({
          cwd: tempDir,
          sessionId: "read-ref-int",
          hasUI: true,
          contextWindow: 40_000,
        });

        const { messages, toolEvents } = buildFlushMessages(18, 120);
        for (const te of toolEvents) harness.emit("tool_result", te);
        harness.emit("context_with_system", { messages });

        const manifestRes = await harness.callTool("read_ref", { id: "manifest" });
        assert.equal(manifestRes.isError, false);
        assert.match(manifestRes.content[0]!.text, /#obs_001 \| read \| src\/file_1\.ts/);

        const entriesBeforePin = harness.appendedEntries.length;
        const page1 = await harness.callTool("read_ref", { id: "obs_001" });
        assert.equal(page1.isError, false);
        assert.equal(page1.details.pinned, true);
        assert.equal(page1.details.faultRecorded, true);
        assert.equal(page1.details.truncated, true);
        assert.ok(typeof page1.details.nextStartLine === "number");
        assert.match(page1.content[0]!.text, /truncated at 512B/);
        assert.equal(harness.appendedEntries.length, entriesBeforePin + 1);
        await harness.runCommand("vctx", "status");
        assert.match(harness.notifications.at(-1)!.message, /1 page fault.*1 pinned.*\/vctx pins/s);

        const missing = await harness.callTool("read_ref", { id: "obs_999" });
        assert.equal(missing.isError, true);
      });
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("restores provider totals from the active branch without logging prior or empty responses", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "vctx-usage-"));
    try {
      const harness = createMockHarness({ cwd, sessionId: "usage", hasUI: true });
      const response = (input: number, cacheRead: number, cacheWrite = 0) => ({
        type: "message", message: { role: "assistant", usage: { input, cacheRead, cacheWrite, output: 500 } },
      });
      harness.setBranchEntries([response(10, 90), response(0, 0), response(10, 40, 50)]);
      harness.emit("session_start", {});
      await harness.runCommand("vctx", "status");
      const usage = harness.notifications.at(-1)!.message;
      assert.match(usage, /130 of 200 tokens.*2 turns/s);
      assert.match(usage, /40\.0% warm.*65\.0% overall/s);
      assert.match(harness.statuses.at(-1)!.text, /40% reuse/);
      harness.setBranchEntries([response(100, 0)]);
      harness.emit("session_tree", {});
      harness.emit("message_end", { message: { role: "toolResult" } });
      harness.emit("message_end", { message: { role: "assistant" } });
      harness.emit("message_end", response(0, 0));
      harness.emit("message_end", response(152, 148_463));
      const file = path.join(suiteAgentDir, "vctx", "usage", "metrics.jsonl");
      const row = JSON.parse(readFileSync(file, "utf8"));
      assert.equal(row.source, "provider");
      assert.equal(row.turn, 2);
      assert.equal(row.promptTokens, 148_615);
      assert.equal(row.cacheHitTokens, 148_463);
      assert.equal(row.hitRate, 148_463 / 148_615);
      assert.equal(row.cumulativeHitRate, 148_463 / 148_715);
      assert.equal(row.isFirstTurn, false);
      assert.equal(row.lcpTokens, undefined);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("shows warm reuse only for API sessions in OMP", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "vctx-omp-display-"));
    try {
      for (const local of [true, false]) {
        const harness = createMockHarness({
          cwd, sessionId: local ? "local" : "api", hasUI: true, ompThreshold: 30_000,
          ...(local && { provider: "llama.cpp", baseUrl: "http://127.0.0.1:8080/v1",
            cost: { input: 0, cacheRead: 0, cacheWrite: 0 } }),
        });
        harness.emit("message_end", { message: {
          role: "assistant", usage: { input: 100, cacheRead: 0, cacheWrite: 0 },
        } });
        harness.emit("message_end", { message: {
          role: "assistant", usage: { input: 10, cacheRead: 150, cacheWrite: 40 },
        } });
        await harness.runCommand("vctx", "status");
        const message = harness.notifications.at(-1)!.message;
        if (local) {
          assert.doesNotMatch(message, /Reuse|Pricing/);
          assert.doesNotMatch(harness.statuses.at(-1)!.text, /reuse/);
        } else {
          assert.match(message, /75.0% warm.*50.0% overall/s);
          assert.match(harness.statuses.at(-1)!.text, /75% reuse/);
        }
      }
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("projects OMP context, restores refs and leaves manual and recovery compaction to the host", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "vctx-omp-"));
    try {
      const { messages, toolEvents } = buildFlushMessages(14, 120);
      const harness = createMockHarness({
        cwd, sessionId: "omp", hasUI: true, contextWindow: 100_000,
        ompThreshold: 30_000, projectionMessages: messages,
      });
      harness.emit("session_start", {});
      for (const event of toolEvents) harness.emit("tool_result", event);
      await harness.runCommand("vctx", "status");
      const ready = harness.notifications.at(-1)!.message;
      assert.match(ready, /Window +30,?000 tokens/);
      assert.match(harness.statuses.at(-1)!.text, /Ready/);
      assert.doesNotMatch(ready, /Reuse|cache:--/);
      // OMP's pre-compaction event has no reason, even for recovery attempts.
      assert.equal(harness.emit("session_before_compact", {}), undefined);
      const projected = harness.emit("context", { messages }) as { messages: unknown[] };
      assert.match(JSON.stringify(projected.messages), /gen_001: earlier turns/);
      assert.doesNotMatch(JSON.stringify(messages), /gen_001/);
      assert.match(harness.notifications.at(-1)!.message, /~[\d.]+k tokens saved · \d+ folded/);
      assert.match(harness.statuses.at(-1)!.text, /~[\d.]+k saved/);
      const response = (input: number) => ({ message: {
        role: "assistant", usage: { input, cacheRead: 0, cacheWrite: 0 },
      } });
      harness.emit("message_end", response(0));
      harness.emit("message_end", response(300));
      harness.emit("message_end", response(400));
      const metrics = path.join(harness.omp.storageRoot, "omp", "metrics.jsonl");
      const rows = readFileSync(metrics, "utf8").trim().split("\n").map(line => JSON.parse(line));
      assert.deepEqual(rows.map(row => [row.turn, row.didFlush, row.flushCount]), [[1, true, 1], [2, false, 1]]);
      harness.omp.thresholdCompaction = true;
      assert.deepEqual(harness.emit("session_before_compact", {}), { cancel: true });
      harness.omp.thresholdCompaction = false;
      assert.equal(harness.emit("session_before_compact", {}), undefined);
      const paged = await harness.callTool("read_ref", { id: "obs_001" });
      assert.match(paged.content[0]!.text, /file_1.ts line 1:/);
      await harness.runCommand("vctx", "status");
      assert.equal(paged.details.pinned, false);
      const details = harness.notifications.at(-1)!.message;
      assert.match(details, /1 batch.*\d+ folded.*\d+ refs?.*page faults?/s);
      assert.doesNotMatch(details, /pin/i);
      await harness.runCommand("vctx", "unpin");
      assert.match(harness.notifications.at(-1)!.message, /\/vctx manifest/);
      await harness.runCommand("vctx", "flush");
      assert.match(harness.notifications.at(-1)!.message, /No cold outputs to fold/);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("handles session_before_compact Cases A, B, C, manual/retry passthrough, and VCTX_INTERCEPT_COMPACT=0", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-compact-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "compact-int",
        hasUI: true,
        contextWindow: 40_000,
      });

      const { messages, toolEvents } = buildFlushMessages(14, 120);
      for (const te of toolEvents) harness.emit("tool_result", te);
      harness.setProjectionMessages(messages);

      // Manual /compact and willRetry always pass through to Pi.
      assert.equal(
        harness.emit("session_before_compact", { reason: "manual", willRetry: false }),
        undefined,
      );
      assert.equal(
        harness.emit("session_before_compact", { reason: "threshold", willRetry: true }),
        undefined,
      );

      // VCTX_INTERCEPT_COMPACT=0 disables interception completely.
      withEnv({ VCTX_INTERCEPT_COMPACT: "0" }, () => {
        assert.equal(
          harness.emit("session_before_compact", { reason: "threshold", willRetry: false }),
          undefined,
        );
      });

      // Case B: emergency batch fold reclaims headroom and cancels Pi compaction.
      const resB = harness.emit("session_before_compact", {
        reason: "threshold",
        willRetry: false,
      }) as { cancel: boolean } | undefined;
      assert.deepEqual(resB, { cancel: true });
      assert.equal(harness.appendedEntries.length, 1);

      // Case A: already folded and below 0.92 ceiling -> cancels again with ZERO new folds/checkpoints.
      const resA = harness.emit("session_before_compact", {
        reason: "threshold",
        willRetry: false,
      }) as { cancel: boolean } | undefined;
      assert.deepEqual(resA, { cancel: true });
      assert.equal(harness.appendedEntries.length, 1);

      // Case C: fresh harness with tiny cold batch below minBatch -> falls back to Pi compaction.
      const harnessC = createMockHarness({
        cwd: tempDir,
        sessionId: "compact-case-c",
        hasUI: true,
        contextWindow: 40_000,
      });
      const tiny = buildFlushMessages(3, 10);
      for (const te of tiny.toolEvents) harnessC.emit("tool_result", te);
      harnessC.setProjectionMessages(tiny.messages);
      assert.equal(
        harnessC.emit("session_before_compact", { reason: "threshold", willRetry: false }),
        undefined,
      );
      // Otherwise a slow LLM compaction looks like pi-vctx is broken (#8).
      assert.match(harnessC.notifications.at(-1)!.message, /can free ~\d[\d,]* tokens.*leaving compaction to the host/);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("rehydrates safely across session_start/session_tree, ignores foreign checkpoints, and prunes expired sessions", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-rehydrate-"));
    try {
      const storageRoot = path.join(suiteAgentDir, "vctx");
      // Create an expired session older than 7 days, plus an expired
      // ref-less session dir (only ref-less dirs are prunable now).
      const expiredStore = new VirtualContextStore(storageRoot, "expired-session");
      expiredStore.writeRef("obs_001", "stale payload");
      const tenDaysAgo = new Date(Date.now() - 10 * 86_400_000);
      utimesSync(expiredStore.refsDir, tenDaysAgo, tenDaysAgo);
      utimesSync(expiredStore.sessionDir, tenDaysAgo, tenDaysAgo);
      const expiredEmptyDir = path.join(storageRoot, "expired-empty-session");
      mkdirSync(expiredEmptyDir, { recursive: true });
      utimesSync(expiredEmptyDir, tenDaysAgo, tenDaysAgo);

      // Pre-existing obs_001 on disk for active session (e.g. from another branch).
      const activeStore = new VirtualContextStore(storageRoot, "sess-main");
      activeStore.writeRef("obs_001", "branch-1 original payload");

      const foreignCheckpoint = {
        version: 1,
        sessionId: "other-session",
        nextRefSeq: 2,
        foldedMap: { tc_foreign: "[Paged out #obs_001]" },
        pinnedArtifacts: ["file:foreign.ts"],
        refs: {},
        toolCallToRef: {},
        manifest: [],
        flushCount: 1,
        faultCount: 0,
        tokensSavedTotal: 1000,
      };

      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "sess-main",
        hasUI: true,
        contextWindow: 40_000,
        branchEntries: [
          { type: "custom", customType: "vctx-checkpoint", data: foreignCheckpoint },
        ],
      });

      harness.emit("session_start", {});
      // Ref-less expired dir pruned on session_start; ref-bearing expired
      // session preserved so a resume can still restore its folded handles.
      assert.equal(existsSync(expiredEmptyDir), false);
      assert.equal(expiredStore.readRef("obs_001").found, true);

      // Foreign checkpoint was ignored, and next fold must NOT overwrite obs_001 on disk!
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      for (const te of toolEvents) harness.emit("tool_result", te);
      const projected = harness.emit("context_with_system", { messages }) as
        | { messages: Array<{ toolCallId?: string; content?: Array<{ text: string }> }> }
        | undefined;
      assert.ok(projected);
      assert.match(JSON.stringify(projected.messages), /#obs_002 read/);
      assert.equal(activeStore.readRef("obs_001").text, "branch-1 original payload");
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("calibrates local charsPerToken from projected messages and reported prompt usage", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-calib-"));
    try {
      const harness = createMockHarness({
        cwd: tempDir,
        sessionId: "local-calib",
        hasUI: false,
        contextWindow: 32_000,
        provider: "llama.cpp",
        baseUrl: "http://127.0.0.1:8080/v1",
        cost: { input: 0, cacheRead: 0, cacheWrite: 0 },
      });

      // Turn 1: ~14k tokens of message text (below 0.65 * 32k = 20.8k).
      const turn1 = buildFlushMessages(8, 100);
      for (const te of turn1.toolEvents) harness.emit("tool_result", te);
      assert.equal(harness.emit("context_with_system", { messages: turn1.messages }), undefined);

      // The provider reports ~4 chars/token on projected messages.
      harness.emit("message_end", {
        message: {
          role: "assistant",
          usage: { input: 14_500, cacheRead: 0, cacheWrite: 0 },
        },
      });

      // Turn 2: ~22k tokens of message text (> 0.65 * 32k = 20.8k) MUST trigger local flush now!
      const turn2 = buildFlushMessages(13, 100);
      for (const te of turn2.toolEvents.slice(8)) harness.emit("tool_result", te);
      const projected = harness.emit("context_with_system", { messages: turn2.messages }) as
        | { messages: unknown[] }
        | undefined;
      assert.ok(projected, "local high-water flush must not be delayed by bloated JSON payload calibration");
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("supports VCTX_HSA_EMPTY_WRAP=0 and never crashes message_end if metrics path is a symlink", () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-toggles-"));
    try {
      withEnv({ VCTX_HSA_EMPTY_WRAP: "0" }, () => {
        const harness = createMockHarness({
          cwd: tempDir,
          sessionId: "hsa-disabled",
          hasUI: false,
        });
        const res = harness.emit("tool_result", {
          toolCallId: "tc_empty",
          toolName: "grep",
          input: { pattern: "missing" },
          content: [{ type: "text", text: "" }],
          isError: false,
        });
        assert.equal(res, undefined, "HSA empty wrap must be skipped when VCTX_HSA_EMPTY_WRAP=0");
      });

      // A symlinked log must not interrupt the response or overwrite another file.
      const outside = path.join(tempDir, "outside.txt");
      writeFileSync(outside, "safe", "utf8");
      const sessDir = path.join(suiteAgentDir, "vctx", "symlink-metrics");
      mkdirSync(sessDir, { recursive: true });
      symlinkSync(outside, path.join(sessDir, "metrics.jsonl"));

      const harness2 = createMockHarness({
        cwd: tempDir,
        sessionId: "symlink-metrics",
        hasUI: false,
      });
      assert.doesNotThrow(() => {
        harness2.emit("message_end", { message: {
          role: "assistant", usage: { input: 10, cacheRead: 0, cacheWrite: 0 },
        } });
      });
      assert.equal(readFileSync(outside, "utf8"), "safe");
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("upgrades legacy sessions by default and preserves refs through resume and branch switch", async () => {
    const tempDir = mkdtempSync(path.join(tmpdir(), "pi-vctx-ext-v2-"));
    const messages: Array<Record<string, unknown>> = [{ role: "user", content: [{ type: "text", text: "go" }], timestamp: 1 }];
    for (let n = 1; n <= 40; n++) {
      messages.push(
        { role: "assistant", timestamp: n + 1, content: [{ type: "toolCall", id: `c${n}`, name: "eval", arguments: { title: `Step ${n}`, code: "x" } }] },
        { role: "toolResult", toolCallId: `c${n}`, toolName: "eval", isError: false, timestamp: n + 1, content: [{ type: "text", text: `row ${n} of the output\n`.repeat(350) }] },
      );
    }
    const options = { cwd: tempDir, sessionId: "v2", hasUI: true, ompThreshold: 60_000, contextWindow: 200_000, projectionMessages: messages };
    try {
      const old = createMockHarness(options);
      withEnv({ VCTX_ENGINE: "legacy" }, () => void old.emit("context", { messages }));
      const legacy = old.appendedEntries[0]!;
      assert.equal((legacy.data as { version: number }).version, 1);

      const first = createMockHarness({ ...options, branchEntries: [{ type: "custom", ...legacy }] });
      first.emit("session_start", {});
      const sent = first.emit("context", { messages }) as { messages: Array<Record<string, unknown>> };
      assert.ok(sent.messages.length < messages.length);
      const entry = first.appendedEntries[0]!;
      assert.equal((entry.data as { version: number }).version, 2);
      const page = await first.callTool("read_ref", { id: "gen_001" });
      assert.match(page.content[0]!.text, /Step 1/);
      await first.runCommand("vctx", "status");

      const second = createMockHarness({ ...options, branchEntries: [{ type: "custom", ...entry }] });
      second.emit("session_start", {});
      assert.deepEqual(second.emit("context", { messages }), sent);
      assert.deepEqual(second.notifications.filter((n) => n.level === "warning"), []);

      const original = await second.callTool("read_ref", { id: "obs_001" });
      assert.match(original.content[0]!.text, /row 1 of the output/);
      assert.doesNotMatch(original.content[0]!.text, /--- output ---/);
      // The legacy engine must not take capsule entries for damaged checkpoints.
      await withEnv({ VCTX_ENGINE: "legacy" }, async () => {
        const back = createMockHarness({ ...options, branchEntries: [{ type: "custom", ...entry }] });
        back.emit("session_start", {});
        assert.deepEqual(back.notifications.filter((n) => n.level === "warning"), []);
      });

      second.setBranchEntries([]);
      second.emit("session_tree", {});
      second.emit("context", { messages: messages.slice(0, 5) });
      assert.equal(second.appendedEntries.length, 0);
    } finally {
      rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it("defaults Pi storageRoot to PI_CODING_AGENT_DIR/vctx without touching cwd and honors VCTX_STORAGE_ROOT", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-cwd-"));
    try {
      const harness = createMockHarness({
        cwd,
        sessionId: "private-store",
        hasUI: false,
        contextWindow: 40_000,
        activeTools: ["read", "read_ref"],
      });
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      for (const toolEvent of toolEvents) harness.emit("tool_result", toolEvent);
      const projected = harness.emit("context_with_system", { messages }) as { messages: unknown[] } | undefined;
      assert.ok(projected?.messages);
      assert.equal(existsSync(path.join(cwd, ".pi", "vctx")), false);
      assert.equal(existsSync(path.join(suiteAgentDir, "vctx", "private-store", "refs", "obs_001.txt")), true);

      withEnv({ VCTX_STORAGE_ROOT: ".custom-vctx" }, () => {
        const overrideHarness = createMockHarness({
          cwd,
          sessionId: "env-override",
          hasUI: false,
          contextWindow: 40_000,
          activeTools: ["read", "read_ref"],
        });
        for (const toolEvent of toolEvents) overrideHarness.emit("tool_result", toolEvent);
        overrideHarness.emit("context_with_system", { messages });
        assert.equal(existsSync(path.join(cwd, ".custom-vctx", "env-override", "refs", "obs_001.txt")), true);

        const ompOverride = createMockHarness({
          cwd,
          sessionId: "omp-env-override",
          hasUI: false,
          contextWindow: 40_000,
          ompThreshold: 30_000,
        });
        for (const toolEvent of toolEvents) ompOverride.emit("tool_result", toolEvent);
        ompOverride.emit("context", { messages });
        assert.equal(existsSync(path.join(cwd, ".custom-vctx", "omp-env-override", "refs", "obs_001.txt")), true);
      });

      const legacyRoot = path.join(cwd, ".pi", "vctx");
      const legacyStore = new VirtualContextStore(legacyRoot, "legacy-sess");
      legacyStore.writeRef("obs_001", "legacy payload");
      const legacyHarness = createMockHarness({
        cwd,
        sessionId: "legacy-sess",
        hasUI: false,
        contextWindow: 40_000,
        activeTools: ["read", "read_ref"],
      });
      legacyHarness.emit("session_start", {});
      const legacyRead = await legacyHarness.callTool("read_ref", { id: "obs_001" });
      assert.equal(legacyRead.isError, false);
      assert.match(legacyRead.content[0]!.text, /legacy payload/);
      assert.equal(existsSync(path.join(suiteAgentDir, "vctx", "legacy-sess")), false);
      assert.equal(existsSync(path.join(legacyRoot, "legacy-sess", "refs", "obs_001.txt")), true);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("previews and folds pre-install Pi history on resume without prior tool events or checkpoints", async () => {
    const { messages } = buildFlushMessages(20, 170);
    const options = {
      cwd: suiteAgentDir, sessionId: "pre-install", hasUI: true, contextWindow: 100_000,
      reserveTokens: 15_000, projectionMessages: messages, usageTokens: 44_291,
    };
    const harness = createMockHarness(options);
    harness.emit("session_start", { reason: "resume" });
    await withEnv({ VCTX_INTERCEPT_COMPACT: "0" }, async () => {
      await harness.runCommand("vctx", "status");
      const before = harness.notifications.at(-1)!.message;
      assert.match(before, /Folding +Eligible/);
      assert.match(before, /Window +85,000 tokens/);
      assert.match(before, /Pi usage +44,291 tokens/);
      assert.match(before, /Intercept +Off/);
      assert.equal(harness.appendedEntries.length, 0);
      assert.equal(existsSync(path.join(suiteAgentDir, "vctx", options.sessionId, "refs")), false);
      assert.equal(harness.emit("session_before_compact", { reason: "threshold" }), undefined);

      const sent = harness.emit("context_with_system", { messages }) as { messages: unknown[] };
      assert.ok(sent.messages.length < messages.length);
      assert.equal(sent.messages[1], messages[1], "original user message retained");
      assert.equal(harness.appendedEntries.length, 1);
      await harness.runCommand("vctx", "status");
      const estimates = harness.notifications.at(-1)!.message.match(/History +~([\d.]+)k tokens.*~([\d.]+)k after VCTX/);
      assert.ok(estimates && Number(estimates[1]) > Number(estimates[2]));
      assert.deepEqual(harness.emit("context_with_system", { messages }), sent);
      assert.equal(harness.appendedEntries.length, 1);

      // A host can switch sessions before dispatching its next session_start event.
      const switched = createMockHarness({ ...options, sessionId: "different-session" });
      switched.emit("session_start", {});
      switched.setSessionId(options.sessionId);
      switched.setBranchEntries([{ type: "custom", ...harness.appendedEntries[0]! }]);
      assert.deepEqual(switched.emit("context_with_system", { messages }), sent);
      assert.equal(switched.appendedEntries.length, 0, "must restore, not archive the same turns twice");
      const restored = await switched.callTool("read_ref", { id: "obs_001" });
      assert.match(restored.content[0]!.text, /file_1.ts line 1: x+/);
    });
  });

  it("explains the active gate without flushing and drops obsolete vetoes after an extension cut", async () => {
    const { messages } = buildFlushMessages(14, 120);
    const harness = createMockHarness({
      cwd: suiteAgentDir, sessionId: "extension-cut", hasUI: true, contextWindow: 100_000,
      projectionMessages: messages, provider: "llama.cpp", cost: { input: 0, cacheRead: 0, cacheWrite: 0 },
    });
    await harness.runCommand("vctx", "status");
    assert.match(harness.notifications.at(-1)!.message, /Below local high-water/);
    assert.equal(harness.appendedEntries.length, 0);
    await harness.runCommand("vctx", "flush");
    assert.equal(harness.appendedEntries.length, 1);
    const threshold = { reason: "threshold", willRetry: false };
    assert.deepEqual(harness.emit("session_before_compact", threshold), { cancel: true });
    assert.equal(harness.emit("session_before_compact", { reason: "overflow", willRetry: false }), undefined);
    // A short visible answer can carry a large amount of hidden reasoning in the provider receipt.
    harness.setProjectionMessages([...messages, { role: "assistant", content: "Done", usage: { output: 95_000 } }]);
    await harness.runCommand("vctx", "status");
    const large = harness.notifications.at(-1)!.message.match(/History +~([\d.]+)k tokens.*~([\d.]+)k after VCTX/);
    assert.ok(large && Number(large[1]) > Number(large[2]) && Number(large[2]) >= 95);
    assert.equal(harness.emit("session_before_compact", threshold), undefined);
    harness.setBranchEntries([
      { type: "custom", ...harness.appendedEntries[0]! },
      { type: "compaction", fromHook: true, details: { compactor: "pi-tuck" }, tokensBefore: 44_291 },
    ]);
    harness.setProjectionMessages([{ role: "user", content: "Continue from the summary" }]);
    await harness.runCommand("vctx", "status");
    const after = harness.notifications.at(-1)!.message;
    assert.match(after, /No eligible older turns/);
    assert.match(after, /Last cut +pi-tuck.*44,291 tokens before/);
    assert.equal(harness.emit("session_before_compact", threshold), undefined);
    assert.equal(harness.appendedEntries.length, 1);
  });

  it("distinguishes a small eligible batch from a cache break-even wait", async () => {
    const { messages } = buildFlushMessages(5, 75);
    await withEnv({ VCTX_MODE: "api", VCTX_HOT_WINDOW: "2", VCTX_MIN_BATCH_TOKENS: "10000" }, async () => {
      const harness = createMockHarness({
        cwd: suiteAgentDir, sessionId: "small-batch", hasUI: true, contextWindow: 40_000, projectionMessages: messages,
      });
      await harness.runCommand("vctx", "status");
      assert.match(harness.notifications.at(-1)!.message, /Waiting for cache break-even/);
      harness.setProjectionMessages([...messages, { role: "user", content: "u".repeat(106_000) }]);
      await harness.runCommand("vctx", "status");
      assert.match(harness.notifications.at(-1)!.message, /Below minimum batch/);
      assert.equal(harness.appendedEntries.length, 0);
    });
  });

  it("skips folding in context_with_system, session_before_compact, and /vctx flush when read_ref is absent from active tools", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-subagent-"));
    try {
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      const activeTools = ["read", "edit", "bash"];
      const harness = createMockHarness({
        cwd,
        sessionId: "restricted-child",
        hasUI: true,
        contextWindow: 40_000,
        projectionMessages: messages,
        activeTools,
      });
      harness.emit("session_start", { reason: "resume" });
      assert.match(harness.statuses.at(-1)!.text, /Paused.*read_ref/);
      await harness.runCommand("vctx", "status");
      assert.match(harness.notifications.at(-1)!.message, /Paused +read_ref is not active.*Resume +Include read_ref/s);
      assert.doesNotMatch(harness.notifications.at(-1)!.message, /Ready/);
      for (const toolEvent of toolEvents) harness.emit("tool_result", toolEvent);

      assert.equal(harness.emit("context_with_system", { messages }), undefined);
      assert.equal(harness.emit("session_before_compact", { reason: "threshold", willRetry: false }), undefined);
      await harness.runCommand("vctx", "flush");
      assert.match(harness.notifications.at(-1)!.message, /read_ref is not active/);
      assert.equal(harness.appendedEntries.length, 0);
      assert.equal(existsSync(path.join(suiteAgentDir, "vctx", "restricted-child", "refs")), false);
      assert.deepEqual(activeTools, ["read", "edit", "bash"], "respect the host allowlist");
      activeTools.push("read_ref");
      assert.ok(harness.emit("context_with_system", { messages }));
      assert.match(harness.statuses.at(-1)!.text, /saved/);
      assert.equal(harness.appendedEntries.length, 1);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("keeps existing folds projected if read_ref becomes inactive mid-session", () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-mid-toggle-"));
    try {
      const { messages, toolEvents } = buildFlushMessages(18, 120);
      const activeTools = ["read", "read_ref"];
      const harness = createMockHarness({
        cwd,
        sessionId: "mid-toggle",
        hasUI: false,
        contextWindow: 40_000,
        projectionMessages: messages,
        activeTools,
      });
      for (const toolEvent of toolEvents) harness.emit("tool_result", toolEvent);
      const first = harness.emit("context_with_system", { messages }) as { messages: unknown[] } | undefined;
      assert.ok(first?.messages);

      activeTools.length = 0;
      activeTools.push("read");
      const afterToggle = harness.emit("context_with_system", { messages }) as { messages: unknown[] } | undefined;
      assert.deepEqual(afterToggle, first);
      assert.equal(harness.emit("session_before_compact", { reason: "threshold" }), undefined);

      const more = buildFlushMessages(18, 120, "extra");
      const extraMessages = [...messages, ...more.messages];
      for (const event of more.toolEvents) harness.emit("tool_result", event);
      const beforeEntries = harness.appendedEntries.length;
      const projectedMore = harness.emit("context_with_system", { messages: extraMessages }) as { messages: unknown[] } | undefined;
      assert.ok(projectedMore?.messages);
      assert.equal(harness.appendedEntries.length, beforeEntries);
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("summarizes Pi codemode nestedCalls in capsules, keeps read_ref model-only, and retrieves archived codemode output", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-codemode-"));
    try {
      const { messages: tailMessages } = buildFlushMessages(16, 120, "tail");
      const scriptCode = `const src = await tools.read({ path: "src/server.ts" });\nconst res = await tools.bash({ command: "npm test" });\n// ${"x".repeat(300)}`;
      const scriptOutput = `Script completed\nWall time 0.4 seconds\nOutput:\n${"PASS server.test.ts\n".repeat(120)}`;
      const messages = [
        { role: "system", content: "Leading system prompt" },
        { role: "user", content: [{ type: "text", text: "Run checks via codemode" }] },
        {
          role: "assistant",
          timestamp: 10,
          content: [{ type: "toolCall", id: "cm_1", name: "codemode", arguments: { code: scriptCode } }],
        },
        {
          role: "toolResult",
          toolCallId: "cm_1",
          toolName: "codemode",
          content: [{ type: "text", text: scriptOutput }],
          nestedCalls: {
            complete: true,
            calls: [
              { id: "cm_1/1", name: "read", arguments: { path: "src/server.ts" }, status: "ok" },
              { id: "cm_1/2", name: "bash", arguments: { command: "npm test" }, status: "ok" },
            ],
          },
          isError: false,
          timestamp: 11,
        },
        ...tailMessages.slice(2),
      ];
      const harness = createMockHarness({
        cwd,
        sessionId: "pi-codemode-session",
        hasUI: false,
        contextWindow: 40_000,
        projectionMessages: messages,
      });

      assert.equal(harness.getTool("read_ref")?.exposure, "model-only");
      const projected = harness.emit("context_with_system", { messages }) as {
        messages: Array<{ role: string; toolCallId?: string; content?: Array<{ text?: string }> }>;
      } | undefined;
      assert.ok(projected?.messages);

      const capsuleText = projected.messages
        .filter((m) => m.role === "toolResult" && m.toolCallId?.startsWith("vctx_"))
        .map((m) => m.content?.[0]?.text ?? "")
        .join("\n");
      assert.doesNotMatch(capsuleText, /codemode: codemode/);
      assert.match(capsuleText, /#obs_001 codemode: \$ npm test; read src\/server\.ts \|/);

      const ref = await harness.callTool("read_ref", { id: "obs_001" });
      assert.equal(ref.isError, false);
      assert.ok(ref.content[0]!.text.includes('tools.read({ path: "src/server.ts" })'));
      assert.ok(ref.content[0]!.text.includes("PASS server.test.ts"));
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("splits oversized capsules for Pi compaction without breaking tool pairing or surrogate pairs", () => {
    const emojiLine = "😀".repeat(1200);
    const lines = Array.from({ length: 40 }, (_, i) => `#obs_${String(i + 1).padStart(3, "0")} read: src/module_${i + 1}.ts | 100 lines, 4.0KB`);
    const bigText = `[gen_001: earlier turns, archived]\n${lines.join("\n")}\n${emojiLine}`;
    const chunks = splitCapsuleText(bigText, COMPACTION_CAPSULE_MAX_CHARS);
    assert.ok(chunks.length >= 3);
    for (const chunk of chunks) {
      assert.ok(chunk.length <= COMPACTION_CAPSULE_MAX_CHARS);
      // No lone UTF-16 surrogates from mid-character slicing.
      assert.doesNotMatch(chunk, /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/);
    }
    assert.ok(chunks.join("\n").includes("#obs_001"));
    assert.ok(chunks.join("\n").includes("#obs_040"));

    const expanded = expandCapsulesForCompaction([
      { role: "user", content: [{ type: "text", text: "Keep going" }] },
      {
        role: "assistant",
        stopReason: "toolUse",
        content: [{ type: "toolCall", id: "vctx_gen_001_0", name: "read_ref", arguments: { id: "gen_001" } }],
      },
      {
        role: "toolResult",
        toolCallId: "vctx_gen_001_0",
        toolName: "read_ref",
        content: [{ type: "text", text: bigText }],
        isError: false,
      },
    ]);
    assert.equal(expanded.length, 1 + chunks.length * 2);
    const open = new Set<string>();
    for (const msg of expanded) {
      if (msg.role === "assistant") {
        for (const block of msg.content as Array<{ type: string; id: string }>) {
          if (block.type === "toolCall") open.add(block.id);
        }
      } else if (msg.role === "toolResult") {
        assert.ok(open.delete(msg.toolCallId!), `unmatched toolResult ${msg.toolCallId}`);
        const text = (msg.content as Array<{ text: string }>)[0]!.text;
        assert.ok(text.length <= COMPACTION_CAPSULE_MAX_CHARS);
      }
    }
    assert.deepEqual([...open], []);
  });

  it("projects Pi compaction preparation on manual/overflow/intercept-off handoff without truncating capsules or touching OMP", async () => {
    const cwd = mkdtempSync(path.join(tmpdir(), "pi-vctx-compact-handoff-"));
    try {
      // Build a long session with 45 turns so VCTX folds multi-turn capsules > 2,000 chars.
      const messages: Array<Record<string, unknown>> = [
        { role: "system", content: "Leading system prompt" },
        { role: "user", content: [{ type: "text", text: "Audit every module" }] },
      ];
      for (let i = 1; i <= 45; i++) {
        const id = `long_${i}`;
        messages.push({
          role: "assistant",
          timestamp: 1_000 + i,
          content: [
            { type: "text", text: `Checked module ${i} and recorded finding F-${i}.` },
            {
              type: "toolCall",
              id,
              name: "edit",
              arguments: { path: `src/module_${i}.ts`, oldText: "a".repeat(600), newText: "b".repeat(600) },
            },
          ],
        });
        messages.push({
          role: "toolResult",
          toolCallId: id,
          toolName: "edit",
          timestamp: 1_000 + i,
          isError: false,
          content: [{ type: "text", text: `Updated src/module_${i}.ts\n${"diff line\n".repeat(120)}` }],
        });
      }

      const rawToSummarize = messages.slice(1, -6); // keep last 3 turns hot, summarize the rest
      const rawSerialized = serializeConversation(convertToLlm(rawToSummarize as never));

      await withEnv({ VCTX_INTERCEPT_COMPACT: "0", VCTX_MODE: "local", VCTX_LOCAL_HIGH_WATER: "0.25", VCTX_MIN_BATCH_TOKENS: "500" }, () => {
        const harness = createMockHarness({
          cwd,
          sessionId: "pi-long-compact",
          hasUI: false,
          contextWindow: 40_000,
          projectionMessages: messages,
        });

        // Trigger a real VCTX fold first via context_with_system.
        const projected = harness.emit("context_with_system", { messages }) as { messages: unknown[] } | undefined;
        assert.ok(projected?.messages);
        const checkpointsBefore = harness.appendedEntries.length;
        assert.ok(checkpointsBefore >= 1);

        // Manual /compact with VCTX_INTERCEPT_COMPACT=0 (same scenario as issue #35).
        const manualPrep = {
          messagesToSummarize: rawToSummarize.slice(),
          turnPrefixMessages: [],
        };
        const manualResult = harness.emit("session_before_compact", {
          reason: "manual",
          willRetry: false,
          preparation: manualPrep,
        });
        assert.equal(manualResult, undefined, "never cancel manual compaction");
        assert.equal(harness.appendedEntries.length, checkpointsBefore, "handoff must not write new checkpoints");

        const projectedSerialized = serializeConversation(convertToLlm(manualPrep.messagesToSummarize as never));
        assert.ok(
          projectedSerialized.length < rawSerialized.length * 0.35,
          `expected big compaction reduction: raw=${rawSerialized.length}, projected=${projectedSerialized.length}`,
        );
        assert.doesNotMatch(projectedSerialized, /more characters truncated/, "capsules must not be chopped at Pi's 2k toolResult cap");
        assert.ok(projectedSerialized.includes("finding F-1."), "earliest folded assistant text preserved");
        assert.ok(projectedSerialized.includes("finding F-35."), "later folded assistant text preserved");

        // Overflow recovery also gets projected.
        const overflowPrep = {
          messagesToSummarize: rawToSummarize.slice(),
          turnPrefixMessages: [],
        };
        assert.equal(
          harness.emit("session_before_compact", {
            reason: "overflow",
            willRetry: true,
            preparation: overflowPrep,
          }),
          undefined,
        );
        assert.ok(overflowPrep.messagesToSummarize.length < rawToSummarize.length);

        // Frozen preparation degrades gracefully without throwing.
        const frozen = Object.freeze(rawToSummarize.slice()) as unknown as Array<Record<string, unknown>>;
        assert.equal(
          harness.emit("session_before_compact", {
            reason: "manual",
            willRetry: false,
            preparation: { messagesToSummarize: frozen, turnPrefixMessages: [] },
          }),
          undefined,
        );

        // OMP handoff stays completely untouched.
        const ompHarness = createMockHarness({
          cwd,
          sessionId: "omp-untouched-compact",
          hasUI: false,
          contextWindow: 40_000,
          ompThreshold: 35_000,
          projectionMessages: messages,
        });
        assert.ok(ompHarness.emit("context", { messages: messages.slice(1) }));
        const ompPrep = {
          messagesToSummarize: rawToSummarize.slice(),
          turnPrefixMessages: [],
        };
        assert.equal(
          ompHarness.emit("session_before_compact", {
            reason: "manual",
            willRetry: false,
            preparation: ompPrep,
          }),
          undefined,
        );
        assert.deepEqual(ompPrep.messagesToSummarize, rawToSummarize);
      });
    } finally {
      rmSync(cwd, { recursive: true, force: true });
    }
  });

  it("preserves metrics and skips flush calibration across flush -> aborted -> retry and billed aborts", () => {
    withEnv(
      {
        VCTX_CACHE_PRICE_RATIO: undefined,
        VCTX_HOT_WINDOW: undefined,
        VCTX_MIN_BATCH_TOKENS: undefined,
        VCTX_EXPECTED_FUTURE_TURNS: undefined,
      },
      () => {
        const runScenario = (mode: "normal" | "aborted-retry" | "billed-abort") => {
          const tempDir = mkdtempSync(path.join(tmpdir(), `pi-vctx-ext-abort-${mode}-`));
          try {
            const sessionId = `abort-calib-${mode}`;
            const harness = createMockHarness({
              cwd: tempDir,
              sessionId,
              hasUI: false,
              contextWindow: 200_000,
              cost: { input: 8, cacheRead: 0.4, cacheWrite: 0 },
            });

            // Large leading user prompt so frozenPrefixTokens comfortably exceeds 16_384.
            const bigSpec = "specification requirement detail line\n".repeat(2_200);
            const messages: Array<Record<string, unknown>> = [
              { role: "system", content: "Leading system prompt" },
              { role: "user", content: [{ type: "text", text: bigSpec }] },
            ];
            const addTurns = (from: number, to: number, linesPerTool: number) => {
              for (let i = from; i <= to; i++) {
                const id = `tc_${i}`;
                const text = Array.from({ length: linesPerTool }, (_, k) => `turn ${i} line ${k}: ${"x".repeat(60)}`).join("\n");
                harness.emit("tool_result", {
                  toolCallId: id,
                  toolName: "read",
                  input: { path: `src/f${i}.ts` },
                  content: [{ type: "text", text }],
                  isError: false,
                });
                messages.push(
                  {
                    role: "assistant",
                    content: [{ type: "toolCall", id, name: "read", arguments: { path: `src/f${i}.ts` } }],
                    timestamp: i * 10,
                  },
                  {
                    role: "toolResult",
                    toolCallId: id,
                    toolName: "read",
                    isError: false,
                    content: [{ type: "text", text }],
                    timestamp: i * 10 + 1,
                  },
                );
              }
            };

            // Turn before flush: establish warm live epoch.
            addTurns(1, 5, 60);
            harness.emit("context_with_system", { messages: messages.slice() });
            harness.emit("message_end", {
              message: {
                role: "assistant",
                stopReason: "stop",
                usage: { input: 2_000, cacheRead: 38_000, cacheWrite: 0 },
              },
            });

            // Trigger flush #1 with large cold payload and small hot tail so break-even clears cleanly.
            addTurns(6, 16, 220);
            addTurns(17, 24, 30);
            const flush1 = harness.emit("context_with_system", { messages: messages.slice() });
            assert.ok(flush1, `${mode}: expected flush #1 to fire`);

            const missUsage = { input: 52_000, cacheRead: 1_500, cacheWrite: 0 };
            if (mode === "normal") {
              harness.emit("message_end", {
                message: { role: "assistant", stopReason: "stop", usage: missUsage },
              });
            } else if (mode === "aborted-retry") {
              // 0-token aborted attempt after flush, followed by Pi re-projecting and retrying.
              harness.emit("message_end", {
                message: {
                  role: "assistant",
                  stopReason: "aborted",
                  usage: { input: 0, cacheRead: 0, cacheWrite: 0 },
                },
              });
              harness.emit("context_with_system", { messages: messages.slice() });
              harness.emit("message_end", {
                message: { role: "assistant", stopReason: "stop", usage: missUsage },
              });
            } else {
              // Billed aborted attempt after flush: must still record usage, must not calibrate.
              harness.emit("message_end", {
                message: { role: "assistant", stopReason: "aborted", usage: missUsage },
              });
            }

            const metricsPath = path.join(suiteAgentDir, "vctx", sessionId, "metrics.jsonl");
            const rows = readFileSync(metricsPath, "utf8")
              .trim()
              .split("\n")
              .map((line) => JSON.parse(line) as { didFlush: boolean; promptTokens: number });

            // Modest second batch: clears unpenalized break-even (ratio=0), deferred if calibrated (~1).
            addTurns(25, 33, 140);
            addTurns(34, 41, 20);
            const flush2 = harness.emit("context_with_system", { messages: messages.slice() });
            const checkpointsAfter = harness.appendedEntries.length;

            return { rows, checkpointsAfter, flush2Projected: Boolean(flush2) };
          } finally {
            rmSync(tempDir, { recursive: true, force: true });
          }
        };

        const normal = runScenario("normal");
        const abortedRetry = runScenario("aborted-retry");
        const billedAbort = runScenario("billed-abort");

        // Existing metrics behavior preserved in all three cases: 2 rows, row 2 has didFlush=true.
        for (const [label, res] of [
          ["normal", normal],
          ["aborted-retry", abortedRetry],
          ["billed-abort", billedAbort],
        ] as const) {
          assert.equal(res.rows.length, 2, `${label}: expected warm turn + flush turn recorded`);
          assert.equal(res.rows[0]!.didFlush, false, `${label}: warm turn should have didFlush=false`);
          assert.equal(res.rows[1]!.didFlush, true, `${label}: flush turn should record didFlush=true`);
          assert.equal(res.rows[1]!.promptTokens, 53_500, `${label}: expected billed prompt tokens recorded`);
        }

        // Normal miss calibrates flushPrefixMissRatio upward and defers the modest 2nd flush;
        // aborted-retry and billed-abort skip calibration so the 2nd flush fires as before.
        assert.equal(normal.checkpointsAfter, 1, "calibrated normal miss should defer modest 2nd flush");
        assert.equal(abortedRetry.checkpointsAfter, 2, "aborted-retry must skip calibration");
        assert.equal(billedAbort.checkpointsAfter, 2, "billed-abort must skip calibration");
      },
    );
  });
});
