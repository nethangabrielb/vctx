import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import {
  isAnthropicCapsulePinEnabled,
  pinAnthropicFrozenCapsule,
  type AnthropicCacheControl,
} from "../packages/runtime/anthropic-cache.ts";
import { registerVctx } from "../packages/runtime/index.ts";

function makeBasePayload(
  messages: unknown[],
  opts?: {
    toolCc?: AnthropicCacheControl | null;
    systemCc?: AnthropicCacheControl | null;
    topLevelCc?: AnthropicCacheControl;
  },
) {
  const toolCc = opts?.toolCc === undefined ? { type: "ephemeral" as const, ttl: "1h" } : opts.toolCc;
  const systemCc = opts?.systemCc === undefined ? { type: "ephemeral" as const, ttl: "1h" } : opts.systemCc;
  return {
    ...(opts?.topLevelCc ? { cache_control: opts.topLevelCc } : {}),
    tools: [
      {
        name: "read_ref",
        ...(toolCc ? { cache_control: toolCc } : {}),
      },
    ],
    system: [
      {
        type: "text",
        text: "System prompt",
        ...(systemCc ? { cache_control: systemCc } : {}),
      },
    ],
    messages,
  };
}

function makeCapsulePair(genId: string, segIdx = 0, text?: string) {
  const callId = `vctx_${genId}_${segIdx}`;
  const body = text ?? (segIdx === 0 ? `[${genId}: earlier turns archived]` : `[${genId}, continued]\n#obs_001`);
  return [
    {
      role: "assistant",
      content: [{ type: "tool_use", id: callId, name: "read_ref", input: { id: genId } }],
    },
    {
      role: "user",
      content: [{ type: "tool_result", tool_use_id: callId, content: body }],
    },
  ];
}

function makeSegmentedMsgs(segments: Array<{ genId: string; segIdx: number }>) {
  const messages: unknown[] = [];
  for (const s of segments) {
    messages.push(...makeCapsulePair(s.genId, s.segIdx));
    messages.push({
      role: "user",
      content: [{ type: "text", text: `user message after ${s.genId}_${s.segIdx}` }],
    });
  }
  messages.push({
    role: "user",
    content: [{ type: "text", text: "latest tail", cache_control: { type: "ephemeral", ttl: "1h" } }],
  });
  return messages;
}

describe("Anthropic 4th cache_control breakpoint for frozen VCTX capsules", () => {
  it("pins the last frozen gen_### capsule without mutating the original payload", () => {
    const payload = makeBasePayload([
      ...makeCapsulePair("gen_001"),
      ...makeCapsulePair("gen_002"),
      { role: "assistant", content: [{ type: "text", text: "hot turn" }] },
      {
        role: "user",
        content: [{ type: "text", text: "next prompt", cache_control: { type: "ephemeral", ttl: "1h" } }],
      },
    ]);
    const originalSnapshot = JSON.stringify(payload);

    const res = pinAnthropicFrozenCapsule(payload, undefined);
    assert.equal(res.pinned, true);
    assert.equal(res.nextPin?.genId, "gen_002");
    assert.equal(res.nextPin?.toolUseId, "vctx_gen_002_0");
    assert.equal(JSON.stringify(payload), originalSnapshot, "input payload must not be mutated");

    const pinnedBlock = (res.payload.messages[3] as { content: Array<Record<string, unknown>> }).content[0]!;
    assert.deepEqual(pinnedBlock.cache_control, { type: "ephemeral", ttl: "1h" });

    const earlierBlock = (res.payload.messages[1] as { content: Array<Record<string, unknown>> }).content[0]!;
    assert.equal(earlierBlock.cache_control, undefined);
  });

  it("tracks exact tool_use_id across multi-segment capsules (12x gen_001 -> gen_002_0)", () => {
    const segs1 = Array.from({ length: 12 }, (_, i) => ({ genId: "gen_001", segIdx: i }));
    const p1 = makeBasePayload(makeSegmentedMsgs(segs1));
    const r1 = pinAnthropicFrozenCapsule(p1, undefined);
    assert.equal(r1.pinned, true);
    assert.equal(r1.nextPin?.toolUseId, "vctx_gen_001_11");
    assert.equal(r1.nextPin?.absBlock, 34);

    // Append gen_002_0 (absBlock = 37, only +3 blocks ahead of vctx_gen_001_11).
    const p2 = makeBasePayload(makeSegmentedMsgs([...segs1, { genId: "gen_002", segIdx: 0 }]));
    const r2 = pinAnthropicFrozenCapsule(p2, r1.nextPin);
    assert.equal(r2.pinned, true);
    assert.equal(r2.nextPin?.toolUseId, "vctx_gen_002_0");
    assert.equal(r2.nextPin?.absBlock, 37, "must advance 34 -> 37, never snap back to gen_001_0");
  });

  it("steps smoothly through a 16-segment gen_002 without looping or over-jumping", () => {
    const p0 = makeBasePayload(makeSegmentedMsgs([{ genId: "gen_001", segIdx: 0 }]));
    const r0 = pinAnthropicFrozenCapsule(p0, undefined);
    assert.equal(r0.nextPin?.absBlock, 1);

    const segs = [
      { genId: "gen_001", segIdx: 0 },
      ...Array.from({ length: 16 }, (_, i) => ({ genId: "gen_002", segIdx: i })),
    ];
    const p = makeBasePayload(makeSegmentedMsgs(segs));

    const r1 = pinAnthropicFrozenCapsule(p, r0.nextPin);
    assert.equal(r1.nextPin?.absBlock, 19);
    assert.equal(r1.nextPin?.toolUseId, "vctx_gen_002_5");

    const r2 = pinAnthropicFrozenCapsule(p, r1.nextPin);
    assert.equal(r2.nextPin?.absBlock, 37);
    assert.equal(r2.nextPin?.toolUseId, "vctx_gen_002_11");

    const r3 = pinAnthropicFrozenCapsule(p, r2.nextPin);
    assert.equal(r3.nextPin?.absBlock, 49);
    assert.equal(r3.nextPin?.toolUseId, "vctx_gen_002_15");
  });

  it("counts string-content messages in absBlock and reseeds on sparse gaps > 18 blocks", () => {
    const messages: unknown[] = [...makeCapsulePair("gen_001", 0)];
    for (let i = 0; i < 22; i++) {
      messages.push({ role: i % 2 === 0 ? "user" : "assistant", content: `plain string msg ${i}` });
    }
    messages.push(...makeCapsulePair("gen_002", 0));
    messages.push({
      role: "user",
      content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }],
    });

    const pInit = makeBasePayload([
      ...makeCapsulePair("gen_001", 0),
      { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
    ]);
    const rInit = pinAnthropicFrozenCapsule(pInit, undefined);
    assert.equal(rInit.nextPin?.absBlock, 1);

    // Distance from gen_001 (block 1) to gen_002 (block 25) is 24 > 18 with no intermediate capsule:
    // must deliberately reseed at gen_002 (block 25) instead of stalling forever at block 1.
    const rSparse = pinAnthropicFrozenCapsule(makeBasePayload(messages), rInit.nextPin);
    assert.equal(rSparse.pinned, true);
    assert.equal(rSparse.reseeded, true);
    assert.equal(rSparse.nextPin?.genId, "gen_002");
    assert.equal(rSparse.nextPin?.absBlock, 25);
  });

  it("ignores ordinary read_ref tool_results quoting a capsule header, supports gen_1000+, and handles ID-less continuation", () => {
    const payload = makeBasePayload([
      ...makeCapsulePair("gen_1000", 0),
      {
        role: "assistant",
        content: [{ type: "tool_use", id: "toolu_01RealReadRef", name: "read_ref", input: { id: "gen_001" } }],
      },
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "toolu_01RealReadRef", content: "[gen_001: quoted by model]" }],
      },
      {
        role: "user",
        content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }],
      },
    ]);

    const res = pinAnthropicFrozenCapsule(payload, undefined);
    assert.equal(res.pinned, true);
    assert.equal(res.nextPin?.genId, "gen_1000");
    assert.equal(res.nextPin?.toolUseId, "vctx_gen_1000_0");

    // ID-less synthetic fixture with [gen_NNN, continued] text array content.
    const idless = makeBasePayload([
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            content: [{ type: "text", text: "[gen_004, continued]\n#obs_010" }],
          },
        ],
      },
      {
        role: "user",
        content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }],
      },
    ]);
    const rIdless = pinAnthropicFrozenCapsule(idless, undefined);
    assert.equal(rIdless.pinned, true);
    assert.equal(rIdless.nextPin?.genId, "gen_004");
    assert.equal(rIdless.nextPin?.toolUseId, undefined);
  });

  it("discards continuity and reseeds when earlier prefix shifts or is rewritten", () => {
    const p1 = makeBasePayload([
      ...makeCapsulePair("gen_001", 0),
      ...makeCapsulePair("gen_002", 0),
      { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
    ]);
    const r1 = pinAnthropicFrozenCapsule(p1, undefined);
    assert.equal(r1.nextPin?.toolUseId, "vctx_gen_002_0");

    // Rewrite earlier gen_001 content while keeping gen_002's id and absBlock identical.
    const pRewritten = makeBasePayload([
      ...makeCapsulePair("gen_001", 0, "[gen_001: MODIFIED PREFIX]"),
      ...makeCapsulePair("gen_002", 0),
      { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
    ]);
    const r2 = pinAnthropicFrozenCapsule(pRewritten, r1.nextPin);
    assert.equal(r2.pinned, true);
    assert.equal(r2.reseeded, true);
    assert.notEqual(r2.nextPin?.prefixHash, r1.nextPin?.prefixHash);
  });

  it("is a strict no-op when count === 0, count >= 4, or top-level automatic cache_control is set", () => {
    const baseMsgs = [
      ...makeCapsulePair("gen_001"),
      { role: "user", content: [{ type: "text", text: "tail" }] },
    ];

    const none = makeBasePayload(baseMsgs, { toolCc: null, systemCc: null });
    assert.equal(pinAnthropicFrozenCapsule(none, undefined).pinned, false);

    const autoMode = makeBasePayload(
      [
        ...makeCapsulePair("gen_001"),
        { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
      ],
      { topLevelCc: { type: "ephemeral" } },
    );
    assert.equal(pinAnthropicFrozenCapsule(autoMode, undefined).pinned, false);

    const full = makeBasePayload([
      ...makeCapsulePair("gen_001"),
      { role: "assistant", content: [{ type: "text", text: "mid", cache_control: { type: "ephemeral" } }] },
      { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
    ]);
    assert.equal(pinAnthropicFrozenCapsule(full, undefined).pinned, false);
  });

  it("preserves prefix TTL ordering when system/tools use 1h and tail uses 5m", () => {
    const payload = makeBasePayload([
      ...makeCapsulePair("gen_001"),
      { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
    ]);
    const res = pinAnthropicFrozenCapsule(payload, undefined);
    assert.equal(res.pinned, true);
    const pinnedBlock = (res.payload.messages[1] as { content: Array<Record<string, unknown>> }).content[0]!;
    assert.deepEqual(pinnedBlock.cache_control, { type: "ephemeral", ttl: "1h" });
  });

  it("copies the nearest preceding cache_control TTL across mixed tools/system/message markers", () => {
    // 1h tools + 5m system + 5m tail -> pin must copy 5m (giving 1h, 5m, 5m, 5m, not 1h, 5m, 1h, 5m).
    const mixedSystemPayload = {
      model: "claude-sonnet-5.6",
      tools: [{ name: "read", input_schema: {}, cache_control: { type: "ephemeral", ttl: "1h" } }],
      system: [{ type: "text", text: "System prompt", cache_control: { type: "ephemeral", ttl: "5m" } }],
      messages: [
        ...makeCapsulePair("gen_001"),
        { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
      ],
    };
    const res1 = pinAnthropicFrozenCapsule(mixedSystemPayload, undefined);
    assert.equal(res1.pinned, true);
    assert.deepEqual(
      (res1.payload.messages[1] as { content: Array<Record<string, unknown>> }).content[0]!.cache_control,
      { type: "ephemeral", ttl: "5m" },
    );

    // 1h tools + implicit 5m ({ type: "ephemeral" }) on an earlier message -> pin copies implicit 5m.
    const earlierMessageMarkerPayload = {
      model: "claude-sonnet-5.6",
      tools: [{ name: "read", input_schema: {}, cache_control: { type: "ephemeral", ttl: "1h" } }],
      system: [{ type: "text", text: "System prompt" }],
      messages: [
        { role: "user", content: [{ type: "text", text: "seed", cache_control: { type: "ephemeral" } }] },
        ...makeCapsulePair("gen_001"),
        { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral" } }] },
      ],
    };
    const res2 = pinAnthropicFrozenCapsule(earlierMessageMarkerPayload, undefined);
    assert.equal(res2.pinned, true);
    assert.deepEqual(
      (res2.payload.messages[2] as { content: Array<Record<string, unknown>> }).content[0]!.cache_control,
      { type: "ephemeral" },
    );

    // No preceding marker before pin, only a 1h tail marker after pin -> pin copies 1h (valid 1h, 1h).
    const tailOnly1hPayload = {
      model: "claude-sonnet-5.6",
      tools: [{ name: "read", input_schema: {} }],
      system: [{ type: "text", text: "System prompt" }],
      messages: [
        ...makeCapsulePair("gen_001"),
        { role: "user", content: [{ type: "text", text: "tail", cache_control: { type: "ephemeral", ttl: "1h" } }] },
      ],
    };
    const res3 = pinAnthropicFrozenCapsule(tailOnly1hPayload, undefined);
    assert.equal(res3.pinned, true);
    assert.deepEqual(
      (res3.payload.messages[1] as { content: Array<Record<string, unknown>> }).content[0]!.cache_control,
      { type: "ephemeral", ttl: "1h" },
    );
  });

  it("advances committed pin only on confirmed reply and resets on compaction or model change", () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vctx-pin-lifecycle-"));
    const prevRoot = process.env.VCTX_STORAGE_ROOT;
    process.env.VCTX_STORAGE_ROOT = tmpRoot;
    try {
      const handlers = new Map<string, Array<(event: unknown, ctx: unknown) => unknown>>();
      const fakePi = {
        on(name: string, fn: (event: unknown, ctx: unknown) => unknown) {
          const list = handlers.get(name) ?? [];
          list.push(fn);
          handlers.set(name, list);
        },
        registerTool() {},
        registerCommand() {},
        appendEntry() {},
        getActiveTools() {
          return ["read_ref"];
        },
      };
      registerVctx(fakePi as never);

      let activeModel = { provider: "anthropic", api: "anthropic-messages", id: "claude-sonnet-5.6" };
      const ctx = {
        cwd: tmpRoot,
        hasUI: false,
        get model() {
          return activeModel;
        },
        getSystemPrompt: () => "System",
        sessionManager: {
          getSessionId: () => "pin-lifecycle-test",
          getBranch: () => [],
          buildSessionProjection: () => ({ messages: [] }),
        },
      };

      const emit = (name: string, event: unknown) => {
        let last: unknown;
        for (const fn of handlers.get(name) ?? []) last = fn(event, ctx);
        return last;
      };

      emit("session_start", {});

      const p0 = makeBasePayload(makeSegmentedMsgs([{ genId: "gen_001", segIdx: 0 }]));
      emit("before_provider_request", { payload: p0 });
      emit("message_end", {
        message: { role: "assistant", stopReason: "stop", usage: { input: 100, cacheRead: 1000, cacheWrite: 500, output: 10 } },
      });

      const segs = [
        { genId: "gen_001", segIdx: 0 },
        ...Array.from({ length: 16 }, (_, i) => ({ genId: "gen_002", segIdx: i })),
      ];
      const pBig = makeBasePayload(makeSegmentedMsgs(segs));

      // Attempt 1 steps to gen_002_5 (absBlock/msg 19), then fails/aborts -> must NOT advance committed pin.
      const out1 = emit("before_provider_request", { payload: pBig }) as { messages: Array<{ content: Array<Record<string, unknown>> }> };
      assert.ok(out1.messages[19]!.content[0]!.cache_control, "first attempt should pin block 19 (msg 19)");
      emit("message_end", { message: { role: "assistant", stopReason: "aborted", usage: { input: 0, cacheRead: 0, cacheWrite: 0, output: 0 } } });

      // Rebuilt retry must STILL pick block 19 (msg 19), not leap to block 37!
      const outRetry = emit("before_provider_request", { payload: pBig }) as { messages: Array<{ content: Array<Record<string, unknown>> }> };
      assert.ok(outRetry.messages[19]!.content[0]!.cache_control, "retry must stay anchored at block 19");

      // Confirmed reply commits block 19; next request advances to block 37 (msg 37).
      emit("message_end", {
        message: { role: "assistant", stopReason: "stop", usage: { input: 50, cacheRead: 2000, cacheWrite: 200, output: 10 } },
      });
      const out2 = emit("before_provider_request", { payload: pBig }) as { messages: Array<{ content: Array<Record<string, unknown>> }> };
      assert.ok(out2.messages[37]!.content[0]!.cache_control, "confirmed reply should advance to block 37 (msg 37)");

      // Completed native compaction clears pin -> next request pins latest (msg 49, block 49).
      emit("session_compact", {});
      const outAfterCompact = emit("before_provider_request", { payload: pBig }) as { messages: Array<{ content: Array<Record<string, unknown>> }> };
      assert.ok(outAfterCompact.messages[49]!.content[0]!.cache_control, "compaction must reset pin to latest");

      // Re-anchor at block 1 on model A, then switch to model B -> must start fresh at latest (block 49), not step to 19.
      emit("session_compact", {});
      emit("before_provider_request", { payload: p0 });
      emit("message_end", {
        message: { role: "assistant", stopReason: "stop", usage: { input: 50, cacheRead: 2000, cacheWrite: 200, output: 10 } },
      });
      activeModel = { provider: "anthropic", api: "anthropic-messages", id: "claude-opus-5.6" };
      emit("model_select", {});
      const outNewModel = emit("before_provider_request", { payload: pBig }) as { messages: Array<{ content: Array<Record<string, unknown>> }> };
      assert.ok(outNewModel.messages[49]!.content[0]!.cache_control, "model switch must start fresh at latest (block 49)");
    } finally {
      if (prevRoot === undefined) delete process.env.VCTX_STORAGE_ROOT;
      else process.env.VCTX_STORAGE_ROOT = prevRoot;
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it("respects VCTX_ANTHROPIC_PIN_CAPSULES opt-out values", () => {
    assert.equal(isAnthropicCapsulePinEnabled({}), true);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "true" }), true);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "0" }), false);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "false" }), false);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "OFF" }), false);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "no" }), false);
  });
});
