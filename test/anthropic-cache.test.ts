import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  isAnthropicCapsulePinEnabled,
  pinAnthropicFrozenCapsule,
  type AnthropicCacheControl,
} from "../packages/runtime/anthropic-cache.ts";

function makeAnthropicPayload(
  messages: Array<Record<string, unknown>>,
  opts: {
    ttl?: string;
    existingCount?: number;
  } = {},
) {
  const cc: AnthropicCacheControl = opts.ttl
    ? { type: "ephemeral", ttl: opts.ttl }
    : { type: "ephemeral" };
  const existing = opts.existingCount ?? 3;

  const tools = existing >= 1 ? [{ name: "read", cache_control: { ...cc } }] : [{ name: "read" }];
  const system = existing >= 2 ? [{ type: "text", text: "sys", cache_control: { ...cc } }] : [{ type: "text", text: "sys" }];

  const clonedMsgs = messages.map((m, idx) => {
    const content = Array.isArray(m.content) ? m.content.map((b: Record<string, unknown>) => ({ ...b })) : m.content;
    if (idx === messages.length - 1 && existing >= 3 && Array.isArray(content) && content.length > 0) {
      content[content.length - 1] = { ...content[content.length - 1], cache_control: { ...cc } };
    }
    return { ...m, content };
  });

  if (existing >= 4 && clonedMsgs.length >= 2 && Array.isArray(clonedMsgs[0]!.content)) {
    const firstContent = clonedMsgs[0]!.content as Array<Record<string, unknown>>;
    firstContent[0] = { ...firstContent[0], cache_control: { ...cc } };
  }

  return { tools, system, messages: clonedMsgs };
}

function capsuleMsg(genId: string, seg = 0, useTextOnly = false) {
  return {
    role: "user",
    content: [
      {
        type: "tool_result",
        tool_use_id: useTextOnly ? `custom_${genId}` : `vctx_${genId}_${seg}`,
        content: `[${genId}: earlier turns, archived.]`,
      },
    ],
  };
}

describe("pinAnthropicFrozenCapsule", () => {
  it("pins the 4th breakpoint onto the last frozen gen_### capsule without mutating input", () => {
    const payload = makeAnthropicPayload(
      [
        { role: "user", content: [{ type: "text", text: "start" }] },
        { role: "assistant", content: [{ type: "tool_use", id: "vctx_gen_001_0", name: "read_ref" }] },
        capsuleMsg("gen_001"),
        { role: "assistant", content: [{ type: "tool_use", id: "vctx_gen_002_0", name: "read_ref" }] },
        capsuleMsg("gen_002"),
        { role: "assistant", content: [{ type: "text", text: "working" }] },
        { role: "user", content: [{ type: "text", text: "next" }] },
      ],
      { ttl: "1h" },
    );
    const snapshot = JSON.stringify(payload);

    const res = pinAnthropicFrozenCapsule(payload, undefined);
    assert.equal(res.pinned, true);
    assert.deepEqual(res.nextPin, { genId: "gen_002", absBlock: 4 });
    assert.equal(JSON.stringify(payload), snapshot, "input payload must not be mutated");

    const pinnedBlock = (res.payload.messages[4]!.content as Array<Record<string, unknown>>)[0]!;
    assert.deepEqual(pinnedBlock.cache_control, { type: "ephemeral", ttl: "1h" });
  });

  it("no-ops when cacheRetention is none (0 markers) or all 4 breakpoints are already used", () => {
    const baseMsgs = [
      { role: "user", content: [{ type: "text", text: "start" }] },
      capsuleMsg("gen_001"),
      { role: "user", content: [{ type: "text", text: "tail" }] },
    ];

    const noCache = makeAnthropicPayload(baseMsgs, { existingCount: 0 });
    const resNone = pinAnthropicFrozenCapsule(noCache, undefined);
    assert.equal(resNone.pinned, false);
    assert.equal(resNone.payload, noCache);

    const fullFour = makeAnthropicPayload(baseMsgs, { existingCount: 4 });
    const resFour = pinAnthropicFrozenCapsule(fullFour, undefined);
    assert.equal(resFour.pinned, false);
    assert.equal(resFour.payload, fullFour);
  });

  it("never places a second marker on messages[last] and falls back to [gen_###:] text match", () => {
    const onlyTail = makeAnthropicPayload([
      { role: "user", content: [{ type: "text", text: "start" }] },
      capsuleMsg("gen_001"),
    ]);
    assert.equal(pinAnthropicFrozenCapsule(onlyTail, undefined).pinned, false);

    const textOnly = makeAnthropicPayload([
      { role: "user", content: [{ type: "text", text: "start" }] },
      capsuleMsg("gen_003", 0, true),
      { role: "user", content: [{ type: "text", text: "tail" }] },
    ]);
    const resText = pinAnthropicFrozenCapsule(textOnly, undefined);
    assert.equal(resText.pinned, true);
    assert.equal(resText.nextPin?.genId, "gen_003");
  });

  it("steps forward by at most 18 blocks to stay within Anthropic's 20-block lookback window", () => {
    const msgs: Array<Record<string, unknown>> = [
      { role: "user", content: [{ type: "text", text: "start" }] },
      capsuleMsg("gen_001"), // absBlock 1
    ];
    for (let i = 0; i < 10; i++) {
      msgs.push({ role: "assistant", content: [{ type: "text", text: `mid ${i}` }] });
    }
    msgs.push(capsuleMsg("gen_002")); // absBlock 12 (delta 11 <= 18)
    for (let i = 0; i < 12; i++) {
      msgs.push({ role: "assistant", content: [{ type: "text", text: `late ${i}` }] });
    }
    msgs.push(capsuleMsg("gen_003")); // absBlock 25 (delta 24 > 18 from gen_001)
    msgs.push({ role: "user", content: [{ type: "text", text: "tail" }] });

    const payload = makeAnthropicPayload(msgs);
    const step1 = pinAnthropicFrozenCapsule(payload, { genId: "gen_001", absBlock: 1 });
    assert.equal(step1.pinned, true);
    assert.equal(step1.nextPin?.genId, "gen_002", "should step to gen_002 within <= 18 blocks first");

    const step2 = pinAnthropicFrozenCapsule(payload, step1.nextPin);
    assert.equal(step2.pinned, true);
    assert.equal(step2.nextPin?.genId, "gen_003", "next turn advances to gen_003 within <= 18 blocks");
  });

  it("respects VCTX_ANTHROPIC_PIN_CAPSULES opt-out env var", () => {
    assert.equal(isAnthropicCapsulePinEnabled({}), true);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "true" }), true);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "false" }), false);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "0" }), false);
    assert.equal(isAnthropicCapsulePinEnabled({ VCTX_ANTHROPIC_PIN_CAPSULES: "off" }), false);
  });
});
