import { lstatSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import {
  CheckpointLog,
  computeAdaptiveMinBatchTokens,
  computeFrozenPrefixTokens,
  DEFAULT_ENGINE_SETTINGS,
  detectGateMode,
  estimateMessageTokens,
  estimateTextTokens,
  GenerationalEngine,
  providerPromptTokens,
  ProviderUsageMeter,
  sanitizeSessionId,
  VirtualContextEngine,
  VirtualContextStore,
  type AnyCheckpoint,
  type CallDescriber,
  type ContextEngine,
  type EngineConfigInput,
  type FlushRecomputeExpectation,
  type GateDecisionReason,
  type RuntimeContextInfo,
  type VctxMessageLike,
} from "../core/index.ts";
import {
  isAnthropicCapsulePinEnabled,
  pinAnthropicFrozenCapsule,
  type AnthropicCapsulePin,
} from "./anthropic-cache.ts";
import { foldNotice, statusDetails, statusLine } from "./presentation.ts";
import { projectCompactionPreparation, type CompactionPreparationLike } from "./compaction.ts";
import {
  DEFAULT_CONTEXT_WINDOW,
  buildConfig,
  capContextWindow,
  deriveModelCachePricing,
  expandPath,
  parseEnvBoolean,
  parseEnvNumber,
} from "./settings.ts";

const CHECKPOINT_ENTRY_TYPE = "vctx-checkpoint";
const STATUS_KEY = "vctx";
const DEFAULT_COMPACTION_RESERVE_TOKENS = 16_384;
const DEFAULT_RETENTION_DAYS = 7;
const MS_PER_DAY = 86_400_000;

const ReadRefParams = Type.Object({
  id: Type.String({
    description:
      'Reference ID to retrieve (e.g. "obs_001") or "manifest" for the L2 session event ledger.',
  }),
  startLine: Type.Optional(
    Type.Integer({
      minimum: 1,
      description: "Optional 1-indexed inclusive starting line number.",
    }),
  ),
  endLine: Type.Optional(
    Type.Integer({
      minimum: 1,
      description: "Optional 1-indexed inclusive ending line number.",
    }),
  ),
  startByteOffset: Type.Optional(
    Type.Integer({
      minimum: 0,
      description:
        "Optional byte offset into the startLine line, for resuming a long line truncated by the byte cap.",
    }),
  ),
});

function defaultAgentDir(cwd: string): string {
  const raw = process.env.PI_CODING_AGENT_DIR?.trim();
  return raw ? expandPath(raw, cwd) : path.join(os.homedir(), ".pi", "agent");
}

function isRealDir(dirPath: string): boolean {
  try {
    const st = lstatSync(dirPath);
    return !st.isSymbolicLink() && st.isDirectory();
  } catch {
    return false;
  }
}

function resolveStorageRoot(sessionId: string, cwd: string, storageRoot?: string): string {
  const envRoot = process.env.VCTX_STORAGE_ROOT?.trim();
  if (envRoot) return expandPath(envRoot, cwd);
  if (storageRoot) return storageRoot;

  const defaultRoot = path.join(defaultAgentDir(cwd), "vctx");
  const sanitized = sanitizeSessionId(sessionId);
  const piDir = path.join(cwd, ".pi");
  const legacyRoot = path.join(piDir, "vctx");
  if (
    !isRealDir(path.join(defaultRoot, sanitized)) &&
    isRealDir(piDir) &&
    isRealDir(legacyRoot) &&
    isRealDir(path.join(legacyRoot, sanitized))
  ) {
    return legacyRoot;
  }
  return defaultRoot;
}

interface OmpRuntime {
  storageRoot: string;
  thresholdTokens?: number;
  thresholdCompaction: boolean;
  describeCall?: CallDescriber;
}

function resolveEffectiveContextWindow(pi: ExtensionAPI, ctx: ExtensionContext, omp?: OmpRuntime): number {
  const model = ctx.model;
  const rawWindow = model?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;

  let reserveTokens = DEFAULT_COMPACTION_RESERVE_TOKENS;
  if (omp) {
    // OMP's resolved threshold includes provider caps, model overrides and the reserve.
    if (omp.thresholdTokens !== undefined) reserveTokens = Math.max(0, rawWindow - omp.thresholdTokens);
  } else {
    try {
      const compaction = pi.getSettings().compaction;
      const modelKey = model ? `${model.provider}/${model.id}` : undefined;
      const overrideReserve = modelKey ? compaction?.modelOverrides?.[modelKey]?.reserveTokens : undefined;
      const configuredReserve = overrideReserve ?? compaction?.reserveTokens;
      if (typeof configuredReserve === "number" && Number.isFinite(configuredReserve) && configuredReserve >= 0) {
        reserveTokens = configuredReserve;
      }
    } catch {
      // Fallback to default reserveTokens if settings are unavailable before runner bind.
    }
  }

  return capContextWindow(Math.max(8_192, rawWindow - reserveTokens));
}

function systemPromptTokens(prompt: string | string[], charsPerToken: number): number {
  // OMP supplies prompt sections; Pi supplies a single string.
  if (typeof prompt === "string") return estimateTextTokens(prompt, charsPerToken);
  let tokens = 0;
  for (const part of prompt) tokens += estimateTextTokens(part, charsPerToken);
  return tokens;
}

function modelInfo(model: ExtensionContext["model"]) {
  const cost = model?.cost;
  return {
    provider: model?.provider,
    baseUrl: model?.baseUrl,
    hasModelCost: (cost?.input ?? 0) > 0 || (cost?.cacheRead ?? 0) > 0,
  };
}

function buildRuntimeInfo(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  charsPerToken = 4,
  omp?: OmpRuntime,
  flushPrefixMissRatio = 0,
): RuntimeContextInfo {
  const model = ctx.model;
  const pricing = deriveModelCachePricing(ctx.model?.cost);
  const effectiveContextWindow = resolveEffectiveContextWindow(pi, ctx, omp);
  const hasExplicitMinBatch =
    process.env.VCTX_MIN_BATCH_TOKENS !== undefined &&
    process.env.VCTX_MIN_BATCH_TOKENS.trim().length > 0;

  return {
    contextWindow: effectiveContextWindow,
    ...modelInfo(model),
    modelId: model?.id,
    systemPromptTokens: systemPromptTokens(ctx.getSystemPrompt(), charsPerToken),
    cachePriceRatio: pricing.cachePriceRatio,
    cacheWriteMultiplier: pricing.cacheWriteMultiplier,
    minBatchTokens: hasExplicitMinBatch
      ? undefined
      : computeAdaptiveMinBatchTokens(effectiveContextWindow, DEFAULT_ENGINE_SETTINGS.minBatchTokens),
    charsPerToken,
    flushPrefixMissRatio,
  };
}

function estimatePromptTokens(
  messages: readonly VctxMessageLike[], systemTokens: number, charsPerToken: number, useReportedOutput = false,
): number {
  let total = systemTokens;
  for (const message of messages) {
    if (message.role === "system") continue;
    // Match the capsule gate for history estimates, but calibrate text density from visible content only.
    const output = useReportedOutput && message.role === "assistant"
      ? (message as { usage?: { output?: number } }).usage?.output : undefined;
    total += output || estimateMessageTokens(message, charsPerToken);
  }
  return total;
}

function lastPiCompaction(ctx: ExtensionContext) {
  const branch = ctx.sessionManager.getBranch();
  for (let i = branch.length - 1; i >= 0; i--) {
    const entry = branch[i]!;
    if (entry.type !== "compaction") continue;
    const details = entry.details;
    const source = entry.fromHook && details && typeof details === "object" && "compactor" in details && details.compactor === "pi-tuck"
      ? "pi-tuck" : entry.fromHook ? "Extension" : "Pi";
    return { source, tokensBefore: entry.tokensBefore };
  }
}

export {
  isAnthropicCapsulePinEnabled,
  pinAnthropicFrozenCapsule,
  type AnthropicCacheControl,
  type AnthropicCapsulePin,
  type PinAnthropicCapsuleResult,
} from "./anthropic-cache.ts";

export function formatFlushReason(reason: GateDecisionReason): string {
  switch (reason) {
    case "break_even":
      return "break-even";
    case "hard_ceiling":
      return "safety ceiling";
    case "local_high_water":
      return "local high-water";
    default:
      return reason.replace(/_/g, " ");
  }
}

export function formatAutoFlushNotification(
  foldedInBatch: number,
  reclaimedTokens: number,
  reason: GateDecisionReason,
): string {
  const itemLabel = foldedInBatch === 1 ? "tool result" : "tool results";
  return `⚡ VCTX folded ${foldedInBatch} ${itemLabel} (~${reclaimedTokens.toLocaleString()} tokens reclaimed, ${formatFlushReason(reason)})`;
}

export function registerVctx(pi: ExtensionAPI, omp?: OmpRuntime, describeCall?: CallDescriber) {
  let engine: ContextEngine | undefined;
  let checkpointLog = new CheckpointLog();
  let meter: ProviderUsageMeter | undefined;
  let pendingFlushForMeter = false;
  let calibrationEpoch = 0;
  let activeModelKey = "";
  let pendingFlushExpectation: (FlushRecomputeExpectation & { epoch: number }) | undefined;
  let committedAnthropicPin: { modelKey: string; pin: AnthropicCapsulePin } | undefined;
  let pendingAnthropicPin: { modelKey: string; pin: AnthropicCapsulePin } | undefined;
  let observedCharsPerToken = 4;
  let lastProjectedEquivChars = 0;
  let lastProjectedPromptTokens = 0;

  const modelKeyOf = (model: ExtensionContext["model"]): string => {
    if (!model) return "";
    const baseUrl = (model as { baseUrl?: string }).baseUrl ?? "";
    return `${model.provider ?? ""}:${model.api ?? ""}:${model.id ?? ""}:${baseUrl}`;
  };
  const resetAnthropicPin = (): void => {
    committedAnthropicPin = undefined;
    pendingAnthropicPin = undefined;
  };
  const resetCalibrationEpoch = (ctx?: ExtensionContext): void => {
    calibrationEpoch += 1;
    pendingFlushForMeter = false;
    pendingFlushExpectation = undefined;
    observedCharsPerToken = 4;
    lastProjectedEquivChars = 0;
    lastProjectedPromptTokens = 0;
    meter?.resetFlushPrefixCalibration();
    if (ctx) activeModelKey = modelKeyOf(ctx.model);
  };

  const runtimeFor = (ctx: ExtensionContext) =>
    buildRuntimeInfo(pi, ctx, observedCharsPerToken, omp, meter?.getFlushPrefixMissRatio() ?? 0);
  const sessionMessages = (ctx: ExtensionContext): readonly VctxMessageLike[] => {
    if (!omp) return ctx.sessionManager.buildSessionProjection().messages;
    const manager = ctx.sessionManager as unknown as {
      buildSessionContext(): { messages: VctxMessageLike[] };
    };
    return manager.buildSessionContext().messages;
  };

  const createEngine = (config: EngineConfigInput): ContextEngine =>
    process.env.VCTX_ENGINE?.trim() === "legacy"
      ? new VirtualContextEngine(config)
      : new GenerationalEngine(config, describeCall ?? omp?.describeCall);

  const saveCheckpoint = (checkpoint: AnyCheckpoint | undefined): void => {
    if (!checkpoint) return;
    if (checkpoint.version === 2) {
      // The capsule engine already saves only its newest generation.
      pi.appendEntry(CHECKPOINT_ENTRY_TYPE, checkpoint);
      return;
    }
    checkpointLog.save(checkpoint, (entry) => pi.appendEntry(CHECKPOINT_ENTRY_TYPE, entry));
  };

  const canReadRef = (): boolean => {
    if (omp) return true; // OMP registers read_ref as an essential tool.
    const tools = pi.getActiveTools?.();
    return Array.isArray(tools) && tools.includes("read_ref");
  };

  let displayedReadRef: boolean | undefined;
  const updateStatusBar = (ctx: ExtensionContext, readable = canReadRef()): void => {
    if (!ctx.hasUI || !engine || !meter) return;
    displayedReadRef = readable;
    const mode = detectGateMode(modelInfo(ctx.model), engine.config.mode);
    ctx.ui.setStatus(STATUS_KEY, readable
      ? statusLine(engine.getStats(), meter.getStats(), mode, process.stdout.columns)
      : "◇ VCTX · Paused: read_ref inactive");
  };

  // Pi can change its tool loadout without restarting the session. Never override it.
  const checkReadRef = (ctx: ExtensionContext): boolean => {
    const readable = canReadRef();
    if (ctx.hasUI && readable !== displayedReadRef) updateStatusBar(ctx, readable);
    return readable;
  };

  const rehydrateFromSession = (ctx: ExtensionContext, pruneOldSessions = false): ContextEngine => {
    const sessionId = ctx.sessionManager.getSessionId() || "default";
    const config = buildConfig(sessionId, resolveStorageRoot(sessionId, ctx.cwd, omp?.storageRoot));
    if (pruneOldSessions) {
      const retentionDays = parseEnvNumber("VCTX_RETENTION_DAYS", DEFAULT_RETENTION_DAYS, 0);
      if (retentionDays > 0) {
        try {
          VirtualContextStore.pruneExpiredSessions(
            config.storageRoot,
            retentionDays * MS_PER_DAY,
            sessionId,
          );
        } catch {
          // Never abort session startup on cleanup errors.
        }
      }
    }
    engine = createEngine(config);
    meter = new ProviderUsageMeter({
      metricsPath: engine.store.metricsPath,
      safeRoot: engine.store.storageRoot,
    });
    resetCalibrationEpoch(ctx);
    resetAnthropicPin();

    const checkpoints: unknown[] = [];
    for (const entry of ctx.sessionManager.getBranch()) {
      if (entry.type === "custom" && entry.customType === CHECKPOINT_ENTRY_TYPE) {
        checkpoints.push(entry.data);
      } else if (entry.type === "message" && entry.message.role === "assistant" && entry.message.usage) {
        // Rebuild branch totals without appending duplicate rows on resume.
        meter.restoreUsage(entry.message.usage);
      }
    }
    checkpointLog = new CheckpointLog();
    if (engine instanceof GenerationalEngine) {
      engine.restoreFromCheckpoints(checkpoints);
    } else {
      const { checkpoint, damaged } = checkpointLog.restore(checkpoints, sessionId);
      engine.restoreFromCheckpoints(checkpoint ? [checkpoint] : []);
      if (damaged && ctx.hasUI) {
        ctx.ui.notify(
          "VCTX: a saved checkpoint is missing or unreadable. Restored the rest; the next checkpoint saves the full state.",
          "warning",
        );
      }
    }
    updateStatusBar(ctx);
    return engine;
  };

  const ensureEngine = (ctx: ExtensionContext): ContextEngine => {
    const sessionId = ctx.sessionManager.getSessionId() || "default";
    return engine?.config.sessionId === sessionId ? engine : rehydrateFromSession(ctx);
  };

  // Preview the *current branch* with the real gate. No refs, checkpoints or usage samples.
  const inspectPi = (ctx: ExtensionContext, active: ContextEngine, runtime: RuntimeContextInfo) => {
    const messages = sessionMessages(ctx);
    const preview = active.projectMessages(messages, { ...runtime, allowFlush: false });
    const historyTokens = preview.didModify
      ? estimatePromptTokens(messages, runtime.systemPromptTokens ?? 0, observedCharsPerToken, active instanceof GenerationalEngine)
      : preview.gateDecision.totalTokens;
    return {
      readRefActive: checkReadRef(ctx),
      gate: preview.gateDecision,
      historyTokens,
      usage: ctx.getContextUsage?.()?.tokens,
      intercept: parseEnvBoolean("VCTX_INTERCEPT_COMPACT", true),
      lastCut: lastPiCompaction(ctx),
    };
  };

  pi.on("session_start", (_event, ctx) => {
    rehydrateFromSession(ctx, true);
  });

  pi.on("session_tree", (_event, ctx) => {
    rehydrateFromSession(ctx, false);
  });

  pi.on("session_compact", (_event, ctx) => {
    resetCalibrationEpoch(ctx);
    resetAnthropicPin();
  });

  pi.on("model_select", (_event, ctx) => {
    const nextKey = modelKeyOf(ctx.model);
    if (committedAnthropicPin && committedAnthropicPin.modelKey !== nextKey) {
      committedAnthropicPin = undefined;
    }
    if (pendingAnthropicPin && pendingAnthropicPin.modelKey !== nextKey) {
      pendingAnthropicPin = undefined;
    }
    if (nextKey !== activeModelKey) {
      resetCalibrationEpoch(ctx);
    }
    updateStatusBar(ctx);
  });

  pi.on("tool_result", (event, ctx) => {
    const active = ensureEngine(ctx);
    const result = active.recordAndWrapToolResult({
      toolCallId: event.toolCallId,
      toolName: event.toolName,
      input: event.input,
      content: event.content,
      isError: event.isError,
      parentToolCallId: event.parentToolCallId,
    });

    if (result.detectedFault) {
      saveCheckpoint(active.exportCheckpoint());
      updateStatusBar(ctx);
    }

    if (result.didWrapHsa && result.wrappedContent) {
      return { content: result.wrappedContent };
    }
  });

  const project = <T extends VctxMessageLike>(event: { messages: T[] }, ctx: ExtensionContext) => {
    const active = ensureEngine(ctx);
    const readRefActive = checkReadRef(ctx);
    if (!readRefActive && active.getStats().flushCount === 0) {
      lastProjectedEquivChars = 0;
      return undefined;
    }
    const runtime = runtimeFor(ctx);
    const projected = active.projectMessages(event.messages, {
      ...runtime,
      allowFlush: readRefActive,
    });

    // Calibrate charsPerToken from the exact message+system estimator used by the gate,
    // never from JSON-serialized provider wire payloads.
    lastProjectedEquivChars = estimatePromptTokens(
      projected.messages, systemPromptTokens(ctx.getSystemPrompt(), 4), 4,
    ) * 4;
    lastProjectedPromptTokens = Math.round(lastProjectedEquivChars / observedCharsPerToken);

    if (projected.didFlush && projected.checkpoint) {
      pendingFlushForMeter = true;
      const decision = projected.gateDecision;
      const sysTokens = runtime.systemPromptTokens ?? 0;
      // Scope flush recompute calibration to GenerationalEngine in API mode, where suffixTokensS
      // is the exact post-fold rewritten tail and frozenPrefixTokens is the unchanged pre-fold prefix.
      if (
        active instanceof GenerationalEngine &&
        detectGateMode(runtime, active.config.mode) === "api"
      ) {
        pendingFlushExpectation = {
          epoch: calibrationEpoch,
          frozenPrefixTokens: computeFrozenPrefixTokens(
            decision.totalTokens,
            sysTokens,
            decision.coldTokensB,
            decision.suffixTokensS,
          ),
          expectedTailTokens: decision.suffixTokensS,
          systemPromptTokens: sysTokens,
          wasWarmBeforeFlush: meter?.isWarmInEpoch() ?? false,
        };
      } else {
        pendingFlushExpectation = undefined;
      }
      saveCheckpoint(projected.checkpoint);
      updateStatusBar(ctx);
      if (ctx.hasUI) {
        ctx.ui.notify(foldNotice(projected.foldedInBatch, projected.reclaimedTokens), "info");
      }
    }

    if (!projected.didModify) {
      return undefined;
    }
    return { messages: projected.messages };
  };

  // Pi's plain context hook omits mid-conversation system messages. OMP only emits context.
  if (omp) pi.on("context", project);
  else pi.on("context_with_system", project);

  pi.on("before_provider_request", (event, ctx) => {
    if (ctx.model?.api !== "anthropic-messages" || !isAnthropicCapsulePinEnabled()) {
      pendingAnthropicPin = undefined;
      return;
    }
    const mk = modelKeyOf(ctx.model);
    const basePin = committedAnthropicPin?.modelKey === mk ? committedAnthropicPin.pin : undefined;
    const res = pinAnthropicFrozenCapsule(event.payload, basePin);
    pendingAnthropicPin = res.pinned && res.nextPin ? { modelKey: mk, pin: res.nextPin } : undefined;
    if (res.pinned) return res.payload;
  });

  pi.on("message_end", (event, ctx) => {
    const msg = event.message;
    if (msg.role !== "assistant") return;
    const stopReason = (msg as { stopReason?: string }).stopReason;
    const isFailedAttempt = stopReason === "error" || stopReason === "aborted";
    if (isFailedAttempt) {
      pendingAnthropicPin = undefined;
      pendingFlushExpectation = undefined;
    }
    if (!msg.usage) return;
    const actualInputTokens = providerPromptTokens(msg.usage);
    // An aborted attempt with no usage must not consume the pending flush or advance pin state.
    if (!(actualInputTokens > 0)) {
      pendingAnthropicPin = undefined;
      return;
    }
    const active = ensureEngine(ctx);
    if (!isFailedAttempt && pendingAnthropicPin) {
      const mk = modelKeyOf(ctx.model);
      if (!mk || pendingAnthropicPin.modelKey === mk) {
        committedAnthropicPin = pendingAnthropicPin;
      }
      pendingAnthropicPin = undefined;
    }
    const stats = active.getStats();
    const wasFlushTurn = pendingFlushForMeter;
    if (
      !isFailedAttempt &&
      wasFlushTurn &&
      pendingFlushExpectation &&
      pendingFlushExpectation.epoch === calibrationEpoch
    ) {
      meter!.observeFlushRecompute(msg.usage, pendingFlushExpectation);
    }
    try {
      meter!.recordUsage(msg.usage, {
        didFlush: wasFlushTurn,
        flushCount: stats.flushCount,
        faultCount: stats.faultCount,
        pinnedCount: stats.pinnedCount,
        foldedCount: stats.foldedCount,
      });
    } catch {
      // Metrics persistence must not interrupt a response or calibration.
    }
    if (!isFailedAttempt && !wasFlushTurn) {
      meter!.recordLiveTurn(msg.usage, lastProjectedPromptTokens);
    }
    pendingFlushForMeter = false;
    pendingFlushExpectation = undefined;
    updateStatusBar(ctx);

    if (lastProjectedEquivChars >= 4_000 && actualInputTokens >= 1_000) {
      const sampleRatio = Math.max(
        2.0,
        Math.min(5.5, lastProjectedEquivChars / actualInputTokens),
      );
      // Smooth update so tokenizer density adapts to the active model & repo without jitter.
      observedCharsPerToken = observedCharsPerToken * 0.4 + sampleRatio * 0.6;
    }
  });

  pi.on("session_before_compact", (event, ctx) => {
    const handoff = () => {
      if (omp) return undefined;
      const active = ensureEngine(ctx);
      if (active.getStats().flushCount === 0) return undefined;
      const preparation = (event as { preparation?: CompactionPreparationLike }).preparation;
      projectCompactionPreparation(preparation, active, runtimeFor(ctx));
      return undefined;
    };

    if (!parseEnvBoolean("VCTX_INTERCEPT_COMPACT", true)) {
      return handoff();
    }
    // Never block manual requests, overflow recovery, or a host without retrieval.
    if (omp ? !omp.thresholdCompaction : event.reason !== "threshold" || event.willRetry) {
      return handoff();
    }
    const active = ensureEngine(ctx);
    if (!checkReadRef(ctx)) return handoff();
    const runtimeInfo = runtimeFor(ctx);
    const messages = sessionMessages(ctx);

    // A previous batch can outlive its turns after native or extension compaction.
    // Only a projection still applied to this branch can justify cancelling without a new fold.
    if (active.getStats().flushCount > 0) {
      const current = active.projectMessages(messages, { ...runtimeInfo, allowFlush: false });
      if (current.didModify && current.gateDecision.totalTokens < runtimeInfo.contextWindow * 0.92) {
        return { cancel: true };
      }
    }

    const estimate = active.canEmergencyFold(messages, runtimeInfo);

    // Case C: Not enough eligible cold tokens for a meaningful batch -> fall back to Pi compaction
    // instead of thrashing 1 file per turn.
    if (!estimate.canFold) {
      if (ctx.hasUI) {
        ctx.ui.notify(
          `VCTX can free ~${Math.round(estimate.reclaimableTokens).toLocaleString()} tokens; leaving compaction to the host.`,
          "info",
        );
      }
      return handoff();
    }

    // Case B: One atomic batch fold frees real headroom below the ceiling.
    const folded = active.forceBatchFold(messages, runtimeInfo);
    if (!folded.didFlush || !folded.checkpoint) {
      return handoff();
    }

    pendingFlushForMeter = true;
    pendingFlushExpectation = undefined;
    saveCheckpoint(folded.checkpoint);
    updateStatusBar(ctx);

    if (ctx.hasUI) {
      ctx.ui.notify(foldNotice(folded.foldedCount, folded.reclaimedTokens), "info");
    }

    return { cancel: true };
  });

  pi.registerTool({
    name: "read_ref",
    ...(omp ? { loadMode: "essential" } : { exposure: "model-only" as const }),
    label: "Read Ref",
    description:
      'Retrieve archived tool output ("obs_001"), a capsule ("gen_001"), or the session ledger ("manifest").',
    promptSnippet:
      'Retrieve paged-out tool outputs by ref ID (e.g. "obs_001") or inspect the L2 manifest with "manifest".',
    parameters: ReadRefParams,
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
    },
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const active = ensureEngine(ctx);
      const paged = active.pageInAndPin(
        params.id,
        params.startLine,
        params.endLine,
        params.startByteOffset,
      );

      if (paged.checkpoint) {
        saveCheckpoint(paged.checkpoint);
        updateStatusBar(ctx);
      }

      return {
        content: [{ type: "text", text: paged.text }],
        details: {
          refId: paged.refId,
          found: paged.found,
          isManifest: paged.isManifest,
          pinned: paged.pinned,
          faultRecorded: paged.faultRecorded,
          artifactKey: paged.artifactKey,
          truncated: paged.truncated,
          nextStartLine: paged.nextStartLine,
          nextByteOffset: paged.nextByteOffset,
        },
        isError: !paged.found,
      };
    },
  });

  pi.registerCommand("vctx", {
    description: "Inspect VCTX status, view the manifest or fold cold outputs",
    getArgumentCompletions: (prefix) => {
      const subcommands = ["status", "manifest", "flush"];
      if (engine instanceof VirtualContextEngine) subcommands.push("pins", "unpin");
      return subcommands
        .filter((cmd) => cmd.startsWith(prefix.trim().toLowerCase()))
        .map((cmd) => ({ value: cmd, label: cmd }));
    },
    handler: async (args, ctx) => {
      const active = ensureEngine(ctx);
      const trimmed = args.trim();
      const [subcommand = "status", ...rest] = trimmed.split(/\s+/);
      const arg = rest.join(" ").trim();

      const command = subcommand.toLowerCase();
      const legacy = active instanceof VirtualContextEngine;
      if (!legacy && (command === "pins" || command === "unpin")) {
        ctx.ui.notify("VCTX capsules do not use pins. Use /vctx manifest to inspect archived outputs.", "info");
        return;
      }
      switch (command) {
        case "":
        case "status": {
          const runtime = runtimeFor(ctx);
          const theme = ctx.hasUI && process.stdout.isTTY ? ctx.ui.theme : undefined;
          const message = statusDetails({
            stats: active.getStats(),
            meter: meter?.getStats(),
            mode: detectGateMode(runtime, active.config.mode),
            window: runtime.contextWindow,
            minBatch: runtime.minBatchTokens ?? active.config.minBatchTokens,
            readRatio: runtime.cachePriceRatio ?? active.config.cachePriceRatio,
            writeRatio: runtime.cacheWriteMultiplier ?? 1,
            priceSource: deriveModelCachePricing(ctx.model?.cost).source,
            legacy,
            pi: omp ? undefined : inspectPi(ctx, active, runtime),
          }, process.stdout.columns, theme && ((color, text) => theme.fg(color, text)));
          ctx.ui.notify(message, "info");
          return;
        }
        case "manifest": {
          ctx.ui.notify(active.getManifestText(), "info");
          return;
        }
        case "flush": {
          if (!checkReadRef(ctx)) {
            ctx.ui.notify("◇ VCTX · read_ref is not active; include it in Pi's tool list before folding.", "warning");
            return;
          }
          const messages = sessionMessages(ctx);
          const folded = active.forceBatchFold(
            messages,
            runtimeFor(ctx),
          );
          if (!folded.didFlush || !folded.checkpoint) {
            ctx.ui.notify("◇ VCTX · No cold outputs to fold", "info");
            return;
          }
          pendingFlushForMeter = true;
          pendingFlushExpectation = undefined;
          saveCheckpoint(folded.checkpoint);
          updateStatusBar(ctx);
          ctx.ui.notify(foldNotice(folded.foldedCount, folded.reclaimedTokens), "info");
          return;
        }
        case "pins": {
          const pins = active.getPinnedArtifacts();
          ctx.ui.notify(
            pins.length > 0 ? `Pinned artifacts:\n${pins.join("\n")}` : "No pinned artifacts.",
            "info",
          );
          return;
        }
        case "unpin": {
          if (!arg) {
            ctx.ui.notify("Usage: /vctx unpin <artifactKey>", "warning");
            return;
          }
          const removed = active.unpinArtifact(arg);
          if (removed) {
            saveCheckpoint(active.exportCheckpoint());
            updateStatusBar(ctx);
            ctx.ui.notify(`Unpinned ${arg}.`, "info");
          } else {
            ctx.ui.notify(`Artifact not pinned: ${arg}`, "warning");
          }
          return;
        }
        default: {
          ctx.ui.notify(
            `Unknown /vctx subcommand "${subcommand}". Use: status | manifest | flush${legacy ? " | pins | unpin <key>" : ""}`,
            "warning",
          );
        }
      }
    },
  });
  return rehydrateFromSession;
}
