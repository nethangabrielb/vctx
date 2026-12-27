import type { Plugin } from "@opencode/plugin";
import type { SessionContext } from "@opencode/plugin/promise/session";
import { GenerationalEngine, ProviderUsageMeter, computeAdaptiveMinBatchTokens, detectGateMode,
  type RuntimeContextInfo } from "../core/index.ts";
import { foldNotice, statusDetails, statusLine } from "../runtime/presentation.ts";
import { buildConfig, capContextWindow, DEFAULT_CONTEXT_WINDOW, deriveModelCachePricing } from "../runtime/settings.ts";
import { closedTurns } from "./history.ts";
import { fromTurns, toTurns } from "./messages.ts";

type Storage = Plugin.Context["storage"];
type Model = { providerID: string; id: string };
type Runtime = RuntimeContextInfo & { priceSource: string };
type Tokens = { input: number; cache: { read: number; write: number } };
const usage = (tokens: Tokens) => ({ input: tokens.input, cacheRead: tokens.cache.read, cacheWrite: tokens.cache.write });

// Model limits and prices are shared, but the actual instructions and gate
// calculations belong to a single request.
export function modelCatalog(ctx: Plugin.Context) {
  const models = new Map<string, Runtime>();
  return async (model: Model): Promise<Runtime> => {
    const key = model.providerID + "/" + model.id;
    let runtime = models.get(key);
    if (!runtime) {
      const { data } = await ctx.model.list();
      const match = data.find((m) => m.id === model.id && m.providerID === model.providerID);
      const limit = match?.limit;
      const context = limit?.context || DEFAULT_CONTEXT_WINDOW;
      const window = limit?.input || Math.max(8192, context - (limit?.output ?? 0));
      const cost = match?.cost.find((rate) => !rate.tier);
      const price = deriveModelCachePricing(cost && {
        input: cost.input, cacheRead: cost.cache.read, cacheWrite: cost.cache.write,
      });
      runtime = {
        contextWindow: capContextWindow(Math.min(window, context)),
        provider: model.providerID,
        modelId: model.id,
        baseUrl: typeof match?.settings?.baseURL === "string" ? match.settings.baseURL : undefined,
        hasModelCost: !!cost && (cost.input > 0 || cost.output > 0),
        cachePriceRatio: price.cachePriceRatio,
        cacheWriteMultiplier: price.cacheWriteMultiplier,
        priceSource: price.source,
      };
      models.set(key, runtime);
    }
    return runtime;
  };
}

// Store only the new generation on a flush. A resumed session needs every
// generation, not just the most recent capsule or the most recent scan page.
async function loadArchive(sessionID: string, root: string, storage: Storage) {
  const engine = new GenerationalEngine(buildConfig(sessionID, root));
  const prefix = sessionID + ":";
  const checkpoints = [];
  let faults = 0;
  let after: string | undefined;
  do {
    const page = await storage.scan({ prefix, after });
    for (const { key, value } of page.entries) {
      if (key === prefix + "faults" && typeof value === "number") faults = value;
      else if (typeof value === "string") checkpoints.push(JSON.parse(value));
    }
    after = page.next;
  } while (after);
  if (checkpoints.length) engine.restoreFromCheckpoints(checkpoints);
  return { engine, faults };
}

export class ArchiveSession {
  private readonly meter: ProviderUsageMeter;
  private pendingFlush = false;
  private saving?: Promise<void>;
  private lastUsage?: string;
  private enabled = true;

  // Generation checkpoints restore the matching index, not the cumulative fault count.
  private savedFaults = 0;

  private constructor(
    readonly engine: GenerationalEngine,
    private runtime: Runtime,
    private readonly storage: Storage,
    private readonly priorFaults: number,
  ) {
    this.meter = new ProviderUsageMeter({ metricsPath: engine.store.metricsPath, safeRoot: engine.store.storageRoot });
  }

  static async open(ctx: Plugin.Context, sessionID: string, root: string, catalog: ReturnType<typeof modelCatalog>) {
    const data = await ctx.session.context({ sessionID });
    let model: Model | undefined;
    for (const m of data) if (m.type === "assistant" || m.type === "model-switched") model = m.model;
    const runtime = model ? await catalog(model) : {
      contextWindow: capContextWindow(DEFAULT_CONTEXT_WINDOW), priceSource: deriveModelCachePricing().source,
    };
    const { engine, faults } = await loadArchive(sessionID, root, ctx.storage);
    const session = new ArchiveSession(engine, runtime, ctx.storage, faults);
    for (const m of data) {
      if (m.type !== "assistant" || !m.tokens) continue;
      session.meter.restoreUsage(usage(m.tokens));
      session.lastUsage = m.id;
    }
    return session;
  }

  private stats() {
    const stats = this.engine.getStats();
    stats.faultCount += this.priorFaults;
    return stats;
  }

  async recordOutput(input: Parameters<GenerationalEngine["recordAndWrapToolResult"]>[0]) {
    const result = this.engine.recordAndWrapToolResult(input);
    const { faultCount } = this.engine.getStats();
    if (faultCount !== this.savedFaults) {
      await this.storage.set(this.engine.config.sessionId + ":faults", this.priorFaults + faultCount);
      this.savedFaults = faultCount;
    }
    return result;
  }

  record(messageID: string, tokens: Tokens) {
    if (this.lastUsage === messageID) return;
    const { flushCount, foldedCount, pinnedCount, faultCount } = this.stats();
    const row = this.meter.recordUsage(usage(tokens), { flushCount, foldedCount, pinnedCount, faultCount, didFlush: this.pendingFlush });
    if (!row) return;
    this.lastUsage = messageID;
    this.pendingFlush = false;
  }

  status(columns: number) {
    const stats = this.stats();
    const meter = this.meter.getStats();
    const { config } = this.engine;
    const mode = detectGateMode(this.runtime, config.mode);
    const window = this.runtime.contextWindow;
    return {
      line: this.enabled ? statusLine(stats, meter, mode, columns) : "◇ VCTX · read_ref disabled",
      details: statusDetails({
        stats, meter, mode, window, minBatch: computeAdaptiveMinBatchTokens(window, config.minBatchTokens),
        readRatio: this.runtime.cachePriceRatio ?? config.cachePriceRatio,
        writeRatio: this.runtime.cacheWriteMultiplier ?? 1, priceSource: this.runtime.priceSource,
      }, columns) + (this.enabled ? "" : "\nArchiving paused: read_ref is disabled for this agent."),
    };
  }

  private async save(checkpoint: unknown) {
    const key = this.engine.config.sessionId + ":" + String(this.engine.getStats().flushCount).padStart(10, "0");
    this.saving = this.storage.set(key, JSON.stringify(checkpoint));
    await this.saving;
    this.saving = undefined;
    this.pendingFlush = true;
  }

  async project(request: SessionContext, runtime: Runtime) {
    this.runtime = runtime;
    this.enabled = !!request.tools.read_ref;
    if (!this.enabled) return;
    if (this.saving) await this.saving;
    const result = this.engine.projectMessages(toTurns(request.messages), {
      ...runtime, systemPromptTokens: Math.ceil(request.system.reduce((n, part) => n + part.text.length, 0) / 4),
    });
    if (result.checkpoint) await this.save(result.checkpoint);
    if (result.didModify) request.messages = fromTurns(result.messages);
    if (result.didFlush) return foldNotice(result.foldedInBatch, result.reclaimedTokens);
  }

  async flush(history: Parameters<typeof closedTurns>[0]) {
    if (!this.enabled) return "Archiving paused: read_ref is disabled for this agent.";
    if (this.saving) await this.saving;
    const result = this.engine.forceBatchFold(closedTurns(history), this.runtime);
    if (!result.checkpoint) return "◇ VCTX · No cold outputs to fold";
    await this.save(result.checkpoint);
    return foldNotice(result.foldedCount, result.reclaimedTokens);
  }
}
