import { estimateTextTokens } from "./gate.ts";
import { appendLineSafeNoFollow } from "./store.ts";
import type { MeterSnapshotInput, MeterStats, MeterTurnRecord } from "./types.ts";

const TRAILING_HISTORY_KEYS = new Set(["messages", "input", "contents"]);

function canonicalSerialize(value: unknown, isTopLevel = false): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value) ?? "null";
  }

  if (Array.isArray(value)) {
    const items = value.map((item) => canonicalSerialize(item, false));
    return `[${items.join(",")}]`;
  }

  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).filter((key) => record[key] !== undefined);
  keys.sort((a, b) => {
    if (isTopLevel) {
      const aTrailing = TRAILING_HISTORY_KEYS.has(a) ? 1 : 0;
      const bTrailing = TRAILING_HISTORY_KEYS.has(b) ? 1 : 0;
      if (aTrailing !== bTrailing) {
        return aTrailing - bTrailing;
      }
    }
    return a < b ? -1 : a > b ? 1 : 0;
  });

  const parts = keys.map((key) => `${JSON.stringify(key)}:${canonicalSerialize(record[key], false)}`);
  return `{${parts.join(",")}}`;
}

export function serializePayloadForPrefix(payload: unknown): string {
  if (typeof payload === "string") {
    return payload;
  }
  return canonicalSerialize(payload, true);
}

export function computeCommonPrefixChars(a: string, b: string): number {
  const limit = Math.min(a.length, b.length);
  let i = 0;
  while (i < limit && a.charCodeAt(i) === b.charCodeAt(i)) {
    i += 1;
  }
  return i;
}

interface MeterOptions {
  metricsPath?: string;
  safeRoot?: string;
}

export interface OwnCacheMeterOptions extends MeterOptions {
  maxHistory?: number;
}

class CacheMeter {
  private readonly metricsPath?: string;
  private readonly safeRoot?: string;
  private turnCount = 0;
  private cumulativePromptTokens = 0;
  private cumulativeCacheHitTokens = 0;
  private warmTurns = 0;
  private warmPromptTokens = 0;
  private warmCacheHitTokens = 0;
  private lastTurnHitRate = 0;
  private lastFlushCount = 0;
  private lastFaultCount = 0;
  private lastPinnedCount = 0;
  private lastFoldedCount = 0;

  constructor(options: MeterOptions = {}) {
    this.metricsPath = options.metricsPath;
    this.safeRoot = options.safeRoot;
  }

  protected accumulate(promptTokens: number, cacheHitTokens: number): void {
    const hitRate = promptTokens > 0 ? cacheHitTokens / promptTokens : 0;
    this.turnCount += 1;
    this.cumulativePromptTokens += promptTokens;
    this.cumulativeCacheHitTokens += cacheHitTokens;
    this.lastTurnHitRate = hitRate;

    if (this.turnCount > 1) {
      this.warmTurns += 1;
      this.warmPromptTokens += promptTokens;
      this.warmCacheHitTokens += cacheHitTokens;
    }
  }

  protected record<T extends { lcpTokens: number } | { source: "provider" }>(
    promptTokens: number, cacheHitTokens: number, snapshot: MeterSnapshotInput, detail: T,
  ) {
    this.accumulate(promptTokens, cacheHitTokens);
    if (snapshot.flushCount !== undefined) this.lastFlushCount = snapshot.flushCount;
    if (snapshot.faultCount !== undefined) this.lastFaultCount = snapshot.faultCount;
    if (snapshot.pinnedCount !== undefined) this.lastPinnedCount = snapshot.pinnedCount;
    if (snapshot.foldedCount !== undefined) this.lastFoldedCount = snapshot.foldedCount;

    const cumulativeHitRate =
      this.cumulativePromptTokens > 0
        ? this.cumulativeCacheHitTokens / this.cumulativePromptTokens
        : 0;

    const record = {
      turn: this.turnCount,
      timestamp: new Date().toISOString(),
      promptTokens,
      ...detail,
      cacheHitTokens,
      hitRate: this.lastTurnHitRate,
      isFirstTurn: this.turnCount === 1,
      didFlush: snapshot.didFlush ?? false,
      cumulativePromptTokens: this.cumulativePromptTokens,
      cumulativeCacheHitTokens: this.cumulativeCacheHitTokens,
      cumulativeHitRate,
      flushCount: this.lastFlushCount,
      faultCount: this.lastFaultCount,
      pinnedCount: this.lastPinnedCount,
      foldedCount: this.lastFoldedCount,
    };

    if (this.metricsPath) {
      appendLineSafeNoFollow(this.metricsPath, `${JSON.stringify(record)}\n`, this.safeRoot);
    }

    return record;
  }

  getStats(): MeterStats {
    return {
      turns: this.turnCount,
      lastTurnHitRate: this.lastTurnHitRate,
      cumulativePromptTokens: this.cumulativePromptTokens,
      cumulativeCacheHitTokens: this.cumulativeCacheHitTokens,
      cumulativeHitRate:
        this.cumulativePromptTokens > 0
          ? this.cumulativeCacheHitTokens / this.cumulativePromptTokens
          : 0,
      warmTurns: this.warmTurns,
      warmCumulativeHitRate:
        this.warmPromptTokens > 0 ? this.warmCacheHitTokens / this.warmPromptTokens : 0,
      flushCount: this.lastFlushCount,
      faultCount: this.lastFaultCount,
      pinnedCount: this.lastPinnedCount,
      foldedCount: this.lastFoldedCount,
    };
  }

  reset(): void {
    this.turnCount = 0;
    this.cumulativePromptTokens = 0;
    this.cumulativeCacheHitTokens = 0;
    this.warmTurns = 0;
    this.warmPromptTokens = 0;
    this.warmCacheHitTokens = 0;
    this.lastTurnHitRate = 0;
    this.lastFlushCount = 0;
    this.lastFaultCount = 0;
    this.lastPinnedCount = 0;
    this.lastFoldedCount = 0;
  }
}

interface ProviderUsage {
  input: number;
  cacheRead: number;
  cacheWrite: number;
}

// Pi and OMP report uncached input, cache reads and cache writes separately.
// Corrupt usage counts as none, because every caller already skips a response without usage.
export function providerPromptTokens(usage: ProviderUsage): number {
  const parts = [usage.input, usage.cacheRead, usage.cacheWrite];
  return parts.every((n) => Number.isFinite(n) && n >= 0) ? parts.reduce((sum, n) => sum + n, 0) : 0;
}

export interface FlushRecomputeExpectation {
  frozenPrefixTokens: number;
  expectedTailTokens: number;
  systemPromptTokens?: number;
  wasWarmBeforeFlush: boolean;
  noiseAllowanceTokens?: number;
}

export const MIN_CALIBRATION_FROZEN_PREFIX_TOKENS = 16_384;
const MIN_WARM_HIT_RATE_BEFORE_FLUSH = 0.5;
const DEFAULT_NOISE_ALLOWANCE_TOKENS = 3_000;
const MIN_NOISE_ALLOWANCE_TOKENS = 1_000;
const MAX_NOISE_ALLOWANCE_TOKENS = 16_000;
const RESIDUAL_WINDOW_SIZE = 16;
const CALIBRATION_DECAY = 0.7;

export class ProviderUsageMeter extends CacheMeter {
  private flushPrefixMissRatio = 0;
  private flushMissSamples = 0;
  private missWeightedSum = 0;
  private prefixWeightedSum = 0;
  private epochWarm = false;
  private projectionResiduals: number[] = [];

  /** Restores historical branch billing totals without arming live-epoch warmth. */
  restoreUsage(usage: ProviderUsage): void {
    const prompt = providerPromptTokens(usage);
    if (prompt > 0) this.accumulate(prompt, usage.cacheRead);
  }

  recordUsage(usage: ProviderUsage, snapshot: MeterSnapshotInput = {}) {
    const prompt = providerPromptTokens(usage);
    if (!(prompt > 0)) return;
    return this.record(prompt, usage.cacheRead, snapshot, {
      source: "provider", cacheWriteTokens: usage.cacheWrite,
    });
  }

  /**
   * Records a live, same-epoch non-flush turn to track current-epoch cache warmth and
   * estimator residual noise without mixing restored historical usage into live calibration.
   */
  recordLiveTurn(usage: ProviderUsage, estimatedPromptTokens?: number): void {
    const prompt = providerPromptTokens(usage);
    if (!(prompt > 0)) return;
    const hitRate = usage.cacheRead / prompt;
    this.epochWarm = hitRate >= MIN_WARM_HIT_RATE_BEFORE_FLUSH;
    if (
      this.epochWarm &&
      estimatedPromptTokens !== undefined &&
      Number.isFinite(estimatedPromptTokens) &&
      estimatedPromptTokens > 0
    ) {
      this.projectionResiduals.push(Math.abs(prompt - estimatedPromptTokens));
      if (this.projectionResiduals.length > RESIDUAL_WINDOW_SIZE) {
        this.projectionResiduals.shift();
      }
    }
  }

  isWarmInEpoch(): boolean {
    return this.epochWarm;
  }

  getNoiseAllowanceTokens(): number {
    if (this.projectionResiduals.length < 4) return DEFAULT_NOISE_ALLOWANCE_TOKENS;
    const sorted = this.projectionResiduals.slice().sort((a, b) => a - b);
    const p90Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9));
    return Math.max(
      MIN_NOISE_ALLOWANCE_TOKENS,
      Math.min(MAX_NOISE_ALLOWANCE_TOKENS, sorted[p90Idx]!),
    );
  }

  /**
   * Calibrates what fraction of the unchanged frozen prefix actually missed cache after a flush.
   *
   * - Skips cold/TTL-expired flushes (`cacheRead === 0` or well below `systemPromptTokens`)
   *   and disarms live-epoch warmth so a cache expiry between a warm turn and a flush never
   *   poisons a healthy prefix-caching provider.
   * - Requires `frozenPrefixTokens >= 16_384` and applies a residual noise deadband `eps`
   *   before updating a decayed prefix-length-weighted ratio (`N / W`), so small `chars/4`
   *   estimation errors cannot skew calibration.
   */
  observeFlushRecompute(
    usage: ProviderUsage,
    expectation: FlushRecomputeExpectation,
  ): number | undefined {
    const prompt = providerPromptTokens(usage);
    if (!(prompt > 0)) return undefined;
    if (!expectation.wasWarmBeforeFlush) return undefined;

    const sys = expectation.systemPromptTokens ?? 0;
    if (!Number.isFinite(sys) || sys < 0) return undefined;

    // A full cache expiry / shard rotation drops even the system prompt (cacheRead === 0 or
    // well below systemPromptTokens). Skip training and disarm warmth until a fresh warm turn.
    const minSystemCacheFloor = sys > 0 ? Math.floor(0.5 * sys) : 1;
    if (usage.cacheRead <= 0 || usage.cacheRead < minSystemCacheFloor) {
      this.epochWarm = false;
      return undefined;
    }

    const frozen = expectation.frozenPrefixTokens;
    const tail = expectation.expectedTailTokens;
    if (
      !Number.isFinite(frozen) ||
      frozen < MIN_CALIBRATION_FROZEN_PREFIX_TOKENS ||
      !Number.isFinite(tail) ||
      tail < 0
    ) {
      return undefined;
    }

    const rawEps = expectation.noiseAllowanceTokens ?? this.getNoiseAllowanceTokens();
    const eps = Number.isFinite(rawEps) && rawEps >= 0 ? rawEps : DEFAULT_NOISE_ALLOWANCE_TOKENS;
    if (frozen <= 2 * eps) return undefined;

    const excessMiss = prompt - usage.cacheRead - tail;
    const missedFrozen =
      excessMiss <= eps ? 0 : excessMiss >= frozen - eps ? frozen : excessMiss;

    this.missWeightedSum = this.missWeightedSum * CALIBRATION_DECAY + missedFrozen;
    this.prefixWeightedSum = this.prefixWeightedSum * CALIBRATION_DECAY + frozen;
    this.flushPrefixMissRatio =
      this.prefixWeightedSum > 0
        ? Math.max(0, Math.min(1, this.missWeightedSum / this.prefixWeightedSum))
        : 0;
    this.flushMissSamples += 1;
    return this.flushPrefixMissRatio;
  }

  getFlushPrefixMissRatio(): number {
    return this.flushPrefixMissRatio;
  }

  resetFlushPrefixCalibration(): void {
    this.flushPrefixMissRatio = 0;
    this.flushMissSamples = 0;
    this.missWeightedSum = 0;
    this.prefixWeightedSum = 0;
    this.epochWarm = false;
    this.projectionResiduals = [];
  }

  override reset(): void {
    super.reset();
    this.resetFlushPrefixCalibration();
  }
}

export function wasWarmBeforeFlush(lastTurnHitRate: number, turnCount: number): boolean {
  return turnCount >= 1 && lastTurnHitRate >= MIN_WARM_HIT_RATE_BEFORE_FLUSH;
}

/**
 * Own-cache accounting per arXiv:2611.22238:
 * Measures H_t = min(P_t, LCP_t) strictly against this session's own prior outbound payloads.
 */
export class OwnCacheMeter extends CacheMeter {
  private readonly maxHistory: number;
  private priorPrompts: string[] = [];

  constructor(options: OwnCacheMeterOptions = {}) {
    super(options);
    this.maxHistory = options.maxHistory ?? 8;
  }

  recordRequest(payload: unknown, snapshot: MeterSnapshotInput = {}): MeterTurnRecord {
    const serialized = serializePayloadForPrefix(payload);
    const promptTokens = estimateTextTokens(serialized);

    let maxLcpChars = 0;
    for (const prior of this.priorPrompts) {
      const common = computeCommonPrefixChars(serialized, prior);
      if (common > maxLcpChars) {
        maxLcpChars = common;
      }
    }

    const lcpTokens = Math.floor(maxLcpChars / 4);
    const cacheHitTokens = Math.min(promptTokens, lcpTokens);
    this.priorPrompts.push(serialized);
    if (this.priorPrompts.length > this.maxHistory) {
      this.priorPrompts.shift();
    }
    return this.record(promptTokens, cacheHitTokens, snapshot, { lcpTokens });
  }

  override reset(): void {
    super.reset();
    this.priorPrompts = [];
  }
}
