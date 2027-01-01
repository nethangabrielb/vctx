import os from "node:os";
import path from "node:path";
import { DEFAULT_ENGINE_SETTINGS, type EngineConfigInput, type GateMode } from "../core/index.ts";

export const DEFAULT_CONTEXT_WINDOW = 200_000;

export function parseEnvNumber(name: string, fallback: number, min: number, max?: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < min) return fallback;
  if (max !== undefined && parsed > max) return fallback;
  return parsed;
}

function parseEnvMode(raw: string | undefined): GateMode {
  if (raw === "api" || raw === "local" || raw === "auto") {
    return raw;
  }
  return DEFAULT_ENGINE_SETTINGS.mode;
}

export function parseEnvBoolean(name: string, fallback: boolean): boolean {
  const raw = process.env[name]?.trim().toLowerCase();
  if (!raw) return fallback;
  if (raw === "0" || raw === "false" || raw === "no" || raw === "off") {
    return false;
  }
  if (raw === "1" || raw === "true" || raw === "yes" || raw === "on") {
    return true;
  }
  return fallback;
}

export function expandPath(raw: string, cwd: string): string {
  if (raw === "~") return os.homedir();
  if (raw.startsWith("~/")) return path.join(os.homedir(), raw.slice(2));
  return path.resolve(cwd, raw);
}

export function buildConfig(sessionId: string, storageRoot: string): EngineConfigInput {
  const inlineEnvRaw = process.env.VCTX_INLINE_CHARS?.trim();
  const inlineEnvParsed = inlineEnvRaw ? Number(inlineEnvRaw) : Number.NaN;
  const hasValidInlineOverride = Number.isFinite(inlineEnvParsed) && inlineEnvParsed >= 0;
  const inlineChars = hasValidInlineOverride
    ? Math.floor(inlineEnvParsed)
    : DEFAULT_ENGINE_SETTINGS.inlineChars;
  const retrievableInlineChars = hasValidInlineOverride
    ? inlineChars
    : DEFAULT_ENGINE_SETTINGS.retrievableInlineChars;

  return {
    sessionId,
    storageRoot,
    hotWindowTurns: Math.floor(
      parseEnvNumber("VCTX_HOT_WINDOW", DEFAULT_ENGINE_SETTINGS.hotWindowTurns, 0),
    ),
    minBatchTokens: Math.floor(
      parseEnvNumber("VCTX_MIN_BATCH_TOKENS", DEFAULT_ENGINE_SETTINGS.minBatchTokens, 1),
    ),
    cachePriceRatio: parseEnvNumber(
      "VCTX_CACHE_PRICE_RATIO",
      DEFAULT_ENGINE_SETTINGS.cachePriceRatio,
      0,
      1,
    ),
    localHighWaterRatio: parseEnvNumber(
      "VCTX_LOCAL_HIGH_WATER",
      DEFAULT_ENGINE_SETTINGS.localHighWaterRatio,
      0.1,
      0.99,
    ),
    estimatedRemainingTurns: parseEnvNumber(
      "VCTX_ESTIMATED_REMAINING_TURNS",
      DEFAULT_ENGINE_SETTINGS.estimatedRemainingTurns,
      1,
    ),
    hardCeilingRatio: parseEnvNumber(
      "VCTX_HARD_CEILING",
      DEFAULT_ENGINE_SETTINGS.hardCeilingRatio,
      0.1,
      0.99,
    ),
    mode: parseEnvMode(process.env.VCTX_MODE),
    enableHsaEmptyWrap: parseEnvBoolean(
      "VCTX_HSA_EMPTY_WRAP",
      DEFAULT_ENGINE_SETTINGS.enableHsaEmptyWrap,
    ),
    maxReadRefBytes: Math.floor(
      parseEnvNumber("VCTX_READ_REF_MAX_BYTES", DEFAULT_ENGINE_SETTINGS.maxReadRefBytes, 0),
    ),
    inlineChars,
    retrievableInlineChars,
  };
}

export function deriveModelCachePricing(cost?: { input: number; cacheRead: number; cacheWrite: number }): {
  cachePriceRatio?: number;
  cacheWriteMultiplier?: number;
  source: "env" | "model" | "default";
} {
  // Explicit VCTX_CACHE_PRICE_RATIO env override always wins.
  const hasEnvOverride =
    process.env.VCTX_CACHE_PRICE_RATIO !== undefined &&
    process.env.VCTX_CACHE_PRICE_RATIO.trim().length > 0;

  const inputRate = cost?.input ?? 0;
  const cacheReadRate = cost?.cacheRead ?? 0;
  const cacheWriteRate = cost?.cacheWrite ?? 0;

  const cacheWriteMultiplier =
    inputRate > 0 && cacheWriteRate > inputRate ? cacheWriteRate / inputRate : 1.0;

  if (hasEnvOverride) {
    return { cacheWriteMultiplier, source: "env" };
  }

  if (inputRate > 0 && cacheReadRate > 0) {
    return {
      cachePriceRatio: Math.max(0, Math.min(1, cacheReadRate / inputRate)),
      cacheWriteMultiplier,
      source: "model",
    };
  }

  return { cacheWriteMultiplier, source: "default" };
}

export function capContextWindow(usableWindow: number): number {
  const envCapRaw = process.env.VCTX_CONTEXT_WINDOW?.trim();
  if (envCapRaw) {
    const parsed = Number(envCapRaw);
    if (Number.isFinite(parsed) && parsed >= 8_192) {
      return Math.min(usableWindow, Math.floor(parsed));
    }
  }
  return usableWindow;
}
