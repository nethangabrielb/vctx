import type { EngineStats, MeterStats, ResolvedGateMode } from "../core/types.ts";

export interface StatusDetails {
  stats: EngineStats;
  meter?: MeterStats;
  mode: ResolvedGateMode;
  window: number;
  minBatch: number;
  readRatio: number;
  writeRatio: number;
  priceSource: string;
  legacy?: boolean;
}

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const tokens = (count: number) => compact.format(count).toLowerCase();
const percent = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 1 });

export function statusLine(
  stats: EngineStats,
  meter: MeterStats,
  mode: ResolvedGateMode,
  columns = 120,
): string {
  // Share the host's status area with the model, cost and other extensions.
  const budget = Math.floor(columns / 2);
  const warm = mode === "api" && meter.warmTurns > 0;
  let line = "◇ VCTX";
  if (stats.tokensSavedTotal > 0) line += ` ~${tokens(stats.tokensSavedTotal)} saved`;
  const add = (detail: string) => {
    if (line === "◇ VCTX" || line.length + 3 + detail.length <= budget) line += " · " + detail;
  };
  if (stats.foldedCount) add(`${stats.foldedCount} folded`);
  if (stats.pinnedCount) add(`${stats.pinnedCount} pinned`);
  if (warm) add(`${Math.round(meter.warmCumulativeHitRate * 100)}% reuse`);
  return line === "◇ VCTX" ? "◇ VCTX · Ready" : line;
}

export function foldNotice(count: number, saved: number): string {
  return `◇ VCTX · ~${tokens(saved)} tokens saved · ${count} folded`;
}

type Paint = (color: "accent" | "muted" | "success", text: string) => string;
const plain: Paint = (_color, text) => text;

export function statusDetails(details: StatusDetails, columns = 120, paint: Paint = plain): string {
  const { stats, meter, mode, window, minBatch, legacy } = details;
  const lines = [paint("accent", "◇ VCTX") + paint("muted", mode === "api" ? "  ·  API" : "  ·  Local")];
  const row = (label: string, value: string, extra?: string, highlight = false) => {
    const separator = 10 + value.length + 5 + (extra?.length ?? 0) > columns ? "\n          " : "  ·  ";
    lines.push(paint("muted", label.padEnd(10)) + (highlight ? paint("success", value) : value) +
      (extra ? separator + extra : ""));
  };

  if (stats.flushCount) {
    row("Saved", `~${stats.tokensSavedTotal.toLocaleString()} tokens`,
      `${stats.flushCount} ${stats.flushCount === 1 ? "batch" : "batches"}`, true);
  } else {
    row("Ready", "No outputs folded yet");
  }
  if (stats.flushCount || stats.refsCount || stats.faultCount || stats.pinnedCount) {
    row("Outputs", `${stats.foldedCount} folded`, `${stats.refsCount} ${stats.refsCount === 1 ? "ref" : "refs"}`);
    row("Retrieval", `${stats.faultCount} page ${stats.faultCount === 1 ? "fault" : "faults"}`,
      legacy ? `${stats.pinnedCount} pinned` : undefined);
  }
  row("Window", `${window.toLocaleString()} tokens`, `${tokens(minBatch)} minimum batch`);
  if (mode === "api") {
    if (meter?.turns) {
      row("Cache", `${tokens(meter.cumulativeCacheHitTokens)} of ${tokens(meter.cumulativePromptTokens)} tokens`,
        `${meter.turns} ${meter.turns === 1 ? "turn" : "turns"}`);
      const overall = `${percent.format(meter.cumulativeHitRate)} overall`;
      if (meter.warmTurns) row("Reuse", `${percent.format(meter.warmCumulativeHitRate)} warm`, overall);
      else row("Reuse", overall);
    }
    row("Pricing", `${details.readRatio.toFixed(3)}× read`, `${details.writeRatio.toFixed(2)}× write (${details.priceSource})`);
  }
  const commands = legacy ? "/vctx manifest   /vctx pins   /vctx flush" : "/vctx manifest   /vctx flush";
  if (columns >= commands.length) lines.push(paint("muted", commands));
  return lines.join("\n");
}
