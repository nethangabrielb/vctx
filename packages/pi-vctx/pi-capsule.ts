import { extractArtifactInfo, formatByteSize } from "../core/store.ts";
import type { CallDescriber } from "../core/types.ts";

const MAX_OPS = 6;
const MAX_PATHS = 12;
const PATH_CHARS = 56;
const CMD_CHARS = 60;
const FILE_TOOLS = new Set(["read", "read_file", "view", "get_file", "edit", "write"]);
const SHELL_TOOLS = new Set(["bash", "powershell", "exec", "shell"]);

interface PiNestedCall {
  name?: unknown;
  arguments?: unknown;
  argumentsBytes?: unknown;
  status?: unknown;
}

interface PiDetailCall {
  name?: unknown;
  args?: unknown;
  status?: unknown;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function clip(text: string, max: number): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length <= max ? line : `${line.slice(0, max - 1)}…`;
}

/** Keeps the end of a path, because that is the part that names the file. */
function clipPath(value: string): string {
  const full = /^https?:/.test(value) ? value.split(/[?#]/)[0]! : value;
  if (full.length <= PATH_CHARS) return full;
  const tail = full.slice(1 - PATH_CHARS);
  return `…${tail.slice(Math.max(0, tail.indexOf("/")))}`;
}

function listed(items: readonly string[], max: number): string {
  return items.slice(0, max).join(", ") + (items.length > max ? `, +${items.length - max} more` : "");
}

function pickString(args: Record<string, unknown>, keys: readonly string[]): string | undefined {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "string" && value.trim().length > 0) return value.trim();
  }
  return undefined;
}

function statusSuffix(status: unknown): string {
  if (status === "error") return " (error)";
  if (status === "unfinished") return " (unfinished)";
  if (status === "cancelled") return " (cancelled)";
  return "";
}

function omittedArgsSuffix(entry: PiNestedCall): string {
  return typeof entry.argumentsBytes === "number" && entry.argumentsBytes > 0
    ? ` (${formatByteSize(entry.argumentsBytes)} args)`
    : "";
}

/**
 * Summarizes nested tool calls recorded by Pi on a tool result message (e.g. from `codemode`
 * scripts or any extension tool using `ctx.executeTool()`).
 */
export const describePiCall: CallDescriber = (call, result) => {
  const rec = result as {
    nestedCalls?: { calls?: unknown; complete?: unknown };
    details?: { calls?: unknown };
  } | undefined;
  const nestedCalls = Array.isArray(rec?.nestedCalls?.calls) ? (rec.nestedCalls.calls as PiNestedCall[]) : [];
  const detailCalls = call.name === "codemode" && Array.isArray(rec?.details?.calls)
    ? (rec.details.calls as PiDetailCall[]).filter(
        (entry) => typeof entry?.name === "string" && entry.name.startsWith("models."),
      )
    : [];

  if (nestedCalls.length === 0 && detailCalls.length === 0) return undefined;

  const ops = new Set<string>();
  const paths = new Map<string, Set<string>>();
  let sawOmittedOrUnfinished = false;

  for (const entry of nestedCalls) {
    const name = typeof entry?.name === "string" ? entry.name.trim() : "";
    if (!name) continue;
    const lower = name.toLowerCase();
    const args = isRecord(entry.arguments) ? entry.arguments : undefined;
    const status = statusSuffix(entry.status);
    if (!args || entry.status === "unfinished") sawOmittedOrUnfinished = true;

    if (FILE_TOOLS.has(lower)) {
      const rawPath = args && pickString(args, ["path", "file_path", "filePath", "file"]);
      if (rawPath && !status) {
        const group = paths.get(lower) ?? new Set<string>();
        group.add(clipPath(rawPath));
        paths.set(lower, group);
      } else if (rawPath) {
        ops.add(`${name} ${clipPath(rawPath)}${status}`);
      } else {
        ops.add(`${name}${omittedArgsSuffix(entry)}${status}`);
      }
      continue;
    }

    if (SHELL_TOOLS.has(lower)) {
      const cmd = args && pickString(args, ["command", "cmd"]);
      ops.add(cmd ? `$ ${clip(cmd, CMD_CHARS)}${status}` : `${name}${omittedArgsSuffix(entry)}${status}`);
      continue;
    }

    if (args) {
      const target = extractArtifactInfo(name, args).summaryTarget;
      const fallback = name.length <= 60 ? name : `${name.slice(0, 57)}...`;
      if (target !== fallback) {
        ops.add(`${name} ${target}${status}`);
      } else {
        const extra = pickString(args, ["url", "id"]);
        const formatted = extra ? (/^https?:/.test(extra) ? clipPath(extra) : clip(extra, 48)) : undefined;
        ops.add(formatted ? `${name} ${formatted}${status}` : `${name}${status}`);
      }
    } else {
      ops.add(`${name}${omittedArgsSuffix(entry)}${status}`);
    }
  }

  for (const entry of detailCalls) {
    const name = String(entry.name);
    const args = typeof entry.args === "string" && entry.args.trim() ? ` ${clip(entry.args, 40)}` : "";
    ops.add(`${name}${args}${statusSuffix(entry.status)}`);
  }

  const trail = [...ops].slice(0, MAX_OPS);
  if (ops.size > MAX_OPS) trail.push(`+${ops.size - MAX_OPS} more`);
  for (const [op, found] of paths) trail.push(`${op} ${listed([...found], MAX_PATHS)}`);
  if (rec?.nestedCalls?.complete === false && !sawOmittedOrUnfinished) {
    trail.push("+more calls");
  }
  return trail.join("; ") || undefined;
};
