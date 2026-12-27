import os from "node:os";
import path from "node:path";
import type { Plugin } from "@opencode/plugin";
import { expandPath } from "../runtime/settings.ts";
import { Vctx } from "./rpc.ts";
import { ArchiveSession, modelCatalog } from "./session.ts";

const readInput = {
  type: "object",
  properties: {
    id: { type: "string", description: "manifest, gen_NNN or obs_NNN" },
    startLine: { type: "integer", minimum: 1 },
    endLine: { type: "integer", minimum: 1 },
    startByteOffset: { type: "integer", minimum: 0 },
  },
  required: ["id"],
  additionalProperties: false,
};

interface ReadInput {
  id: string;
  startLine?: number;
  endLine?: number;
  startByteOffset?: number;
}

const plugin: Plugin.Plugin = {
  id: "vctx",
  async setup(ctx) {
    const configured = process.env.VCTX_STORAGE_ROOT?.trim();
    const root = configured ? expandPath(configured, ctx.location.directory)
      : path.join(process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share"), "opencode", "vctx");
    const catalog = modelCatalog(ctx);
    const sessions = new Map<string, Promise<ArchiveSession>>();
    function sessionFor(sessionID: string) {
      if (!/^ses_[a-zA-Z0-9_-]+$/.test(sessionID)) throw new Error("Invalid OpenCode session ID");
      let session = sessions.get(sessionID);
      if (!session) {
        session = ArchiveSession.open(ctx, sessionID, root, catalog).catch((error) => {
          sessions.delete(sessionID);
          throw error;
        });
        sessions.set(sessionID, session);
      }
      return session;
    }

    const rpc = await ctx.rpc.register(Vctx, {
      async status(input) {
        const { sessionID, columns } = input as { sessionID: string; columns: number };
        return (await sessionFor(sessionID)).status(columns);
      },
      async manifest(input) {
        const { sessionID } = input as { sessionID: string };
        return { text: (await sessionFor(sessionID)).engine.getManifestText() };
      },
      async flush(input) {
        const { sessionID } = input as { sessionID: string };
        const session = await sessionFor(sessionID);
        const data = await ctx.session.context({ sessionID });
        try {
          const text = await session.flush(data);
          await changed(sessionID);
          return { text };
        } catch (error) {
          sessions.delete(sessionID);
          throw error;
        }
      },
    });
    const changed = (sessionID: string, notice?: string) =>
      rpc.events.emit("changed", notice ? { sessionID, notice } : { sessionID });

    await ctx.tool.transform((tools) => {
      tools.add({
        name: "read_ref",
        description: "Retrieve original archived tool output (obs_001), a capsule (gen_001), or the archive ledger (manifest). Line ranges are 1-based and inclusive.",
        input: readInput,
        // Capsules use a direct tool call, including when Code Mode is enabled.
        options: { codemode: false },
        async execute(input, { sessionID }) {
          const { id, startLine, endLine, startByteOffset } = input as ReadInput;
          if (!/^(manifest|(?:obs|gen)_[0-9]+)$/.test(id)) throw new Error("Expected manifest, gen_NNN or obs_NNN");
          const { engine } = await sessionFor(sessionID);
          const ref = engine.pageInAndPin(id, startLine, endLine, startByteOffset);
          if (!ref.found) throw new Error(ref.text);
          return { content: ref.text };
        },
      });
    });

    await ctx.tool.hook("execute.after", async (call) => {
      if (call.status !== "completed" || call.codemode) return;
      const active = sessions.get(call.sessionID);
      if (!active) return;
      const session = await active;
      const result = call.result.content;
      const content = typeof result === "string" ? [{ type: "text" as const, text: result }] : result ?? [];
      // Host-managed files must not be replaced with an empty-output notice.
      if (content.some(p => p.type !== "text")) return;
      const recorded = await session.recordOutput({
        toolName: call.tool, toolCallId: call.id, input: call.input as Record<string, unknown>,
        content: content.filter(p => p.type === "text"), isError: false,
      });
      if (recorded.wrappedContent) call.result = { ...call.result, content: recorded.wrappedContent };
    });

    await ctx.session.hook("context", async (request) => {
      const { sessionID } = request;
      const [session, runtime] = await Promise.all([sessionFor(sessionID), catalog(request.model)]);
      try {
        const notice = await session.project(request, runtime);
        await changed(sessionID, notice);
      } catch (error) {
        // A partial write may have consumed refs. Resume from durable state.
        sessions.delete(sessionID);
        throw error;
      }
    });

    // Only meter sessions handled by this plugin instance. Host events can
    // include other locations and background agents.
    const controller = new AbortController();
    const { signal } = controller;
    async function observe() {
      for await (const event of ctx.event.subscribe({ types: ["session.step.ended", "session.deleted", "session.idle"], signal })) {
        if (event.type === "session.deleted" || event.type === "session.idle") {
          sessions.delete(event.data.sessionID);
        } else if (event.type === "session.step.ended") {
          const { sessionID, assistantMessageID, tokens } = event.data;
          const active = sessions.get(sessionID);
          if (!active) continue;
          try {
            (await active).record(assistantMessageID, tokens);
            await changed(sessionID);
          } catch (error) {
            console.warn("VCTX: failed to record usage", error);
          }
        }
      }
    }
    const events = observe().catch(error => {
      if (!signal.aborted) console.warn("VCTX: usage stream stopped", error);
    });
    return () => { controller.abort(); return events; };
  },
};

export default plugin;
