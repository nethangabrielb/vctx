import { Plugin } from "@opencode/plugin/tui";
import { useTerminalDimensions } from "@opentui/solid";
import { createEffect, createMemo, createSignal, onCleanup } from "solid-js";
import { Vctx } from "./rpc.ts";

function message(error: unknown): string {
  // RPC errors can be plain objects rather than Error instances.
  return error && typeof error === "object" && "message" in error ? String(error.message) : String(error);
}

export default Plugin.define({
  id: "vctx-tui",
  setup(context) {
    const { ui } = context;
    const rpc = context.client.rpc(Vctx);
    const location = () => context.location ?? context.data.location.default();
    const colors = () => context.theme.text;
    const activeSession = () => {
      const route = ui.router.current();
      return route.type === "session" ? route.sessionID : undefined;
    };
    const [revision, refresh] = createSignal(0);

    // Subscribe once, independently of the lifetime of individual prompt slots.
    const unsubscribe = rpc.events.on("changed", ({ data, location: source }) => {
      if (source.directory !== location().directory || data.sessionID !== activeSession()) return;
      refresh(n => n + 1);
      if (typeof data.notice === "string" && data.notice) ui.toast.show({ message: data.notice, variant: "success" });
    });

    // The SDK validates JSON Schema at runtime but infers unknown for these results.
    function status(sessionID: string, columns: number, signal: AbortSignal) {
      return rpc.status({ sessionID, columns }, { location: location(), signal }) as Promise<{
        line: string;
        details: string;
      }>;
    }

    function Footer(props: { sessionID?: string }) {
      const dimensions = useTerminalDimensions();
      const columns = createMemo(() => Math.max(1, dimensions().width));
      const [line, setLine] = createSignal("");
      const [failed, setFailed] = createSignal(false);
      let previous: string | undefined;
      createEffect(() => {
        const sessionID = props.sessionID;
        if (previous !== sessionID) {
          previous = sessionID;
          setLine("");
          setFailed(false);
        }
        if (!sessionID) return;
        revision();
        const controller = new AbortController();
        const { signal } = controller;
        onCleanup(() => controller.abort());
        status(sessionID, columns(), signal).then(
          status => {
            if (signal.aborted) return;
            setFailed(false);
            setLine(status.line);
          },
          error => {
            if (signal.aborted) return;
            setFailed(true);
            setLine("◇ VCTX · Unavailable");
            ui.toast.show({ title: "VCTX", message: message(error), variant: "error" });
          },
        );
      });

      const parts = createMemo(() => {
        const text = props.sessionID ? line() || "◇ VCTX · Loading…"
          : columns() >= 50 ? "◇ Virtual Context · Ready" : "◇ VCTX · Ready";
        const label = text.startsWith("◇ Virtual Context") ? "◇ Virtual Context" : "◇ VCTX";
        const rest = text.slice(label.length);
        const saved = rest.match(/^ ~[^·]+saved/)?.[0] ?? "";
        return { label, saved, detail: rest.slice(saved.length) };
      });
      return (
        <text height={1} flexShrink={0} wrapMode="none" truncate fg={colors().muted}>
          <span style={{ fg: colors().action.primary.base }}>{parts().label}</span>
          <span style={{ fg: colors().feedback.success.base }}>{parts().saved}</span>
          <span style={{ fg: failed() ? colors().feedback.error.base : colors().muted }}>{parts().detail}</span>
        </text>
      );
    }

    const removeFooter = ui.slot({
      append: "prompt.footer.status",
      render: input => <Footer sessionID={input.sessionID} />,
    });

    let dialog: AbortController | undefined;
    function run(input = "") {
      const action = input.trim().replace(/^\/vctx(?:\s+|$)/, "") || "status";
      if (action !== "status" && action !== "manifest" && action !== "flush") {
        ui.toast.show({ message: "Usage: /vctx [status|manifest|flush]", variant: "warning" });
        return;
      }
      const sessionID = activeSession();
      if (!sessionID) {
        ui.toast.show({ message: "Open a session to use VCTX.", variant: "info" });
        return;
      }

      const controller = new AbortController();
      const options = { location: location(), signal: controller.signal };
      const [body, setBody] = createSignal(action === "flush" ? "Flushing…" : "Loading…");
      const [failed, setFailed] = createSignal(false);
      const title = action === "manifest" ? "Manifest" : action === "flush" ? "Flush" : "Status";
      ui.dialog.show(() => {
        const dimensions = useTerminalDimensions();
        return (
          <box paddingX={2} gap={1}>
            <text fg={colors().action.primary.base}>◇ VCTX · {title}</text>
            <scrollbox focused scrollX={false} maxHeight={Math.max(1, dimensions().height - 10)}>
              <text wrapMode="word" flexShrink={0} fg={failed() ? colors().feedback.error.base : colors().base}>
                {body()}
              </text>
            </scrollbox>
            <text fg={colors().muted}>↑↓ scroll · esc close</text>
          </box>
        );
      }, () => {
        controller.abort();
        if (dialog === controller) dialog = undefined;
      });
      dialog = controller;
      ui.dialog.set({ size: "large" });

      const result = action === "status"
        ? status(sessionID, Math.max(1, context.renderer.width), options.signal).then(response => response.details)
        : rpc[action]({ sessionID }, options).then(response => (response as { text: string }).text);
      result.then(
        text => {
          if (!options.signal.aborted) setBody(text);
        },
        error => {
          if (options.signal.aborted) return;
          setFailed(true);
          setBody(message(error));
        },
      );
    }

    context.keymap.layer(() => ({
      // The palette switches to modal input before looking up reachable commands.
      mode: "global",
      commands: [
        {
          id: "vctx.status", title: "Show VCTX status", group: "VCTX", palette: true,
          description: "Virtual context: status, manifest, or flush",
          slash: { name: "vctx", arguments: true }, run,
        },
        { id: "vctx.manifest", title: "Show VCTX manifest", group: "VCTX", palette: true, run: () => run("manifest") },
        { id: "vctx.flush", title: "Flush VCTX", group: "VCTX", palette: true, run: () => run("flush") },
      ],
    }));

    return () => {
      unsubscribe();
      removeFooter();
      if (dialog) ui.dialog.clear();
    };
  },
});
