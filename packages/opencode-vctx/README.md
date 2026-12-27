# VCTX for OpenCode

VCTX archives older turns on disk and lets OpenCode fetch exact tool output when needed. The prompt footer shows estimated token savings and folded outputs. OpenCode keeps its original conversation and still handles native compaction.

## Install

Upgrading from the OpenCode plugin in `pi-vctx@0.6.0`? [Remove the old plugin first](https://github.com/nethangabrielb/vctx#installing-in-opencode). Keep the archive and plugin storage.

```sh
opencode plugin add opencode-vctx
```

Restart OpenCode, open a session and run `/vctx status`. The package includes the server plugin and terminal UI. No Pi installation is required.

## Use the archive

- `/vctx status` shows savings, retrievals and cache reuse when available.
- `/vctx flush` archives eligible older turns while keeping recent work in the prompt.
- `/vctx manifest` lists archived results. Ask OpenCode to retrieve a result or a line range with `read_ref`. Agents without this tool keep the original prompt.

Archived tool output stays under `$XDG_DATA_HOME/opencode/vctx` (default `~/.local/share/opencode/vctx`). Set `VCTX_STORAGE_ROOT` to change the directory. Keep OpenCode’s plugin storage as well: it holds the checkpoints for resumed sessions.

To update, run `opencode plugin update opencode-vctx` and restart OpenCode.

[Watch the 36-second demo](https://vctx.nethangabrielb.dev/launch/vctx.mp4) · [Configuration](https://github.com/nethangabrielb/vctx#configuration) · [Report an issue](https://github.com/nethangabrielb/vctx/issues)
