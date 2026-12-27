# VCTX for Pi

VCTX moves older turns to local storage so Pi can retrieve the original tool output without sending it on every request. Recent turns and user messages stay in the prompt. Archiving does not require a model call.

## Install

```sh
pi install npm:pi-vctx
```

Restart Pi and run `/vctx status`. To update, run `pi update npm:pi-vctx` and restart Pi.

Using Oh My Pi? Follow the [OMP marketplace instructions](https://github.com/nethangabrielb/vctx#installing-in-omp) instead. Avoid loading two copies.

## Check an archive

- `/vctx status` shows how much context is in use and why folding may be waiting. If folding is paused, include `read_ref` in Pi’s active tools.
- `/vctx flush` archives eligible older turns now. The most recent turns stay in the prompt.
- `/vctx manifest` lists archived results. Ask Pi to retrieve a specific line from a result with `read_ref`, for example: “Show line 42 of obs_001.”

Archives can contain source code and tool output. Keep the archive directory (by default `~/.pi/agent/vctx/`) when resuming sessions. Set `VCTX_STORAGE_ROOT` to change it.

[Watch the 36-second demo](https://vctx.nethangabrielb.dev/launch/vctx.mp4) · [Configuration](https://github.com/nethangabrielb/vctx#configuration) · [Report an issue](https://github.com/nethangabrielb/vctx/issues)
