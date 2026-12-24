# SuperVRAM chat

A local chat UI for the models downloaded in this project, with a picker between all of them, an optional
**Tiered (SuperVRAM)** mode that runs this project's own VRAM+RAM+SSD expert cache instead of a plain load, and a
reasoning-effort control. No third-party dependencies (Python stdlib backend + a static HTML/JS page). With a local
model nothing leaves this machine; the optional remote Kimi model below is the one exception.

## Run it

```bash
python3 chat/server.py --port 8788
```

or, inside this app, `preview_start` with name `svram-chat` (configured in `../../.claude/launch.json`). Then open
http://localhost:8788.

## Long coding sessions with Kimi K3.1 Pro (1M context)

K3.1 Pro is far too large for this project's hardware, so it runs as a remote backend:

```bash
export KIMI_API_KEY=sk-...        # from platform.kimi.ai
python3 chat/server.py --port 8788
```

Pick **kimi-k3.1-pro** in the model list, switch to **Coding agent**, choose a workspace, and describe the task. The
line under the input box shows the step, context used, share of the prompt served from cache, and approximate cost.

| Variable | Default | Purpose |
|---|---|---|
| `KIMI_API_KEY` / `MOONSHOT_API_KEY` | none | Stays in `server.py`; never sent to the browser |
| `KIMI_BASE_URL` | `https://api.moonshot.ai/v1` | Any OpenAI-compatible server hosting the model |
| `KIMI_MODEL` | `kimi-k3.1-pro` | Model name to request |
| `KIMI_CONTEXT_TOKENS` | `1048576` | Lower it to match a self-hosted server, or to cap cost |
| `KIMI_CACHE_TTL` | provider default (5 min) | `1h` keeps the cache through slow diff reviews, at twice the write price |

How it differs from the local-model path:

- **Append-only prompt** (`context_manager/append_only.py`). `ContextManager` rebuilds the prompt every turn to fit a
  small window. Here each request extends the last one exactly, so the provider's prefix cache covers nearly all of it
  (cached input costs a tenth of uncached). At 85% of the limit the oldest tool results are cut down once to reach 50%,
  then it is append-only again. User messages are never removed.
- **Up to 200 steps per message** instead of 8. Rate limits, overload and dropped connections are retried.
- **Saved after every step**, including compaction state. Reopen the chat from History and say "continue" to resume.
- **Credential files are withheld**: `.env`, private keys and similar names cannot be read or searched while the remote
  model is active. This matches file names only; a secret inside an ordinary source file is still sent.

Every edit waits for your approval, so a run pauses at each diff. For unattended runs, turn on **Auto-approve edits**
under the workspace folder (works with local models too). Commit first: there is no undo in the UI. It is off after every
page reload or folder change, and files that can make other tools run commands (`.git`, `.github`, `.husky`, `.vscode`,
`.idea`, `.claude`) or that look like credentials always wait for you.

## Who can reach this server

Only a browser on this machine. It has no login and can read and write your files, so it listens on `127.0.0.1` and
refuses requests made by other websites. To use it from another device, forward the port over SSH:
`ssh -L 8788:localhost:8788 -L 8090:localhost:8090 you@this-machine`, then open http://localhost:8788 there.

## How it's built

Two processes:

- **`chat/server.py`** (port 8788, this repo's code): lists the `.gguf` files under `~/models` (or `$SUPERVRAM_MODELS`),
  and — since only one large model fits in 24 GB of VRAM at a time — manages a single `llama-server` child process,
  stopping and restarting it whenever a different model or mode is picked. It does **not** proxy local chat traffic; it only
  answers `GET /api/models`, `GET /api/status`, and `POST /api/select {model_id, mode}`.
- **`llama-server`** (port 8090, upstream llama.cpp, built as part of this project's normal CUDA build): the real
  OpenAI-compatible inference backend. The frontend talks to it **directly** (its CORS is open by default) for
  `/v1/chat/completions`, so streaming just works without `chat/server.py` needing to relay bytes.

`chat/index.html` is the whole frontend: model list, mode toggle, reasoning controls, message list, and a `fetch` +
`ReadableStream` reader that parses the OpenAI-style `data: {...}` SSE stream itself.

### Model launch and automatic fallback

For MoE models (name contains `A3B`), two launch recipes:

| Mode | What it runs |
|---|---|
| Fast | `-ngl 999` (whole model on GPU) as a first try |
| **Tiered** | `-ngl 999 --moe-expert-storage cache --moe-expert-cache-size 14336 --moe-expert-direct-io` — this project's classic expert slot cache, the same flags used throughout `results/overnight/` |

For the dense model(s), just `-ngl 999`.

Since not every model fits at the first attempt on this GPU (e.g. a 29 GB Q8_0 file alone exceeds 24 GB of VRAM), each
mode has a short fallback ladder (in `chat/server.py`: `MOE_FAST_LADDER`, `MOE_TIERED_LADDER`, `DENSE_LADDER`) that
tries progressively more CPU/cache offload until one boots without an early crash (the signature of running out of
VRAM). The UI's loading overlay shows which configuration it's currently trying.

### Reasoning control

`llama-server --reasoning-format deepseek` puts the model's thinking trace in a separate `message.reasoning_content`
field instead of leaving `<think>` tags inline, so the frontend can render it as a collapsed, expandable section above
each answer without parsing tags itself. The effort level (`low`/`medium`/`high`/`xhigh`) is sent per-request as the
OpenAI-compatible `reasoning_effort` field in the chat-completions body — a real `llama-server` parameter passed to
the model's own chat template, not a UI-side prompt hack — and `reasoning_effort: "none"` when the Thinking toggle is
off. This is still a **soft, model-level control**: the model decides how much to actually think, not a hard token cap.

## A bug found while building this, worth knowing about

Rapid, overlapping `POST /api/select` calls (e.g. clicking a model card and then the mode toggle within about a
second) used to corrupt the result: two background threads raced over the same `llama-server` child-process handle,
each one's `stop_current()` capable of killing the other's just-started process — every attempt looked like it failed
even when the first one actually would have worked. Fixed with a monotonically increasing "generation" counter
(`bump_gen`/`is_current` in `chat/server.py`): a new `/api/select` call always wins, and a superseded request's
background thread notices within about a second (it polls `is_current()` in its own health-check loop, not just once
at the start) and gives up cleanly instead of fighting over the process or the reported status.

## What this does not do

- **No image generation.** None of the downloaded models are diffusion/image models; they're text-generation LLMs.
- **No image understanding either, yet.** The uncensored dense model's upstream repo ships a separate
  `mmproj-*.gguf` vision-adapter file that would enable it, but that file has not been downloaded — the chat UI has
  no vision input today. Downloading it and wiring `--mmproj` into `chat/server.py`'s launch command would be a
  follow-up, not a large change.
- **Local context is fixed per model**: 32768 tokens (`CTX_SIZE_DEFAULT` in `chat/server.py`), with larger values for
  the models listed in `CTX_SIZE_OVERRIDES`.

## Where everything lives

`chat/server.py` (orchestrator), `chat/index.html` (frontend), log of the currently-running `llama-server`:
`/tmp/claude-1000/chat-llama-server.log`. Models come from `~/models/*.gguf` — see `../results/overnight/` for how
each one was downloaded and what it's for.
