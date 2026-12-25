#!/usr/bin/env python3
"""Find the fastest llama-server settings for a model on this machine and save them for the chat UI.

    python3 chat/tune.py Qwen3-30B-A3B-Q8_0.gguf                 # Tiered mode
    python3 chat/tune.py Qwen3.6-35B-A3B-Q4_K_M.gguf --mode fast

Stop the chat server first: both use the same port and the GPU. Each candidate is started with the
context size the UI uses and given the same agent-like work: a long prompt of source code, then a
request to repeat part of it with a small change (edit) and one to explain it (new text). Candidates
are ranked by the time of a typical agent step: NEW_TOKENS of new prompt plus OUT_TOKENS of output,
half edit and half new text.
"""
import argparse
import json
import sys
import urllib.request

import launch_config
import server

NEW_TOKENS, OUT_TOKENS = 3000, 500


def complete(messages, max_tokens):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none"}
    request = urllib.request.Request(f"http://127.0.0.1:{server.CHAT_PORT}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as response:
        reply = json.load(response)
    return reply["choices"][0]["message"].get("content") or "", reply["timings"]


def measure(ctx_size):
    # About half the window of real source text, at roughly 3 characters per token.
    source = "\n".join(p.read_text(errors="replace") for p in sorted(server.ROOT.rglob("*.py")) + [server.ROOT / "index.html"])
    source = source[:min(ctx_size // 2, 20000) * 3]
    messages = [{"role": "user", "content": source + "\n\nReply with OK."}]
    reply, prefill = complete(messages, 8)
    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content":
                 "Repeat the first 60 lines of the code above exactly, but rename every variable called `path` to `location`."}]
    text, edit = complete(messages, OUT_TOKENS)
    messages[-1] = {"role": "user", "content": "Explain in plain prose, without quoting code, how the code above works and how you would improve it."}
    _, new = complete(messages, OUT_TOKENS)
    prompt_tps, edit_tps, new_tps = prefill["prompt_per_second"], edit["predicted_per_second"], new["predicted_per_second"]
    return text, {"prompt_tps": round(prompt_tps, 1), "edit_tps": round(edit_tps, 1), "new_text_tps": round(new_tps, 1),
            "step_s": round(NEW_TOKENS / prompt_tps + OUT_TOKENS / 2 / edit_tps + OUT_TOKENS / 2 / new_tps, 2)}


def same_start(a, b, chars=200):
    """Drafting must not change what a greedy model writes. Rounding can flip a late token, never the start."""
    return a[:chars] == b[:chars]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="file name in the models directory")
    ap.add_argument("--mode", choices=("fast", "tiered", "turbo"), default="tiered")
    args = ap.parse_args()
    model = next((m for m in server.list_models() if m["id"] == args.model), None)
    if model is None:
        sys.exit(f"{args.model} not found in {server.MODELS_DIR}")
    if server.health_ok():
        sys.exit(f"something is already serving on port {server.CHAT_PORT}; stop the chat server first")
    ctx_size = server.ctx_size_for(args.model)
    ladder = launch_config.candidates(model["kind"], args.mode, model["size_gib"], launch_config.available_ram_gib())
    results, generation = [], server.bump_gen()

    def trial(flags, reference=None):
        print(f"{' '.join(flags)}\n    ", end="", flush=True)
        try:
            with open(server.LOG_PATH, "a") as log:
                status = server.try_launch(model["path"], ctx_size, flags, log, generation)
            if status != "ready":
                return print(f"did not start ({status})")
            text, result = measure(ctx_size)
            print(f"prompt {result['prompt_tps']} tok/s, edit {result['edit_tps']} tok/s, new text {result['new_text_tps']} tok/s, typical step {result['step_s']} s")
            if reference is not None and not same_start(text, reference):
                return print("    REJECTED: drafting changed the output. Please report this; the settings above stay in use.")
            results.append((result["step_s"], flags, result, text))
        except (OSError, KeyError, ValueError, ZeroDivisionError) as e:
            print(f"failed while running: {e}")
        finally:
            server.stop_current()

    server.Path(server.LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    for flags in ladder:
        trial(flags)
        # Within one kind of placement, later entries only move more work off the GPU.
        if len(results) >= 2 and args.mode == "fast":
            break
    if not results:
        sys.exit(f"no configuration started; see {server.LOG_PATH}")
    _, fastest, _, text = min(results, key=lambda r: r[0])
    trial(fastest + launch_config.speculate(fastest), reference=text)
    _, best, result, _ = min(results, key=lambda r: r[0])
    launch_config.save_tuned(args.model, args.mode, best, result)
    print(f"\nsaved for {args.mode} mode: {' '.join(best)}")


if __name__ == "__main__":
    main()
