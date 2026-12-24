"""Kimi K3.1 Pro as a remote backend for the chat UI.

The browser never sees the API key: it posts to /api/remote/chat/completions on this server, which
adds the key and relays the SSE stream. Works against Moonshot's API or any OpenAI-compatible
server hosting the model (set KIMI_BASE_URL, and KIMI_CONTEXT_TOKENS to what that server allows).

Environment:
  KIMI_API_KEY          (or MOONSHOT_API_KEY) required for Moonshot's API
  KIMI_BASE_URL         default https://api.moonshot.ai/v1
  KIMI_MODEL            default kimi-k3.1-pro
  KIMI_CONTEXT_TOKENS   default 1048576
  KIMI_CACHE_TTL        "1h" keeps the prompt cached longer between steps, at 2x the write price
"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

REMOTE_MODEL_ID = "remote:kimi"
DEFAULT_BASE_URL = "https://api.moonshot.ai/v1"
DEFAULT_MODEL = "kimi-k3.1-pro"
DEFAULT_CONTEXT_TOKENS = 1_048_576
MAX_OUTPUT_TOKENS = 131_072  # K3.1 Pro's own default; thinking counts against it
READ_TIMEOUT_S = 600         # longest silence tolerated between streamed chunks
# K3.1 Pro always thinks and accepts only these three levels.
EFFORT = {"none": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
# Everything else is dropped: sampling parameters are fixed for this model.
PASSTHROUGH = ("messages", "tools", "tool_choice")


def _env(name, default=""):
    return os.environ.get(name, "").strip() or default


def api_key():
    return _env("KIMI_API_KEY") or _env("MOONSHOT_API_KEY")


def base_url():
    return _env("KIMI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def context_tokens():
    return int(_env("KIMI_CONTEXT_TOKENS", str(DEFAULT_CONTEXT_TOKENS)))


def output_tokens():
    return min(MAX_OUTPUT_TOKENS, context_tokens() // 4)


def prompt_limit_tokens():
    return context_tokens() - output_tokens()


def is_configured():
    return bool(api_key()) or base_url() != DEFAULT_BASE_URL


def model_entry():
    model = _env("KIMI_MODEL", DEFAULT_MODEL)
    pricing = None
    if base_url() == DEFAULT_BASE_URL and model == DEFAULT_MODEL:
        # USD per million tokens. Uncached input is billed as a cache write.
        pricing = {"input": 4.0 if _env("KIMI_CACHE_TTL") == "1h" else 2.0, "cached": 0.2, "output": 10.0}
    return {"id": REMOTE_MODEL_ID, "name": model, "kind": "remote", "size_gib": None,
            "ctx_size": context_tokens(), "configured": is_configured(),
            "host": urllib.parse.urlparse(base_url()).hostname, "pricing": pricing}


def build_request(body):
    out = {k: body[k] for k in PASSTHROUGH if body.get(k)}
    out.update(model=_env("KIMI_MODEL", DEFAULT_MODEL), stream=True,
               stream_options={"include_usage": True},
               max_completion_tokens=output_tokens(),
               reasoning_effort=EFFORT.get(body.get("reasoning_effort"), "max"))
    if _env("KIMI_CACHE_TTL"):
        out["prompt_cache_options"] = {"ttl": _env("KIMI_CACHE_TTL")}
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would forward the Authorization header to whatever host a redirect names."""

    def redirect_request(self, *a, **kw):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def open_stream(body):
    """Returns the open upstream response. Raises urllib.error.HTTPError on a non-2xx status."""
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key():
        headers["Authorization"] = f"Bearer {api_key()}"
    req = urllib.request.Request(base_url() + "/chat/completions", method="POST", headers=headers,
                                 data=json.dumps(build_request(body)).encode())
    return _opener.open(req, timeout=READ_TIMEOUT_S)


def is_local_request(client_ip, headers):
    """The relay spends the owner's API credit, and this server listens on every interface, so
    accept only this machine's own browser: loopback peer, loopback Host (blocks DNS rebinding),
    and a same-origin Origin (blocks other websites)."""
    if client_ip not in ("127.0.0.1", "::1"):
        return False
    host = headers.get("Host", "")
    if urllib.parse.urlparse("//" + host).hostname not in ("localhost", "127.0.0.1", "::1"):
        return False
    origin = headers.get("Origin")
    return origin is None or urllib.parse.urlparse(origin).netloc == host
