"""Append-only context assembly, for prefix caching (local models and Kimi K3.1 Pro).

ContextManager re-selects and re-summarizes the prompt every turn. Any change near the front
throws away the cached prefix: a local model reprocesses the whole prompt before every agent step,
and a remote provider bills all of it at 10x the cached price. So here the history is sent
verbatim, and every request extends the previous one byte for byte.

Only when the prompt nears the limit is it compacted, once, well below the trigger, after which it
is append-only again. The compaction is two indexes into the append-only history, so the caller can
save it with the conversation and get the identical prompt back after a restart:

  elide_before  tool results before this index become a one-line placeholder
  drop_before   assistant/tool messages before this index are left out (user messages never are)

Assistant messages are kept or dropped whole because the model requires its reasoning_content back.
"""
from __future__ import annotations

import json
import math

from .manager import ContextOverflowPrevented

TRIGGER_RATIO = 0.85
TARGET_RATIO = 0.50
KEEP_RECENT_MESSAGES = 12
ELIDE_MIN_CHARS = 400
DEFAULT_CHARS_PER_TOKEN = 3.0  # until the first response reports real usage


def _size(message: dict) -> int:
    return len(json.dumps(message, ensure_ascii=False))


def _elided(message: dict) -> dict:
    content = str(message.get("content", ""))
    if len(content) < ELIDE_MIN_CHARS:
        return message
    return {**message, "content": f"[{len(content)} characters of earlier tool output removed to free context. Run the tool again if you need it.]"}


def _dropped_note(dropped: list[dict]) -> dict:
    paths: dict[str, None] = {}
    for message in dropped:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") in {"write_file", "edit_file"}:
                try:
                    paths[str(json.loads(function.get("arguments") or "{}")["path"])] = None
                except (ValueError, KeyError, TypeError):
                    pass
    text = f"[Automatic note: {len(dropped)} earlier assistant and tool messages were removed to free context."
    if paths:
        text += " Edits were proposed in them for: " + ", ".join(paths) + ". Read those files for their current state."
    return {"role": "user", "content": text + "]"}


def _render(messages: list[dict], elide_before: int, drop_before: int) -> list[dict]:
    dropped = [m for m in messages[:drop_before] if m.get("role") in {"assistant", "tool"}]
    out: list[dict] = []
    noted = False
    for index, message in enumerate(messages):
        role = message.get("role")
        if index < drop_before and role in {"assistant", "tool"}:
            if not noted:
                out.append(_dropped_note(dropped))
                noted = True
        elif index < elide_before and role == "tool":
            out.append(_elided(message))
        else:
            out.append(message)
    return out


def _group_boundary(messages: list[dict], index: int) -> int:
    """Never separate tool results from the assistant message that called them."""
    while 0 < index < len(messages) and messages[index].get("role") == "tool":
        index += 1
    return index


def assemble_append_only(messages: list[dict], prompt_limit_tokens: int, compaction: dict | None = None,
                         chars_per_token: float | None = None) -> dict:
    count = len(messages)
    state = compaction or {}
    elide_before = min(count, max(0, int(state.get("elide_before") or 0)))
    drop_before = _group_boundary(messages, min(count, max(0, int(state.get("drop_before") or 0))))
    ratio = min(8.0, max(1.0, float(chars_per_token or DEFAULT_CHARS_PER_TOKEN)))

    def chars(elide: int, drop: int) -> int:
        return sum(map(_size, _render(messages, elide, drop)))

    total = chars(elide_before, drop_before)
    compacted = total / ratio > prompt_limit_tokens * TRIGGER_RATIO
    if compacted:
        target = prompt_limit_tokens * TARGET_RATIO * ratio
        recent = max(0, count - KEEP_RECENT_MESSAGES)
        # Oldest tool results first: they are the bulk of a coding session and can be re-read.
        while total > target and elide_before < recent:
            message = messages[elide_before]
            if message.get("role") == "tool" and elide_before >= drop_before:
                total -= _size(message) - _size(_elided(message))
            elide_before += 1
        while total > target and drop_before < recent:
            message = messages[drop_before]
            if message.get("role") in {"assistant", "tool"}:
                total -= _size(_elided(message) if message["role"] == "tool" and drop_before < elide_before else message)
            drop_before += 1
        drop_before = _group_boundary(messages, drop_before)
        total = chars(elide_before, drop_before)
        # A small window can overflow on the recent messages alone. Give those up one at a time as
        # well, but never the newest message, which the model has not seen yet.
        while total / ratio > prompt_limit_tokens and elide_before < count - 1:
            elide_before += 1
            total = chars(elide_before, drop_before)
        if total / ratio > prompt_limit_tokens:
            raise ContextOverflowPrevented(
                f"about {math.ceil(total / ratio)} tokens remain after compaction, prompt limit is {prompt_limit_tokens}; start a new chat")
    return {
        "messages": _render(messages, elide_before, drop_before),
        "estimated_tokens": math.ceil(total / ratio),
        "prompt_chars": total,
        "prompt_limit_tokens": prompt_limit_tokens,
        "compaction": {"elide_before": elide_before, "drop_before": drop_before},
        "compacted": compacted,
    }
