"""Coding-agent tools for SuperVRAM chat: read/list/search/propose-write/propose-edit, all hard-sandboxed to a
chosen workspace folder. No shell/command execution tool exists here by design -- the blast radius
of an arbitrary-command tool is a different risk category than file read/write, and the user asked
for it to be left out. Writes are never applied directly: write_file/edit_file only stage a diff; the actual
write happens through apply_write, called only after the person approves it in the UI, either one
diff at a time or by turning on auto-approve, which never covers paths in needs_manual_review.
"""
import difflib
import fnmatch
import os
from pathlib import Path

MAX_READ_CHARS = 60_000       # keep a single file read within a reasonable prompt budget
MAX_SEARCH_MATCHES = 150
SKIP_DIR_NAMES = {
    ".git", "node_modules", "__pycache__", "build", "build-3090", "build-supervram",
    ".venv", "venv", ".pytest_cache", "dist", "target", ".cache",
}
SKIP_SUFFIXES = {
    ".gguf", ".bin", ".so", ".o", ".a", ".pyc", ".png", ".jpg", ".jpeg", ".gif", ".ico",
    ".pdf", ".zip", ".tar", ".gz", ".woff", ".woff2", ".ttf", ".svg",
}

# Not readable while a remote model is active: tool results are sent to that provider.
SENSITIVE_NAMES = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*",
    ".netrc", ".npmrc", ".pypirc", "*secret*", "*credential*",
)

# Files here can make git, an editor or CI run commands later, so an unattended write to them
# would amount to the command execution this agent is deliberately not given.
MANUAL_REVIEW_DIRS = {".git", ".github", ".husky", ".vscode", ".idea", ".claude"}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories at a path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace root. Use \".\" for the root."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file's contents from the workspace. Long files are cut off with a note "
                "giving the line to continue from; pass it as start_line to read on."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace root."},
                    "start_line": {"type": "integer", "description": "First line to read, counted from 1. Defaults to 1."},
                    "end_line": {"type": "integer", "description": "Last line to read, inclusive. Defaults to the end of the file."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for a text query across files in the workspace (case-insensitive substring match). Returns matching lines with file paths and line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string", "description": "Subdirectory to search within, relative to the workspace root. Defaults to the whole workspace."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Propose creating a new file or overwriting an existing one with the given full "
                "content. This does NOT write to disk -- it stages the change as a diff for the "
                "person to review and approve or reject in the UI. Always pass the file's complete "
                "new content, not a partial patch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace root."},
                    "content": {"type": "string", "description": "The full new content of the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Propose replacing one exact piece of text in an existing file. Prefer this over "
                "write_file for small changes to a long file. Like write_file, it stages a diff for "
                "the person to approve or reject and does not write to disk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace root."},
                    "old_string": {"type": "string", "description": "Exact text to replace, including whitespace. Must occur exactly once in the file."},
                    "new_string": {"type": "string", "description": "Text to put in its place."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
]


class SandboxError(Exception):
    pass


def safe_path(workspace_root: str, rel_path: str) -> Path:
    """Resolve rel_path against workspace_root and refuse anything that escapes it (via "..",
    an absolute path, or a symlink pointing outside). Raises SandboxError rather than returning
    a possibly-unsafe path."""
    base = Path(workspace_root).resolve()
    rel_path = rel_path or "."
    candidate = (base / rel_path) if not os.path.isabs(rel_path) else Path(rel_path)
    target = candidate.resolve()
    if target != base and base not in target.parents:
        raise SandboxError(f"'{rel_path}' resolves outside the selected workspace folder")
    return target


def is_sensitive(p: Path) -> bool:
    return any(fnmatch.fnmatch(p.name.lower(), pattern) for pattern in SENSITIVE_NAMES)


def needs_manual_review(workspace_root: str, target: Path) -> bool:
    """target must already be resolved by safe_path, so a symlink cannot disguise it."""
    parts = target.relative_to(Path(workspace_root).resolve()).parts
    return is_sensitive(target) or any(part.lower() in MANUAL_REVIEW_DIRS for part in parts)


def _skip(p: Path) -> bool:
    return any(part in SKIP_DIR_NAMES for part in p.parts) or p.suffix.lower() in SKIP_SUFFIXES


def tool_list_dir(workspace_root: str, path: str = ".") -> dict:
    try:
        p = safe_path(workspace_root, path)
    except SandboxError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"'{path}' does not exist"}
    if not p.is_dir():
        return {"error": f"'{path}' is not a directory"}
    lines = []
    try:
        for c in sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            if c.name in SKIP_DIR_NAMES:
                continue
            lines.append(("DIR  " if c.is_dir() else "FILE ") + c.name)
    except PermissionError:
        return {"error": f"permission denied reading '{path}'"}
    return {"result": "\n".join(lines) if lines else "(empty directory)"}


def tool_read_file(workspace_root: str, path: str, start_line=None, end_line=None, remote: bool = False,
                   max_chars: int = MAX_READ_CHARS) -> dict:
    try:
        p = safe_path(workspace_root, path)
    except SandboxError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"'{path}' does not exist"}
    if not p.is_file():
        return {"error": f"'{path}' is not a file"}
    if remote and (is_sensitive(p) or is_sensitive(Path(path))):
        return {"error": f"'{path}' looks like it holds credentials, so it is not sent to a remote model"}
    try:
        text = p.read_text(errors="replace")
    except Exception as e:
        return {"error": f"could not read '{path}': {e}"}
    lines = text.splitlines(keepends=True)
    try:
        first = max(1, int(start_line or 1))
        last = min(len(lines), int(end_line or len(lines)))
    except (TypeError, ValueError):
        return {"error": "start_line and end_line must be integers"}
    if lines and first > len(lines):
        return {"error": f"start_line {first} is past the end of '{path}' ({len(lines)} lines)"}
    chunk = "".join(lines[first - 1:last])
    if len(chunk) > max_chars:
        # Cut at a line end so the next read resumes exactly there. A single line longer than the
        # whole limit has no line end to cut at, so it is cut mid-line.
        kept = chunk[:max_chars]
        kept = kept[:kept.rfind("\n") + 1] or kept
        next_line = first + len(kept.splitlines())
        chunk = kept + f"\n... [truncated; file has {len(lines)} lines, {len(text)} characters. Continue with start_line={next_line}]"
    return {"result": chunk}


def tool_search_files(workspace_root: str, query: str, path: str = ".", remote: bool = False) -> dict:
    try:
        p = safe_path(workspace_root, path)
    except SandboxError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"'{path}' does not exist"}
    matches = []
    q = query.lower()
    try:
        for f in p.rglob("*"):
            if len(matches) >= MAX_SEARCH_MATCHES:
                break
            if not f.is_file() or _skip(f):
                continue
            if remote and (is_sensitive(f) or is_sensitive(f.resolve())):
                continue
            try:
                for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                    if q in line.lower():
                        rel = f.relative_to(Path(workspace_root).resolve())
                        matches.append(f"{rel}:{i}: {line.strip()[:200]}")
                        if len(matches) >= MAX_SEARCH_MATCHES:
                            break
            except Exception:
                continue
    except PermissionError:
        return {"error": f"permission denied searching '{path}'"}
    if not matches:
        return {"result": "no matches"}
    suffix = f"\n... (capped at {MAX_SEARCH_MATCHES} matches)" if len(matches) >= MAX_SEARCH_MATCHES else ""
    return {"result": "\n".join(matches) + suffix}


def tool_write_file_stage(workspace_root: str, path: str, content: str) -> dict:
    """Stage a write for review -- never touches disk. Returns the diff and everything the UI
    needs to show an approve/reject prompt and, on approval, call apply_write with the same path
    and content."""
    try:
        p = safe_path(workspace_root, path)
    except SandboxError as e:
        return {"error": str(e)}
    is_new = not p.exists()
    old_text = "" if is_new else p.read_text(errors="replace")
    diff = "\n".join(difflib.unified_diff(
        old_text.splitlines(), content.splitlines(),
        fromfile=("/dev/null" if is_new else path), tofile=path, lineterm="",
    ))
    if not diff:
        diff = "(no changes -- new content is identical to the current file)"
    return {
        "result": "Change staged for review; not written to disk yet.",
        "diff": diff,
        "path": path,
        "content": content,
        "is_new": is_new,
        "manual_review": needs_manual_review(workspace_root, p),
    }


def tool_edit_file_stage(workspace_root: str, path: str, old_string: str, new_string: str) -> dict:
    """Stage a single exact replacement, in the same shape tool_write_file_stage returns."""
    try:
        p = safe_path(workspace_root, path)
    except SandboxError as e:
        return {"error": str(e)}
    if not p.is_file():
        return {"error": f"'{path}' is not an existing file; use write_file to create it"}
    if not old_string:
        return {"error": "old_string must not be empty"}
    try:
        # Strict decode and no newline translation: the whole file is written back, so a lossy
        # read would corrupt the parts this edit does not touch.
        with open(p, encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as e:
        return {"error": f"could not read '{path}' as UTF-8 text: {e}"}
    if "\r\n" in text and "\r\n" not in old_string:
        old_string, new_string = old_string.replace("\n", "\r\n"), new_string.replace("\n", "\r\n")
    found = text.count(old_string)
    if found != 1:
        return {"error": f"old_string occurs {found} times in '{path}'; it must occur exactly once"}
    return tool_write_file_stage(workspace_root, path, text.replace(old_string, new_string))


def tool_apply_write(workspace_root: str, path: str, content: str) -> dict:
    """Actually writes to disk. Only ever called from the UI's Approve action, never directly
    from a model tool call."""
    try:
        p = safe_path(workspace_root, path)
    except SandboxError as e:
        return {"error": str(e)}
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:  # keep the staged line endings
            f.write(content)
    except Exception as e:
        return {"error": f"failed to write '{path}': {e}"}
    return {"result": f"wrote {len(content)} characters to '{path}'"}


# remote=True: the result will be sent to a remote provider, so credential files are withheld.
DISPATCH = {
    "list_dir": lambda root, args, remote=False, max_chars=MAX_READ_CHARS: tool_list_dir(root, args.get("path", ".")),
    "read_file": lambda root, args, remote=False, max_chars=MAX_READ_CHARS: tool_read_file(
        root, args.get("path", ""), args.get("start_line"), args.get("end_line"), remote, max_chars),
    "search_files": lambda root, args, remote=False, max_chars=MAX_READ_CHARS: tool_search_files(
        root, args.get("query", ""), args.get("path", "."), remote),
    "write_file": lambda root, args, remote=False, max_chars=MAX_READ_CHARS: tool_write_file_stage(
        root, args.get("path", ""), args.get("content", "")),
    "edit_file": lambda root, args, remote=False, max_chars=MAX_READ_CHARS: tool_edit_file_stage(
        root, args.get("path", ""), args.get("old_string", ""), args.get("new_string", "")),
}
