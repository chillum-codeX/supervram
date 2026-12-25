from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent_tools
import server
from context_manager import ContextOverflowPrevented, assemble_append_only


def session(steps, tool_chars=3000, text="ok"):
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "build the thing"}]
    for i in range(steps):
        arguments = json.dumps({"path": f"f{i}.py"})
        messages.append({"role": "assistant", "content": text, "reasoning_content": f"thought {i}",
                         "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "edit_file", "arguments": arguments}}]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * tool_chars})
    return messages


class AppendOnlyTests(unittest.TestCase):
    def assert_protocol_intact(self, messages):
        for index, message in enumerate(messages):
            if message["role"] == "tool":
                self.assertEqual(messages[index - 1]["tool_calls"][0]["id"], message["tool_call_id"])
            if message.get("tool_calls"):
                self.assertEqual(messages[index + 1]["role"], "tool")

    def test_below_trigger_is_verbatim(self):
        messages = session(20)
        result = assemble_append_only(messages, 1_000_000)
        self.assertEqual(result["messages"], messages)
        self.assertFalse(result["compacted"])

    def test_long_run_rarely_breaks_the_prefix(self):
        state, previous, breaks = None, [], 0
        for steps in range(1, 400):
            result = assemble_append_only(session(steps), 50_000, state)
            self.assertLessEqual(result["estimated_tokens"], 50_000)
            self.assert_protocol_intact(result["messages"])
            if result["messages"][:len(previous)] != previous:
                breaks += 1
                self.assertTrue(result["compacted"])
            state, previous = result["compaction"], result["messages"]
        self.assertGreater(breaks, 0)
        self.assertLess(breaks, 25)

    def test_saved_state_reproduces_the_prompt(self):
        messages = session(60)
        first = assemble_append_only(messages, 50_000)
        self.assertTrue(first["compacted"])
        again = assemble_append_only(messages, 50_000, json.loads(json.dumps(first["compaction"])))
        self.assertFalse(again["compacted"])
        self.assertEqual(again["messages"], first["messages"])

    def test_dropping_keeps_user_messages_and_names_edited_files(self):
        messages = session(200, tool_chars=10, text="y" * 2000)
        result = assemble_append_only(messages, 50_000)
        self.assertGreater(result["compaction"]["drop_before"], 0)
        self.assert_protocol_intact(result["messages"])
        self.assertIn({"role": "user", "content": "build the thing"}, result["messages"])
        self.assertIn("f0.py", result["messages"][2]["content"])

    def test_state_shifted_by_a_mode_switch_leaves_no_orphan_results(self):
        messages = session(10)
        for drop in range(len(messages) + 3):
            result = assemble_append_only(messages, 1_000_000, {"elide_before": 0, "drop_before": drop})
            self.assert_protocol_intact(result["messages"])

    def test_measured_ratio_moves_the_trigger(self):
        messages = session(40)
        self.assertFalse(assemble_append_only(messages, 50_000, None, 4.0)["compacted"])
        self.assertTrue(assemble_append_only(messages, 50_000, None, 1.5)["compacted"])

    def test_impossible_fit_raises(self):
        with self.assertRaises(ContextOverflowPrevented):
            assemble_append_only([{"role": "user", "content": "z" * 100_000}], 1000)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_paged_read_covers_the_whole_file(self):
        text = "".join(f"line {i} {'p' * 40}\n" for i in range(5000))
        (self.root / "big.py").write_text(text)
        collected, start = "", 1
        while start:
            result = agent_tools.tool_read_file(self.tmp.name, "big.py", start)["result"]
            body, _, note = result.partition("\n... [truncated;")
            collected += body
            start = int(note.split("start_line=")[1].rstrip("]")) if note else None
        self.assertEqual(collected, text)

    def test_line_range(self):
        (self.root / "a.txt").write_text("1\n2\n3\n4\n")
        self.assertEqual(agent_tools.tool_read_file(self.tmp.name, "a.txt", 2, 3)["result"], "2\n3\n")
        self.assertIn("error", agent_tools.tool_read_file(self.tmp.name, "a.txt", 9))

    def test_edit_is_staged_and_must_be_unique(self):
        path = self.root / "a.py"
        path.write_bytes(b"a = 1\r\nb = 2\r\nc = 1\r\n")
        self.assertIn("2 times", agent_tools.tool_edit_file_stage(self.tmp.name, "a.py", "= 1", "= 3")["error"])
        self.assertIn("0 times", agent_tools.tool_edit_file_stage(self.tmp.name, "a.py", "nope", "x")["error"])
        self.assertIn("error", agent_tools.tool_edit_file_stage(self.tmp.name, "../x", "a", "b"))
        staged = agent_tools.tool_edit_file_stage(self.tmp.name, "a.py", "a = 1\nb = 2", "a = 9\nb = 2")
        self.assertEqual(path.read_bytes(), b"a = 1\r\nb = 2\r\nc = 1\r\n")
        agent_tools.tool_apply_write(self.tmp.name, staged["path"], staged["content"])
        self.assertEqual(path.read_bytes(), b"a = 9\r\nb = 2\r\nc = 1\r\n")

    def test_paths_that_can_run_code_need_manual_review(self):
        (self.root / ".git/hooks").mkdir(parents=True)
        (self.root / "innocent").symlink_to(self.root / ".git/hooks")
        stage = lambda path: agent_tools.tool_write_file_stage(self.tmp.name, path, "x")["manual_review"]
        for path in (".git/hooks/pre-commit", "innocent/pre-commit", "sub/.GIT/config", ".github/workflows/a.yml",
                     ".vscode/tasks.json", ".env", "a/../.git/config"):
            self.assertTrue(stage(path), path)
        for path in ("main.py", "src/git/util.py", ".gitignore"):
            self.assertFalse(stage(path), path)

    def test_credentials_are_withheld_from_remote_only(self):
        (self.root / ".env").write_text("TOKEN=hunter2\n")
        (self.root / "notes.txt").symlink_to(self.root / ".env")
        read, search = agent_tools.DISPATCH["read_file"], agent_tools.DISPATCH["search_files"]
        self.assertIn("hunter2", read(self.tmp.name, {"path": ".env"})["result"])
        for name in (".env", "notes.txt"):
            self.assertIn("error", read(self.tmp.name, {"path": name}, True))
        self.assertEqual(search(self.tmp.name, {"query": "hunter2"}, True)["result"], "no matches")


class FakeKimi(http.server.BaseHTTPRequestHandler):
    status, headers_out, requests = 200, {}, []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeKimi.requests.append((self.path, self.headers.get("Authorization"), body))
        self.send_response(FakeKimi.status)
        for name, value in FakeKimi.headers_out.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(b'data: {"choices":[]}\n\n' if FakeKimi.status == 200 else b'{"error":{"type":"rate_limit_reached_error","message":"slow down"}}')

    def log_message(self, *a):
        pass


class RelayTests(unittest.TestCase):
    def setUp(self):
        FakeKimi.status, FakeKimi.headers_out, FakeKimi.requests = 200, {}, []
        self.upstream = self.serve(FakeKimi)
        self.app = self.serve(server.Handler)
        env = {"KIMI_API_KEY": "sk-test", "KIMI_BASE_URL": f"http://127.0.0.1:{self.upstream}/v1"}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)

    def serve(self, handler):
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address[1]

    def post(self, body, **headers):
        return urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{self.app}/api/remote/chat/completions", json.dumps(body).encode(), headers), timeout=10)

    def test_adds_key_and_drops_unsupported_parameters(self):
        with self.post({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium", "temperature": 0.1, "model": "other"}) as r:
            self.assertIn(b"data:", r.read())
        path, auth, body = FakeKimi.requests[0]
        self.assertEqual((path, auth), ("/v1/chat/completions", "Bearer sk-test"))
        self.assertEqual((body["model"], body["reasoning_effort"]), ("kimi-k3.1-pro", "high"))
        self.assertNotIn("temperature", body)

    def test_rate_limit_passes_through(self):
        FakeKimi.status, FakeKimi.headers_out = 429, {"Retry-After": "7"}
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"messages": []})
        with caught.exception as e:
            self.assertEqual((e.code, e.headers["Retry-After"]), (429, "7"))
            self.assertIn(b"rate_limit_reached_error", e.read())

    def test_redirect_does_not_leak_the_key(self):
        FakeKimi.status, FakeKimi.headers_out = 302, {"Location": f"http://127.0.0.1:{self.upstream}/elsewhere"}
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"messages": []})
        caught.exception.close()
        self.assertEqual(len(FakeKimi.requests), 1)

    def test_every_route_refuses_other_origins(self):
        target = Path(self.enterContext(tempfile.TemporaryDirectory())) / "x"
        write = json.dumps({"workspace_root": str(target.parent), "path": "x", "content": "pwned"}).encode()
        for headers in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Host": "evil.example"}, {"Host": "["}):
            for path, data in (("/api/tool/apply_write", write), ("/api/remote/chat/completions", b"{}"), ("/api/history", None), ("/", None)):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.app}{path}", data, headers), timeout=10)
                self.assertEqual(caught.exception.code, 403)
                caught.exception.close()
        self.assertFalse(target.exists())
        self.assertEqual(FakeKimi.requests, [])

    def test_own_page_is_accepted(self):
        for origin in (None, f"http://127.0.0.1:{self.app}"):
            request = urllib.request.Request(f"http://127.0.0.1:{self.app}/api/models", headers={"Origin": origin} if origin else {})
            with urllib.request.urlopen(request, timeout=10) as r:
                self.assertEqual(r.status, 200)
                self.assertIsNone(r.headers["Access-Control-Allow-Origin"])
        self.assertFalse(server.is_local_request("192.168.1.5", {"Host": "localhost"}))


if __name__ == "__main__":
    unittest.main()
