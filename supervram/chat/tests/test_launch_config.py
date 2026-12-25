from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import launch_config
from context_manager import assemble_append_only


class LaunchConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(launch_config, "TUNED_PATH", Path(tmp.name) / "tuned.json")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_zero_copy_only_when_the_model_fits_in_ram(self):
        roomy = launch_config.candidates("moe", "tiered", 30, 110)
        tight = launch_config.candidates("moe", "tiered", 30, 32)
        self.assertIn("--moe-expert-zerocopy", roomy[0])
        self.assertIn("--moe-expert-direct-io", roomy[-1])
        self.assertTrue(all("--moe-expert-zerocopy" not in args for args in tight))

    def test_only_turbo_changes_model_output(self):
        for mode in ("fast", "tiered"):
            self.assertTrue(all("--moe-expert-bias" not in args for args in launch_config.candidates("moe", mode, 30, 110)))
        self.assertTrue(all("--moe-expert-bias" in args for args in launch_config.candidates("moe", "turbo", 30, 110)))

    def test_tuned_settings_go_first_but_never_pin_without_ram(self):
        best = launch_config.candidates("moe", "tiered", 30, 110)[1]
        launch_config.save_tuned("m.gguf", "tiered", best, {"step_s": 1})
        ladder = launch_config.ladder("m.gguf", "moe", "tiered", 30, 110)
        self.assertEqual((ladder[0], ladder.count(best), len(ladder)), (best, 1, 4))
        self.assertNotIn(best, launch_config.ladder("m.gguf", "moe", "tiered", 30, 20))
        self.assertNotEqual(launch_config.ladder("m.gguf", "moe", "fast", 30, 110)[0], best)

    def test_drafts_fit_the_batch_limit_of_the_cache(self):
        for args in launch_config.candidates("moe", "tiered", 30, 110):
            flags = launch_config.speculate(args)
            lookup, draft = int(flags[-3]), int(flags[-1])
            self.assertLessEqual(1 + draft, 8 if "--moe-expert-zerocopy" in args else 4)
            self.assertLessEqual(lookup, draft)  # llama-server drops drafts shorter than the lookup
        self.assertEqual(launch_config.speculate(["-ngl", "999"]), ["--spec-default"])

    def test_damaged_tuned_file_is_ignored(self):
        launch_config.TUNED_PATH.write_text("{")
        self.assertTrue(launch_config.ladder("m.gguf", "dense", "fast", 17, 110))


class SmallWindowTests(unittest.TestCase):
    def test_newest_result_survives_when_recent_reads_overflow(self):
        messages = [{"role": "user", "content": "go"}]
        for i in range(5):
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
            messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": str(i) * 40_000})
        result = assemble_append_only(messages, 24_576)
        self.assertEqual(result["messages"][-1], messages[-1])
        self.assertLessEqual(result["estimated_tokens"], 24_576)


if __name__ == "__main__":
    unittest.main()
