"""Offline tests. No native MLX, network, weights or Mac required."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from scripts import qwen_mac as q


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        text = 'user ' + messages[0]['content'] + '\nassistant '
        return self.encode(text) if tokenize else text

    def encode(self, text, **kwargs):
        return list(text.encode())


def fake_stream(model, tokenizer, prompt, max_tokens, prefill_step_size):
    values = ["42"] if max_tokens == 32 else ["1,2,3,4,5,6,7,8,9,10,", "11"]
    for i, text in enumerate(values):
        yield SimpleNamespace(text=text, prompt_tokens=len(prompt), prompt_tps=123,
                              generation_tokens=1 if i == 0 else max_tokens,
                              peak_memory=21, finish_reason="length")


class MacTests(TestCase):
    def setUp(self):
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.enterContext(mock.patch.dict(os.environ, QWEN_HOME=home.name))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(mock.patch.dict(sys.modules, {
            "mlx.core": SimpleNamespace(reset_peak_memory=mock.Mock()),
            "mlx_lm": SimpleNamespace(load=lambda *a, **kw: (object(), FakeTokenizer()),
                                      stream_generate=fake_stream)}))
        for attr, result in [("pressure", None), ("sysctl", "swap"), ("snapshot", self.home),
                             ("inspect_mac", {"chip": "test"})]:
            self.enterContext(mock.patch.object(q, attr, return_value=result))

    def run_action(self, *args):
        with mock.patch.object(sys, "argv", ["qwen_mac.py", *args]):
            q.main()

    def test_no_download_for_check(self):
        self.run_action("check")
        q.snapshot.assert_not_called()

    def test_prompt_length_and_instruction(self):
        for size in (1024, 4096, 8192):
            ids = q.workload(FakeTokenizer(), size)
            self.assertEqual(len(ids), size)
            self.assertIn(q.WORK, bytes(ids).decode())

    def test_rotate_and_save_valid_preset(self):
        self.run_action("tune", "--model", "3.5")
        report = json.loads((self.home / "qwen-3.5.json").read_text())
        self.assertEqual(report["revision"], q.REVISIONS["3.5"])
        self.assertEqual([r["step"] for r in report["samples"]],
                         [512, 1024, 2048, 1024, 2048, 512, 2048, 512, 1024])
        self.assertEqual(report["selected_step"], report["ranking"][0]["step"])
        self.assertEqual(sys.modules["mlx.core"].reset_peak_memory.call_count, 13)

    def test_short_tune_skips_duplicate_chunk(self):
        result = q.tune(fake_stream, None, FakeTokenizer(), 1024, 3)
        self.assertEqual({r["step"] for r in result["samples"]}, {512, 1024})

    def test_bad_arithmetic_preserves_existing_preset(self):
        old = self.home / "qwen-3.6.json"
        old.write_text("previous")
        with mock.patch.object(q, "measure", return_value=("wrong", {})):
            with self.assertRaisesRegex(SystemExit, "Expected 42"):
                self.run_action("tune")
        self.assertEqual(old.read_text(), "previous")

    def test_no_winner_when_output_is_invalid(self):
        with mock.patch.object(q, "valid", return_value=False):
            with self.assertRaisesRegex(SystemExit, "No setting"):
                self.run_action("tune")
        self.assertFalse((self.home / "qwen-3.6.json").exists())

    def test_invalid_trial_prints_preview_and_excludes_candidate(self):
        def fail_one_step(*args, **kwargs):
            for item in fake_stream(*args, **kwargs):
                if kwargs["prefill_step_size"] == 512:
                    item.text = "invalid " * 50
                yield item
        result = q.tune(fail_one_step, None, FakeTokenizer(), 4096, 3)
        self.assertEqual(len(result["samples"][0]["output_preview"]), 150)
        self.assertNotIn(512, [r["step"] for r in result["ranking"]])

    def test_only_complete_valid_trials_can_win(self):
        row = dict(ttft_s=1, prompt_tps=900, decode_tps=55, peak_gb=5)
        rows = [dict(row, step=step, total_s=total, valid=True)
                for step, times in [(512, [1, 1, 1]), (1024, [3, 3, 3]), (2048, [2, 9, 2])]
                for total in times]
        rows[0]["valid"] = False
        self.assertEqual([r["step"] for r in q.rank(rows, 3)], [2048, 1024])

    def test_server_loads_local_model_and_respects_preset(self):
        self.run_action("tune")
        saved = json.loads((self.home / "qwen-3.6.json").read_text())
        with mock.patch.object(q.os, "execv", side_effect=SystemExit) as start:
            with self.assertRaises(SystemExit):
                self.run_action("serve")
            cmd = start.call_args.args[1]
            for flag, value in [("--host", "127.0.0.1"), ("--model", str(self.home)),
                                ("--prefill-step-size", str(saved["selected_step"])),
                                ("--decode-concurrency", "1")]:
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertNotIn("--trust-remote-code", cmd)

    def test_no_external_prompt_over_limit(self):
        with self.assertRaisesRegex(SystemExit, "Shorten"):
            self.run_action("ask", "--prompt", "a" * 17000)
