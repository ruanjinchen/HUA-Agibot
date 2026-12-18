"""Exercise the Astra transport without starting Codex or contacting a model."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from hua.a3.__main__ import main
from hua.agent import Request, profile
from hua.astra import Astra
from hua.prompt import SYSTEM

REQUEST = Request(
    SYSTEM,
    json.dumps({"task": "拿起红罐。", "body": profile("a3")}, ensure_ascii=False),
    (b"head", b"left wrist", b"side"),
)
REPLY = (
    '{"action": {"type": "finish", "state_version": 1}, '
    '"evidence": "Can visible.", "progress": "完成。", "landmarks": []}'
)


class AstraBudgetTests(unittest.TestCase):
    def test_positive_limit_required_before_starting_astra(self):
        for args in (
            ["chat", "--codex"],
            ["run", "--codex", "--model", "gpt-6.2-sol"],
            ["chat", "--astra"],
            ["run", "--astra"],
            ["run", "--viewer", "--astra"],
            ["chat", "--provider", "hua.astra:Astra"],
            ["run", "--viewer", "--provider", "hua.astra:Astra"],
        ):
            for limit in ([], ["--limit", "0"], ["--limit", "-1"]):
                with (
                    self.subTest(args=args, limit=limit),
                    patch.object(sys, "argv", ["hua.a3", *args, *limit]),
                    patch("hua.a3.__main__.factory") as factory,
                    patch("sys.stderr"),
                    self.assertRaises(SystemExit) as error,
                ):
                    main()
                self.assertEqual(error.exception.code, 2)
                factory.assert_not_called()


class AstraTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("shutil.which", return_value="/mock/bin/codex"))
        self.launch = stack.enter_context(patch("subprocess.run", side_effect=self.execute))
        self.expected_model = "gpt-6.2-sol"
        self.events = []
        self.returncode = 0

    def execute(self, command, *, cwd, input, text, **kwargs):
        args = list(map(str, command))
        self.folder = Path(cwd)
        if os.name == "posix":
            self.assertEqual(self.folder.stat().st_mode & 0o077, 0)

        def value(flag):
            return args[args.index(flag) + 1]

        self.assertEqual((Path(args[0]).name, args[1], args[-1]), ("codex", "exec", "-"))
        for flag in (
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
        ):
            self.assertIn(flag, args)
        self.assertEqual(value("--sandbox"), "read-only")
        self.assertEqual(value("--model"), self.expected_model)
        self.assertEqual(Path(value("--cd")), self.folder)
        self.assertIn('web_search="disabled"', args)
        self.assertTrue(text)
        self.assertEqual(input, REQUEST.prompt)
        images = [self.folder / args[i + 1] for i, arg in enumerate(args) if arg == "--image"]
        schema = self.folder / value("--output-schema")
        output = self.folder / value("--output-last-message")
        self.assertEqual(output.parent, self.folder)
        self.assertEqual(set(self.folder.iterdir()), {schema, *images})
        self.assertEqual(tuple(p.read_bytes() for p in images), REQUEST.rgb)
        self.assertEqual(json.loads(schema.read_bytes()), REQUEST.response_schema)
        output.write_text(REPLY, encoding="utf-8")
        answer = {"type": "agent_message", "phase": "final_answer", "text": REPLY}
        events = [
            {"type": "thread.started", "thread_id": str(uuid4())},
            {"type": "turn.started"},
            *self.events,
            {"type": "item.completed", "item": answer},
            {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 20}},
        ]
        stdout = "\n".join(map(json.dumps, events))
        return subprocess.CompletedProcess(command, self.returncode, stdout, "")

    def tearDown(self):
        self.launch.assert_called_once()
        self.assertFalse(self.folder.exists())

    def test_public_input_and_verbatim_reply(self):
        with patch("builtins.print"):
            self.assertEqual(Astra().respond(REQUEST), REPLY)

        args = self.launch.call_args.args[0]
        self.assertIn('model_reasoning_effort="high"', args)
        self.assertNotIn('service_tier="fast"', args)

    def test_model_and_speed_are_per_request(self):
        self.expected_model = "custom-vision-v7"
        with patch("builtins.print"):
            Astra(model=self.expected_model, effort="low", fast=True).respond(REQUEST)
        args = self.launch.call_args.args[0]
        self.assertIn('model_reasoning_effort="low"', args)
        self.assertIn('service_tier="fast"', args)

    def test_nonzero_exit_is_not_retried_even_if_an_answer_exists(self):
        self.returncode = 1
        with self.assertRaises(OSError):
            Astra().respond(REQUEST)

    def test_tool_event_invalidates_the_answer(self):
        self.events.append({"type": "item.completed", "item": {"type": "command_execution"}})
        with self.assertRaises(OSError):
            Astra().respond(REQUEST)
