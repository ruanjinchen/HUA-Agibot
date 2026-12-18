"""One isolated Codex decision per public HUA request via Codex CLI."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .agent import Request
from .chat import ProviderError

DEFAULT_MODEL = "gpt-6.2-sol"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Match the research bridge's restricted, ephemeral transport. The scene and
# previous conversations never enter the subprocess working directory.
_DISABLED = (
    "shell_tool unified_exec code_mode code_mode_host view_image apps plugins remote_plugin "
    "multi_agent multi_agent_v2 hooks browser_use browser_use_external computer_use "
    "image_generation skill_search memories goals shell_snapshot sleep_tool in_app_browser "
    "in_app_local_automation browser_use_full_cdp_access"
).split()
_NOTICE = (
    "Code Mode is unavailable because code-mode host is disabled. "
    "Code mode will fail closed; enable `features.code_mode_host` and install `codex-code-mode-host`."
)


def _receipt(stdout, raw):
    """Require a single final answer and a completion receipt, with no tool calls."""
    try:
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        if len(events) == 5 and events[1].get("type") == "item.completed":
            notice = events[1]["item"]
            if notice.get("type") == "error" and notice.get("message") == _NOTICE:
                del events[1]
        start, turn, message, end = events
        item, usage = message["item"], end["usage"]
        if (
            start["type"] == "thread.started"
            and isinstance(start["thread_id"], str)
            and start["thread_id"]
            and turn["type"] == "turn.started"
            and message["type"] == "item.completed"
            and item["type"] == "agent_message"
            and item["phase"] == "final_answer"
            and item["text"].strip() == raw.strip()
            and end["type"] == "turn.completed"
            and {"input_tokens", "output_tokens"} <= usage.keys()
            and all(type(n) is int and n >= 0 for n in usage.values())
        ):
            return start["thread_id"], usage
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    raise ProviderError("Codex returned an unexpected CLI event or an incomplete receipt.")


class Codex:
    def __init__(self, *, model=DEFAULT_MODEL, effort="high", fast=False):
        if (
            not isinstance(model, str)
            or not model
            or model.startswith("-")
            or not model.isprintable()
            or any(c.isspace() for c in model)
            or effort not in EFFORTS
            or type(fast) is not bool
        ):
            raise ValueError("Invalid Codex model, effort or speed")
        self.model, self.effort, self.fast = model, effort, fast
        self.display_name = f"{model} · {effort}" + (" · Fast" if fast else "")
        self.executable = shutil.which("codex")
        if not self.executable:
            bundled = Path(
                "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
            )
            if bundled.is_file() and os.access(bundled, os.X_OK):
                self.executable = str(bundled)
        if not self.executable:
            raise ProviderError("Install Codex CLI, add codex to PATH and run codex login.")
        self._threads = set()

    def respond(self, request: Request) -> str:
        if len(request.rgb) != 3:
            raise ValueError("Codex requires three camera images")
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            schema, output = work / "schema.json", work / "decision.json"
            schema.write_text(
                json.dumps(request.response_schema, allow_nan=False), encoding="utf-8"
            )
            cmd = [
                self.executable,
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--cd",
                str(work),
                "--output-schema",
                str(schema),
                "--output-last-message",
                str(output),
                "--json",
                "--color",
                "never",
                "--model",
                self.model,
                "-c",
                'web_search="disabled"',
                "-c",
                f'model_reasoning_effort="{self.effort}"',
                "-c",
                'approval_policy="never"',
            ]
            if self.fast:
                cmd.extend(["-c", 'service_tier="fast"'])
            for feature in _DISABLED:
                cmd.extend(["--disable", feature])
            for index, rgb in enumerate(request.rgb):
                path = work / f"observation-{index}.png"
                path.write_bytes(rgb)
                cmd.extend(["--image", str(path)])
            try:
                result = subprocess.run(
                    [*cmd, "-"],
                    cwd=work,
                    input=request.prompt,
                    text=True,
                    encoding="utf-8",
                    capture_output=True,
                    timeout=240,
                )
            except subprocess.TimeoutExpired:
                raise ProviderError("Codex timed out after 240 seconds. No retry.") from None
            if result.returncode or not output.is_file():
                raise ProviderError(
                    f"{self.model} CLI failed. Check codex login status, model access and usage limits."
                )
            raw = output.read_text(encoding="utf-8")
            thread, usage = _receipt(result.stdout, raw)
            if thread in self._threads:
                raise ProviderError("Codex unexpectedly reused a previous thread.")
            self._threads.add(thread)
            print(
                f"{self.model} · {usage['input_tokens']} input / {usage['output_tokens']} output tokens",
                flush=True,
            )
            return raw


# Keep the historical Python provider path usable.
Astra = Codex
