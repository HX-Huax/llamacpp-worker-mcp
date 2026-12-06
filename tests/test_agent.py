from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from qwen_worker_mcp.agent import run_coding_agent
from qwen_worker_mcp.config import WorkerConfig
from qwen_worker_mcp.llm import ChatResult, ToolCallRequest
from qwen_worker_mcp.workspace import WorkspaceSandbox


class _FakeLLM:
    def __init__(self, responses: list[ChatResult]) -> None:
        self.config = WorkerConfig()
        self._responses = list(responses)
        self.recorded_messages: list[list[dict[str, Any]]] = []
        self.recorded_tools: list[list[dict[str, Any]] | None] = []

    async def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        self.recorded_messages.append(json.loads(json.dumps(messages)))
        self.recorded_tools.append(tools)
        if not self._responses:
            raise AssertionError("No more fake LLM responses left")
        return self._responses.pop(0)


class CodingAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "calc.py").write_text(
            "def mul(a: int, b: int) -> int:\n    return a + b\n",
            encoding="utf-8",
        )
        (self.root / "other.py").write_text("KEEP = True\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_multi_turn_edit_and_verify(self) -> None:
        fake_llm = _FakeLLM(
            [
                ChatResult(
                    content="",
                    reasoning_content="Let me read and fix calc.py.",
                    tool_calls=(
                        ToolCallRequest(
                            id="call_1",
                            name="edit_file",
                            arguments=json.dumps(
                                {
                                    "path": "calc.py",
                                    "old_text": "return a + b",
                                    "new_text": "return a * b",
                                }
                            ),
                        ),
                    ),
                    finish_reason="tool_calls",
                    model="Qwen4-35B-A3B",
                    prompt_tokens=100,
                    completion_tokens=30,
                    elapsed_s=0.1,
                ),
                ChatResult(
                    content="",
                    reasoning_content="",
                    tool_calls=(
                        ToolCallRequest(
                            id="call_2",
                            name="run_verify",
                            arguments="{}",
                        ),
                    ),
                    finish_reason="tool_calls",
                    model="Qwen4-35B-A3B",
                    prompt_tokens=150,
                    completion_tokens=10,
                    elapsed_s=0.1,
                ),
                ChatResult(
                    content="Fixed mul() in calc.py and verified mul(3, 4) == 12.",
                    reasoning_content="",
                    tool_calls=(),
                    finish_reason="stop",
                    model="Qwen4-35B-A3B",
                    prompt_tokens=180,
                    completion_tokens=20,
                    elapsed_s=0.1,
                ),
            ]
        )

        sandbox = WorkspaceSandbox(self.root, ["calc.py"])
        verify_cmd = f"{sys.executable} -c 'import calc; assert calc.mul(3, 4) == 12'"
        outcome = await run_coding_agent(
            llm=fake_llm,  # type: ignore[arg-type]
            sandbox=sandbox,
            task="Fix mul to multiply a and b.",
            verify_command=verify_cmd,
            max_turns=6,
        )

        self.assertEqual(outcome.status, "completed")
        self.assertEqual(outcome.turns_used, 3)
        self.assertEqual(outcome.tool_calls_used, 2)
        self.assertEqual(outcome.verify_exit_code, 0)
        self.assertEqual(outcome.modified_files, ("calc.py",))
        self.assertIn("+    return a * b", outcome.diff)
        report = outcome.format_report()
        self.assertIn("## Status: completed", report)
        self.assertIn("Exit code: `0`", report)

    async def test_malformed_json_and_disallowed_write_recovery(self) -> None:
        fake_llm = _FakeLLM(
            [
                ChatResult(
                    content="",
                    reasoning_content="",
                    tool_calls=(
                        ToolCallRequest(
                            id="bad_json",
                            name="edit_file",
                            arguments="{not valid json",
                        ),
                        ToolCallRequest(
                            id="bad_perm",
                            name="write_file",
                            arguments=json.dumps({"path": "other.py", "content": "X=1"}),
                        ),
                    ),
                    finish_reason="tool_calls",
                    model="Qwen4-35B-A3B",
                    prompt_tokens=80,
                    completion_tokens=20,
                    elapsed_s=0.1,
                ),
                ChatResult(
                    content="Stopped without unauthorized edits.",
                    reasoning_content="",
                    tool_calls=(),
                    finish_reason="stop",
                    model="Qwen4-35B-A3B",
                    prompt_tokens=120,
                    completion_tokens=15,
                    elapsed_s=0.1,
                ),
            ]
        )

        sandbox = WorkspaceSandbox(self.root, ["calc.py"])
        outcome = await run_coding_agent(
            llm=fake_llm,  # type: ignore[arg-type]
            sandbox=sandbox,
            task="Test error recovery.",
            max_turns=4,
        )

        self.assertEqual(outcome.status, "completed")
        self.assertEqual((self.root / "other.py").read_text(encoding="utf-8"), "KEEP = True\n")
        # Verify malformed arguments were sanitized to "{}" before next turn's history
        second_turn_msgs = fake_llm.recorded_messages[1]
        assistant_msg = next(m for m in second_turn_msgs if m["role"] == "assistant")
        self.assertEqual(assistant_msg["tool_calls"][0]["function"]["arguments"], "{}")
        tool_msgs = [m for m in second_turn_msgs if m["role"] == "tool"]
        self.assertIn("invalid JSON arguments", tool_msgs[0]["content"])
        self.assertIn("Write denied", tool_msgs[1]["content"])

    async def test_dry_run_omits_verify_tool_and_caps_turns(self) -> None:
        loop_call = ChatResult(
            content="",
            reasoning_content="",
            tool_calls=(
                ToolCallRequest(
                    id="read_1",
                    name="read_file",
                    arguments=json.dumps({"path": "calc.py"}),
                ),
            ),
            finish_reason="tool_calls",
            model="Qwen4-35B-A3B",
            prompt_tokens=50,
            completion_tokens=10,
            elapsed_s=0.05,
        )
        fake_llm = _FakeLLM([loop_call, loop_call])
        sandbox = WorkspaceSandbox(self.root, ["calc.py"], dry_run=True)

        outcome = await run_coding_agent(
            llm=fake_llm,  # type: ignore[arg-type]
            sandbox=sandbox,
            task="Inspect calc.py",
            verify_command="python -m unittest",
            max_turns=2,
        )

        self.assertEqual(outcome.status, "max_turns_reached")
        self.assertTrue(outcome.dry_run)
        tool_names = [t["function"]["name"] for t in (fake_llm.recorded_tools[0] or [])]
        self.assertNotIn("run_verify", tool_names)


if __name__ == "__main__":
    unittest.main()
