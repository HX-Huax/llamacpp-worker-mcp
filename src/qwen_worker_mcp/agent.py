from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .llm import LlamaCppClient
from .workspace import WorkspaceSandbox

_BASE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a file inside the project directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the project.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line (default 300).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a subdirectory inside the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {
                        "type": "string",
                        "description": "Relative directory path (default '.').",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern such as '*.py' (default '*').",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search for a literal string across files in the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Literal text substring to search for.",
                    },
                    "subdir": {
                        "type": "string",
                        "description": "Relative directory to restrict search (default '.').",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace exact existing text in an allowed writable file. "
                "Prefer this over write_file for targeted modifications."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of an allowed writable file.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences instead of requiring a single match.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write full contents to an allowed writable file (creates new file if needed)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of an allowed writable file.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete UTF-8 file contents.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
]

_VERIFY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_verify",
        "description": "Run the configured verification command in the project root.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
}


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Structured outcome of a bounded coding agent run."""

    status: str
    summary: str
    model: str
    turns_used: int
    tool_calls_used: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float
    dry_run: bool
    modified_files: tuple[str, ...]
    diff: str
    verify_command: str | None
    verify_exit_code: int | None
    verify_output: str | None

    def format_report(self) -> str:
        """Format the agent run outcome as a clear markdown report for callers."""
        lines = [
            f"## Status: {self.status}" + (" (dry-run)" if self.dry_run else ""),
            "",
            "### Summary",
            self.summary.strip() or "(no summary provided)",
            "",
            "### Modified Files",
        ]
        if self.modified_files:
            lines.extend(f"- `{path}`" for path in self.modified_files)
        else:
            lines.append("- (none)")

        if self.verify_command:
            lines.extend(["", "### Verification"])
            if self.verify_exit_code is None:
                if self.dry_run:
                    lines.append(
                        f"- Skipped `{self.verify_command}` because `dry_run=True`."
                    )
                else:
                    lines.append(
                        f"- Command `{self.verify_command}` was NOT executed by the worker."
                    )
            else:
                lines.append(
                    f"- Command: `{self.verify_command}` -> Exit code: `{self.verify_exit_code}`"
                )
                if self.verify_output:
                    lines.extend(["```text", self.verify_output.strip(), "```"])

        lines.extend(
            [
                "",
                "### Unified Diff",
                "```diff",
                self.diff,
                "```",
                "",
                "### Stats",
                (
                    f"- Model: `{self.model}` | Turns: `{self.turns_used}` | "
                    f"Tool calls: `{self.tool_calls_used}` | "
                    f"Tokens: `{self.prompt_tokens}` prompt + `{self.completion_tokens}` completion | "
                    f"Elapsed: `{self.elapsed_s:.2f}s`"
                ),
            ]
        )
        return "\n".join(lines)


def _truncate_output(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [omitted {omitted} chars] ...\n{text[-tail:]}"


def _build_system_prompt(has_verify: bool, dry_run: bool) -> str:
    parts = [
        "You are a focused software engineering worker executing a bounded coding task.",
        "Rules:",
        "1. Read existing code and inspect context before editing; never guess APIs or file contents.",
        "2. You may ONLY modify files listed under 'Allowed writable files'. Use `edit_file` for targeted edits and `write_file` for new files or full rewrites.",
        "3. Keep changes minimal, clean, and strictly scoped to the requested task.",
        "4. Never claim tests passed or files were changed unless you actually performed those tool calls.",
    ]
    if has_verify:
        parts.append(
            "5. After completing your edits, call `run_verify` to run the verification command and fix any failures before finishing."
        )
    elif dry_run:
        parts.append(
            "5. Note: dry-run mode is active; edits are recorded in memory only and `run_verify` is disabled."
        )
    parts.append(
        "When finished, stop calling tools and return a concise summary of what you changed and observed."
    )
    return "\n".join(parts)


async def _exec_verify(
    sandbox: WorkspaceSandbox,
    verify_command: str,
    verify_timeout: float,
    max_output_chars: int,
) -> tuple[int, str]:
    process = await asyncio.create_subprocess_shell(
        verify_command,
        cwd=str(sandbox.root),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        raw_out, _ = await asyncio.wait_for(
            process.communicate(),
            timeout=verify_timeout,
        )
        exit_code = process.returncode if process.returncode is not None else -1
        text = raw_out.decode("utf-8", errors="replace")
        return exit_code, _truncate_output(text, max_output_chars)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
        return -1, f"Verification command timed out after {verify_timeout}s."


async def run_coding_agent(
    *,
    llm: LlamaCppClient,
    sandbox: WorkspaceSandbox,
    task: str,
    context_files: Sequence[str] = (),
    verify_command: str | None = None,
    max_turns: int = 12,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    verify_timeout: float = 120.0,
    max_tool_output_chars: int = 16_000,
) -> AgentRunResult:
    """Run a bounded multi-turn OpenAI tool-calling coding worker inside a WorkspaceSandbox."""
    started = time.monotonic()
    clamped_turns = max(1, min(30, max_turns))
    clean_verify = verify_command.strip() if verify_command and verify_command.strip() else None
    enable_verify = bool(clean_verify and not sandbox.dry_run)

    tools = list(_BASE_TOOLS)
    if enable_verify:
        tools.append(_VERIFY_TOOL)

    writable_desc = "\n".join(
        f"- {path} [{'exists' if sandbox.originals.get(path) is not None else 'new'}]"
        for path in sandbox.allowed_write_paths
    )
    preload_paths = list(sandbox.allowed_write_paths) + [
        p for p in context_files if p not in sandbox.allowed_write_paths
    ]
    preloaded = sandbox.preload_context(preload_paths, char_budget=24_000)

    user_sections = [
        f"## Task\n{task.strip()}",
        f"## Project Root\n{sandbox.root}",
        f"## Allowed Writable Files\n{writable_desc}",
    ]
    if enable_verify and clean_verify:
        user_sections.append(f"## Verification Command\n`{clean_verify}` (call `run_verify`)")
    elif clean_verify and sandbox.dry_run:
        user_sections.append(
            f"## Verification Command\n`{clean_verify}` (disabled in dry_run mode)"
        )
    if preloaded.strip():
        user_sections.append(f"## Preloaded File Contents\n{preloaded}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _build_system_prompt(enable_verify, sandbox.dry_run)},
        {"role": "user", "content": "\n\n".join(user_sections)},
    ]

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tool_calls = 0
    turns_used = 0
    last_model = llm.config.model
    verify_exit_code: int | None = None
    verify_output: str | None = None
    status = "max_turns_reached"
    summary = "Worker reached max_turns before returning a final summary."

    for turn in range(1, clamped_turns + 1):
        turns_used = turn
        result = await llm.chat(
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        last_model = result.model
        total_prompt_tokens += result.prompt_tokens
        total_completion_tokens += result.completion_tokens

        if not result.tool_calls:
            status = "completed"
            if result.content.strip():
                summary = result.content.strip()
            elif result.finish_reason == "length":
                summary = (
                    "(model returned empty content because output hit max_tokens/length limit)"
                )
            else:
                summary = "(completed without additional summary)"
            break

        # Validate/sanitize tool_calls arguments so Jinja chat templates (like Qwen4's
        # `arguments | items` dict expectation) never crash on malformed JSON strings.
        assistant_tool_calls: list[dict[str, Any]] = []
        parsed_args_list: list[tuple[dict[str, Any] | None, str | None]] = []

        for tc in result.tool_calls:
            total_tool_calls += 1
            raw_args = tc.arguments or "{}"
            try:
                loaded = json.loads(raw_args)
                if not isinstance(loaded, dict):
                    raise ValueError("Tool arguments JSON must be an object")
                canonical_args = json.dumps(loaded, ensure_ascii=False)
                parsed_args_list.append((loaded, None))
            except Exception as exc:
                canonical_args = "{}"
                parsed_args_list.append(
                    (None, f"Error: invalid JSON arguments for {tc.name}: {exc}")
                )

            assistant_tool_calls.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": canonical_args,
                    },
                }
            )

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": result.content,
            "tool_calls": assistant_tool_calls,
        }
        if result.reasoning_content:
            assistant_msg["reasoning_content"] = result.reasoning_content
        messages.append(assistant_msg)

        for tc, (args, parse_err) in zip(result.tool_calls, parsed_args_list):
            if parse_err is not None or args is None:
                output = parse_err or "Error: invalid tool arguments"
            else:
                output, v_code, v_out = await _dispatch_tool(
                    name=tc.name,
                    args=args,
                    sandbox=sandbox,
                    verify_command=clean_verify if enable_verify else None,
                    verify_timeout=verify_timeout,
                    max_output_chars=max_tool_output_chars,
                )
                if v_code is not None:
                    verify_exit_code = v_code
                    verify_output = v_out

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": _truncate_output(output, max_tool_output_chars),
                }
            )

    return AgentRunResult(
        status=status,
        summary=summary,
        model=last_model,
        turns_used=turns_used,
        tool_calls_used=total_tool_calls,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        elapsed_s=time.monotonic() - started,
        dry_run=sandbox.dry_run,
        modified_files=tuple(sandbox.changed_files()),
        diff=sandbox.build_unified_diff(),
        verify_command=clean_verify,
        verify_exit_code=verify_exit_code,
        verify_output=verify_output,
    )


async def _dispatch_tool(
    *,
    name: str,
    args: dict[str, Any],
    sandbox: WorkspaceSandbox,
    verify_command: str | None,
    verify_timeout: float,
    max_output_chars: int,
) -> tuple[str, int | None, str | None]:
    try:
        if name == "read_file":
            path = str(args["path"])
            start_line = int(args.get("start_line", 1))
            end_line = int(args.get("end_line", 300))
            return sandbox.read_file(path, start_line=start_line, end_line=end_line), None, None

        if name == "list_files":
            subdir = str(args.get("subdir", "."))
            pattern = str(args.get("pattern", "*"))
            return sandbox.list_files(subdir=subdir, pattern=pattern), None, None

        if name == "search_text":
            query = str(args["query"])
            subdir = str(args.get("subdir", "."))
            return sandbox.search_text(query=query, subdir=subdir), None, None

        if name == "edit_file":
            path = str(args["path"])
            old_text = str(args["old_text"])
            new_text = str(args["new_text"])
            replace_all = bool(args.get("replace_all", False))
            return (
                sandbox.edit_file(
                    path=path,
                    old_text=old_text,
                    new_text=new_text,
                    replace_all=replace_all,
                ),
                None,
                None,
            )

        if name == "write_file":
            path = str(args["path"])
            content = str(args["content"])
            return sandbox.write_file(path=path, content=content), None, None

        if name == "run_verify":
            if not verify_command:
                return "Error: run_verify is not configured for this run.", None, None
            code, out = await _exec_verify(
                sandbox=sandbox,
                verify_command=verify_command,
                verify_timeout=verify_timeout,
                max_output_chars=max_output_chars,
            )
            return f"Exit code: {code}\n{out}", code, out

        return f"Error: unknown tool '{name}'", None, None
    except KeyError as exc:
        return f"Error: missing required argument {exc} for tool '{name}'", None, None
    except Exception as exc:
        return f"Error executing '{name}': {exc}", None, None
