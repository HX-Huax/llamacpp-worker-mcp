from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .llm import LlamaCppClient
from .workspace import WorkspaceSandbox

_BASE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a bounded line range (default 150 lines, max 250 lines per call) from a file. "
                "Do not re-read files already provided in full or read large files page-by-page; "
                "use search_text first."
            ),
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
                        "description": (
                            "1-based inclusive end line (default start_line + 149; "
                            "capped at 250 lines per call)."
                        ),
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
        "You are a focused software engineering worker executing a bounded coding task quickly and accurately.",
        "Rules:",
        "1. Files marked `[COMPLETE]` in Preloaded File Contents are already complete — DO NOT call `read_file` on them.",
        "2. For large or truncated reference files, NEVER read page-by-page; use `search_text` to find exact symbols/definitions and `read_file` only a tight ~50-120 line window.",
        "3. Batch independent `edit_file` / `write_file` calls together in a single turn. For new files or straightforward tasks, write/edit on Turn 1 immediately.",
        "4. Only modify files listed under 'Allowed writable files'. Never claim tests passed or files changed without calling the tools.",
    ]
    if has_verify:
        parts.append(
            "5. After completing your edits, call `run_verify` once. If exit code is 0, stop immediately and return a concise 2-4 line summary without re-reading files."
        )
    elif dry_run:
        parts.append(
            "5. Dry-run mode is active: edits are recorded in memory only and `run_verify` is disabled. Finish immediately once edits are applied."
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
    max_turns: int = 6,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    preserve_reasoning: bool = False,
    deadline_s: float | None = None,
    on_progress: Callable[[int, int, str], Awaitable[None]] | None = None,
    verify_timeout: float = 120.0,
    max_tool_output_chars: int = 8_000,
) -> AgentRunResult:
    """Run a bounded multi-turn OpenAI tool-calling coding worker inside a WorkspaceSandbox."""
    started = time.monotonic()
    clamped_turns = max(1, min(15, max_turns))
    clean_verify = verify_command.strip() if verify_command and verify_command.strip() else None
    enable_verify = bool(clean_verify and not sandbox.dry_run)

    tools = list(_BASE_TOOLS)
    if enable_verify:
        tools.append(_VERIFY_TOOL)

    writable_desc = "\n".join(
        f"- {path} [{'exists' if sandbox.originals.get(path) is not None else 'new'}]"
        for path in sandbox.allowed_write_paths
    )
    preloaded, complete_files = sandbox.preload_for_agent(context_files)
    read_ranges: dict[str, list[tuple[int, int]]] = {}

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
    retried_truncation = False

    for turn in range(1, clamped_turns + 1):
        if on_progress is not None:
            try:
                await on_progress(
                    turn, clamped_turns, f"Qwen worker turn {turn}/{clamped_turns}"
                )
            except Exception:
                pass

        per_call_timeout: float | None = None
        if deadline_s is not None:
            remaining = deadline_s - (time.monotonic() - started)
            if remaining < 12.0:
                status = "time_budget_reached"
                summary = (
                    f"Stopped gracefully at turn {turn - 1}/{clamped_turns} "
                    f"to stay within {deadline_s:.0f}s time budget."
                )
                break
            per_call_timeout = max(
                10.0, min(llm.config.request_timeout, remaining - 2.0)
            )

        turns_used = turn
        try:
            result = await llm.chat(
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                timeout_s=per_call_timeout,
            )
        except RuntimeError as exc:
            if deadline_s is not None and "timed out" in str(exc).lower():
                status = "time_budget_reached"
                summary = (
                    f"LLM call timed out near {deadline_s:.0f}s budget at "
                    f"turn {turn}/{clamped_turns}: {exc}"
                )
                break
            raise

        last_model = result.model
        total_prompt_tokens += result.prompt_tokens
        total_completion_tokens += result.completion_tokens

        if not result.tool_calls:
            if result.finish_reason == "length" and not result.content.strip():
                enough_time = (
                    deadline_s is None
                    or (deadline_s - (time.monotonic() - started)) >= 20.0
                )
                if not retried_truncation and turn < clamped_turns and enough_time:
                    retried_truncation = True
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response hit max_tokens before finishing a tool call. "
                                "Keep reasoning very brief and emit the write_file or edit_file call "
                                "immediately (or write a concise complete implementation)."
                            ),
                        }
                    )
                    continue
                status = "truncated"
                summary = (
                    "Model returned empty content because output hit max_tokens/length limit."
                )
                break

            status = "completed"
            if result.content.strip():
                summary = result.content.strip()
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
        if preserve_reasoning and result.reasoning_content:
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
                    complete_files=complete_files,
                    read_ranges=read_ranges,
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
    complete_files: set[str],
    read_ranges: dict[str, list[tuple[int, int]]],
    verify_command: str | None,
    verify_timeout: float,
    max_output_chars: int,
) -> tuple[str, int | None, str | None]:
    try:
        if name == "read_file":
            path = str(args["path"])
            rel_posix = sandbox.resolve_rel_path(path)
            start_line = max(1, int(args.get("start_line", 1)))
            raw_end = args.get("end_line")
            end_line = None if raw_end is None else int(raw_end)
            check_end = (
                (start_line + 149)
                if end_line is None
                else min(max(start_line, end_line), start_line + 249)
            )
            if rel_posix in complete_files or any(
                s <= start_line and check_end <= e
                for s, e in read_ranges.get(rel_posix, ())
            ):
                return (
                    f"[File '{rel_posix}' (lines {start_line}-{check_end}) is already in context above "
                    "and unchanged since last read; do not re-read. Proceed to edit_file/write_file or run_verify.]",
                    None,
                    None,
                )
            output, rel_posix, actual_start, actual_end, total = (
                sandbox.read_file_with_bounds(
                    path, start_line=start_line, end_line=end_line
                )
            )
            read_ranges.setdefault(rel_posix, []).append((actual_start, actual_end))
            if total == 0 or (actual_start == 1 and actual_end >= total):
                complete_files.add(rel_posix)
            return output, None, None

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
            output = sandbox.edit_file(
                path=path,
                old_text=old_text,
                new_text=new_text,
                replace_all=replace_all,
            )
            if not output.startswith("Error:"):
                rel_posix = sandbox.resolve_rel_path(path)
                complete_files.discard(rel_posix)
                read_ranges.pop(rel_posix, None)
            return output, None, None

        if name == "write_file":
            path = str(args["path"])
            content = str(args["content"])
            output = sandbox.write_file(path=path, content=content)
            if not output.startswith("Error:"):
                rel_posix = sandbox.resolve_rel_path(path)
                complete_files.discard(rel_posix)
                read_ranges.pop(rel_posix, None)
            return output, None, None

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
