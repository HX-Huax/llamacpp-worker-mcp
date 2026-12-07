from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations

from .agent import run_coding_agent
from .config import WorkerConfig
from .llm import LlamaCppClient
from .workspace import WorkspaceSandbox, read_context_files

logger = logging.getLogger("qwen_worker_mcp")

ReasoningEffort = Literal["off", "low", "high", "xhigh"]

SERVER_INSTRUCTIONS = (
    "Delegate bounded coding, drafting, analysis, and multi-task batch work to a local/remote "
    "llama.cpp Qwen worker model. Use `qwen_status` to check endpoint health, active model, and "
    "runtime tuning defaults. Use single-turn `ask_qwen` or `batch_ask_qwen` (fastest, highest "
    "success rate) for drafting large new files (>250 lines), code analysis, reviews, or parallel "
    "tasks; let the host write large drafted files directly. Use `delegate_code` for focused edits "
    "to 1-2 files (<~200 lines changed), attaching minimal `context_files` (avoid multi-thousand-line "
    "files unless truly needed) and supplying `verify_command`. By default, `ask_qwen` uses "
    "QWEN_REASONING_EFFORT (default `xhigh`) while multi-turn `delegate_code` uses "
    "QWEN_DELEGATE_REASONING_EFFORT (default `low`) to stay fast and avoid client timeouts; "
    "override per call via `reasoning_effort` (`high` for tricky algorithms, `off` for boilerplate). "
    "Always inspect the returned diff and verify test results before accepting changes."
)

DEFAULT_ASK_SYSTEM_PROMPT = (
    "You are a software engineering worker. "
    "Produce precise, correct, and concise results. "
    "Do not invent APIs or claim untested code works."
)


class _ConcurrencyGate:
    """Loop-safe asyncio semaphore wrapper with active task tracking."""

    def __init__(self, limit: int) -> None:
        self.limit = max(1, limit)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self.in_flight = 0

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._loop = loop
            self._semaphore = asyncio.Semaphore(self.limit)
        return self._semaphore

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        sem = self._get_semaphore()
        await sem.acquire()
        self.in_flight += 1
        try:
            yield
        finally:
            self.in_flight -= 1
            sem.release()


def configure_logging() -> None:
    """Configure logging strictly to stderr so stdio transport stays clean."""
    root = logging.getLogger("qwen_worker_mcp")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def create_server(
    config: WorkerConfig | None = None,
    llm_client: LlamaCppClient | None = None,
) -> MCPServer:
    """Create and register all tools on a configured MCPServer instance."""
    cfg = config or WorkerConfig.from_env()
    llm = llm_client or LlamaCppClient(cfg)
    gate = _ConcurrencyGate(cfg.max_concurrency)

    mcp = MCPServer(
        name="qwen-worker",
        instructions=SERVER_INSTRUCTIONS,
    )

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Check Qwen Worker Status",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    async def qwen_status() -> str:
        """Check connectivity, active model, context window, slot capacity, and active config."""
        status = await llm.get_status()
        status["max_concurrency"] = cfg.max_concurrency
        status["in_flight_tasks"] = gate.in_flight
        status["default_max_tokens"] = cfg.default_max_tokens
        status["task_timeout"] = cfg.task_timeout
        status["reasoning_effort"] = cfg.reasoning_effort
        status["delegate_reasoning_effort"] = cfg.delegate_reasoning_effort
        status["default_max_turns"] = cfg.default_max_turns
        status["preserve_reasoning"] = cfg.preserve_reasoning
        return json.dumps(status, ensure_ascii=False, indent=2)

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Ask Qwen (Read-Only)",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    async def ask_qwen(
        task: str,
        context: str = "",
        project_dir: str | None = None,
        files: list[str] | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str:
        """
        Delegate read-only code analysis, algorithm design, review, or code generation to Qwen.

        Optionally attach read-only `files` from `project_dir`. Does not modify files.
        """
        if not task.strip():
            return "Error: task must be non-empty"

        if files and not project_dir:
            return "Error: project_dir is required when files are specified"

        file_context = ""
        if files and project_dir:
            try:
                file_context = read_context_files(
                    project_dir,
                    files,
                    max_file_bytes=cfg.max_file_bytes,
                )
            except Exception as exc:
                return f"Error reading context files: {exc}"

        prompt_parts = [f"Task:\n{task.strip()}"]
        if context.strip():
            prompt_parts.append(f"Context:\n{context.strip()}")
        if file_context.strip():
            prompt_parts.append(f"Files:\n{file_context.strip()}")

        messages = [
            {
                "role": "system",
                "content": (
                    system_prompt.strip()
                    if system_prompt and system_prompt.strip()
                    else DEFAULT_ASK_SYSTEM_PROMPT
                ),
            },
            {"role": "user", "content": "\n\n".join(prompt_parts)},
        ]

        try:
            async with gate.acquire():
                result = await llm.chat(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
        except Exception as exc:
            return f"Error querying Qwen worker: {exc}"

        body = result.content.strip()
        if not body:
            if result.finish_reason == "length":
                body = (
                    "(Warning: model returned empty content because output hit max_tokens/length limit. "
                    "Increase max_tokens or pass reasoning_effort='low' / 'off'.)"
                )
            else:
                body = "(model returned empty content)"

        footer = (
            f"\n\n---\n"
            f"[model={result.model}, finish={result.finish_reason}, "
            f"tokens={result.prompt_tokens}+{result.completion_tokens}, "
            f"elapsed={result.elapsed_s:.2f}s]"
        )
        return body + footer

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Batch Ask Qwen (Read-Only)",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    async def batch_ask_qwen(
        tasks: list[str],
        shared_context: str = "",
        project_dir: str | None = None,
        files: list[str] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> str:
        """
        Run up to 16 independent read-only Qwen tasks concurrently (bounded by QWEN_MAX_CONCURRENCY).

        Useful for parallel boilerplate generation, unit test drafting, or multi-file code review.
        """
        if not tasks:
            return "Error: tasks list must be non-empty"
        if len(tasks) > 16:
            return "Error: batch_ask_qwen supports at most 16 tasks per call"
        if files and not project_dir:
            return "Error: project_dir is required when files are specified"

        file_context = ""
        if files and project_dir:
            try:
                file_context = read_context_files(
                    project_dir,
                    files,
                    max_file_bytes=cfg.max_file_bytes,
                )
            except Exception as exc:
                return f"Error reading context files: {exc}"

        async def _run_one(index: int, sub_task: str) -> str:
            if not sub_task.strip():
                return f"### [Task {index}]\nError: empty task"
            parts = [f"Task:\n{sub_task.strip()}"]
            if shared_context.strip():
                parts.append(f"Shared Context:\n{shared_context.strip()}")
            if file_context.strip():
                parts.append(f"Files:\n{file_context.strip()}")
            messages = [
                {"role": "system", "content": DEFAULT_ASK_SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(parts)},
            ]
            try:
                async with gate.acquire():
                    res = await llm.chat(
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                    )
                text = res.content.strip() or (
                    "(empty content; finish_reason=" + str(res.finish_reason) + ")"
                )
                return (
                    f"### [Task {index}] ({res.elapsed_s:.2f}s, "
                    f"{res.prompt_tokens}+{res.completion_tokens} tokens)\n{text}"
                )
            except Exception as exc:
                return f"### [Task {index}]\nError: {exc}"

        sections = await asyncio.gather(
            *(_run_one(i + 1, t) for i, t in enumerate(tasks))
        )
        return "\n\n".join(sections)

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Delegate Code Task to Qwen Worker",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    async def delegate_code(
        project_dir: str,
        task: str,
        files: list[str],
        context_files: list[str] | None = None,
        verify_command: str | None = None,
        max_turns: int | None = None,
        dry_run: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        ctx: Context | None = None,
    ) -> str:
        """
        Delegate a bounded coding task to Qwen inside `project_dir`.

        Best for focused edits to 1-2 files (<~200 lines changed). For large new files (>250 lines),
        prefer `ask_qwen` and write the result on the host. The worker can read/search files in
        `project_dir`, edit ONLY the explicit relative paths in `files`, and optionally run
        `verify_command` (unless `dry_run=True`).
        """
        if not task.strip():
            return "Error: task must be non-empty"
        if not files:
            return "Error: Explicit target `files` list is required"

        try:
            sandbox = WorkspaceSandbox(
                project_dir=project_dir,
                allowed_write_files=files,
                dry_run=dry_run,
                max_file_bytes=cfg.max_file_bytes,
            )
        except Exception as exc:
            return f"Error initializing workspace sandbox: {exc}"

        effective_turns = cfg.default_max_turns if max_turns is None else max_turns
        effective_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else cfg.delegate_reasoning_effort
        )

        async def _report_progress(turn: int, total: int, message: str) -> None:
            if ctx is not None:
                await ctx.report_progress(float(turn), float(total), message)

        try:
            async with gate.acquire():
                outcome = await asyncio.wait_for(
                    run_coding_agent(
                        llm=llm,
                        sandbox=sandbox,
                        task=task,
                        context_files=context_files or (),
                        verify_command=verify_command,
                        max_turns=effective_turns,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        reasoning_effort=effective_effort,
                        preserve_reasoning=cfg.preserve_reasoning,
                        deadline_s=cfg.task_timeout,
                        on_progress=_report_progress if ctx is not None else None,
                        verify_timeout=cfg.verify_timeout,
                        max_tool_output_chars=cfg.max_tool_output_chars,
                    ),
                    timeout=cfg.task_timeout + 5.0,
                )
        except asyncio.TimeoutError:
            partial_diff = sandbox.build_unified_diff()
            return (
                f"## Status: timed_out\n\n"
                f"Worker timed out after {cfg.task_timeout}s.\n\n"
                f"### Partial Diff\n```diff\n{partial_diff}\n```"
            )
        except Exception as exc:
            partial_diff = sandbox.build_unified_diff()
            return (
                f"## Status: error\n\n"
                f"Worker failed: {exc}\n\n"
                f"### Partial Diff\n```diff\n{partial_diff}\n```"
            )

        return outcome.format_report()

    return mcp


def run_server(
    *,
    transport: Literal["stdio", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Start the qwen-worker MCP server using the selected transport."""
    configure_logging()
    server = create_server()
    if transport == "streamable-http":
        logger.info("Starting qwen-worker MCP (streamable-http) on %s:%s/mcp", host, port)
        server.run(transport="streamable-http", host=host, port=port)
    else:
        logger.info("Starting qwen-worker MCP (stdio)")
        server.run(transport="stdio")
