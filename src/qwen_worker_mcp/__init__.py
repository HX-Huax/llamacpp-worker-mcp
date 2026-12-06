from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Literal

from .config import WorkerConfig
from .llm import LlamaCppClient
from .server import run_server


def _resolve_command_path() -> str:
    candidate = Path(sys.argv[0]).resolve()
    if candidate.name.startswith("qwen-worker-mcp") and candidate.exists():
        return str(candidate)
    which = shutil.which("qwen-worker-mcp")
    if which:
        return str(Path(which).resolve())
    venv_bin = Path(sys.executable).parent / "qwen-worker-mcp"
    if venv_bin.exists():
        return str(venv_bin.resolve())
    return str(Path(sys.executable).resolve())


def _render_agy_config(cmd: str, cfg: WorkerConfig) -> str:
    env: dict[str, str] = {
        "QWEN_BASE_URL": cfg.base_url,
        "QWEN_MODEL": cfg.model,
        "QWEN_MAX_CONCURRENCY": str(cfg.max_concurrency),
    }
    if cfg.reasoning_effort:
        env["QWEN_REASONING_EFFORT"] = cfg.reasoning_effort

    payload = {
        "mcpServers": {
            "qwen-worker": {
                "command": cmd,
                "args": [],
                "env": env,
            }
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _render_codex_config(cmd: str, cfg: WorkerConfig) -> str:
    effort_line = (
        f'QWEN_REASONING_EFFORT = "{cfg.reasoning_effort}"\n'
        if cfg.reasoning_effort
        else ""
    )
    return (
        "[mcp_servers.qwen-worker]\n"
        f'command = "{cmd}"\n'
        "args = []\n"
        "startup_timeout_sec = 20\n"
        f"tool_timeout_sec = {int(cfg.task_timeout)}\n\n"
        "[mcp_servers.qwen-worker.env]\n"
        f'QWEN_BASE_URL = "{cfg.base_url}"\n'
        f'QWEN_MODEL = "{cfg.model}"\n'
        f'QWEN_MAX_CONCURRENCY = "{cfg.max_concurrency}"\n'
        f"{effort_line}"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running or inspecting qwen-worker-mcp."""
    default_transport = os.environ.get("QWEN_MCP_TRANSPORT", "stdio").strip() or "stdio"
    if default_transport not in ("stdio", "streamable-http"):
        default_transport = "stdio"

    parser = argparse.ArgumentParser(
        prog="qwen-worker-mcp",
        description="MCP server delegating coding tasks to a llama.cpp Qwen worker.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default=default_transport,
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for streamable-http transport (default: 8765).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Probe the configured llama.cpp endpoint and print status JSON.",
    )
    parser.add_argument(
        "--print-config",
        choices=("agy", "codex"),
        help="Print ready-to-use MCP configuration snippet for Antigravity or Codex.",
    )

    args = parser.parse_args(argv)
    cfg = WorkerConfig.from_env()

    if args.check:
        client = LlamaCppClient(cfg)
        status = asyncio.run(client.get_status())
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0 if status.get("reachable") else 1

    if args.print_config:
        cmd = _resolve_command_path()
        if args.print_config == "agy":
            print(_render_agy_config(cmd, cfg))
        else:
            print(_render_codex_config(cmd, cfg))
        return 0

    transport: Literal["stdio", "streamable-http"] = args.transport
    run_server(transport=transport, host=args.host, port=args.port)
    return 0
