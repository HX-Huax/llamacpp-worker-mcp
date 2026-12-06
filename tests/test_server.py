from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


class McpStdioHandshakeTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_handshake_lists_tools_and_handles_unreachable_status(self) -> None:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "qwen_worker_mcp", "--transport", "stdio"],
            env={
                "QWEN_BASE_URL": "http://127.0.0.1:19999/v1",
                "QWEN_TIMEOUT": "2.0",
            },
            cwd=str(Path(__file__).resolve().parents[1]),
        )

        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_result = await session.initialize()
                self.assertEqual(init_result.server_info.name, "qwen-worker")

                tools_result = await session.list_tools()
                tool_names = {tool.name for tool in tools_result.tools}
                self.assertEqual(
                    tool_names,
                    {"qwen_status", "ask_qwen", "batch_ask_qwen", "delegate_code"},
                )

                status_res = await session.call_tool("qwen_status", {})
                self.assertFalse(status_res.is_error)
                text = "".join(
                    getattr(block, "text", "") for block in status_res.content
                )
                parsed = json.loads(text)
                self.assertFalse(parsed["reachable"])
                self.assertEqual(parsed["base_url"], "http://127.0.0.1:19999/v1")


if __name__ == "__main__":
    unittest.main()
