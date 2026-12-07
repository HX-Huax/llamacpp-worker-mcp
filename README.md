# qwen-worker-mcp

将远程/本地 `llama.cpp`（例如通过端口转发暴露在 `http://127.0.0.1:18080/v1` 的远程 4090 节点）封装为一个**受控代码工作 Agent MCP 服务**，供 **Antigravity (Agy)** 与 **Codex** 调用，把代码编写、单元测试补全、样板生成、局部重构和批量代码分析等任务委派给后端大模型执行。

## 架构概览

```text
Antigravity (Agy) / Codex  <-- MCP (stdio / streamable-http) -->  qwen-worker-mcp
                                                                        |
                                                       OpenAI Chat Completions + Tools
                                                                        v
                                                     llama.cpp (http://127.0.0.1:18080/v1)
```

- **原生 Tool-Calling 工作循环**：`delegate_code` 在 Python 进程内直接驱动 `llama.cpp` 的 `/v1/chat/completions` 工具调用循环，无需依赖外部 CLI 脚本。
- **自动模型发现**：`QWEN_MODEL=auto` 时自动查询 `/v1/models` 并缓存当前加载的模型 ID（如 `Qwen4-35B-A3B`），远端切换模型后无需修改配置。
- **文件级安全沙箱**：所有写操作（`edit_file` / `write_file`）严格限制在调用方显式传入的 `files` 相对路径白名单内；自动拒绝路径穿越、`..`、越界符号链接和 `.git` 修改，并支持 `dry_run=True` 内存预览模式与 `verify_command` 自动验证。

---

## 多设备一键安装（`install.sh`）

在另一台装有 `uv`（以及 Python >= 3.12）的设备上拉取仓库后，可直接运行 `install.sh` 完成依赖安装与 Agy / Codex 配置写入：

```bash
git clone <你的仓库地址> qwen-worker-mcp
cd qwen-worker-mcp

# 默认同时写入 Agy (~/.gemini/config/mcp_config.json) 和 Codex (~/.codex/config.toml)
./install.sh

# 如局域网直连 4090（非 127.0.0.1 端口转发），指定 --base-url：
./install.sh --base-url http://<4090_IP>:18080/v1 --target both

# 仅配置其中之一：
./install.sh --target agy
./install.sh --target codex
```

---

## 快速检查

验证本机到 `127.0.0.1:18080` 的连通性与模型元数据：

```bash
/home/hx/Dev/Qwen4Warper/qwen-worker-mcp/.venv/bin/qwen-worker-mcp --check
```

打印可直接使用的客户端配置片段：

```bash
/home/hx/Dev/Qwen4Warper/qwen-worker-mcp/.venv/bin/qwen-worker-mcp --print-config agy
/home/hx/Dev/Qwen4Warper/qwen-worker-mcp/.venv/bin/qwen-worker-mcp --print-config codex
```

---

## 接入 Antigravity (Agy)

Antigravity 全局 MCP 配置文件位于 `~/.gemini/config/mcp_config.json`，仓库内已提供模板 [`configs/antigravity.mcp_config.json`](configs/antigravity.mcp_config.json)：

```json
{
  "mcpServers": {
    "qwen-worker": {
      "command": "/home/hx/Dev/Qwen4Warper/qwen-worker-mcp/.venv/bin/qwen-worker-mcp",
      "args": [],
      "env": {
        "QWEN_BASE_URL": "http://127.0.0.1:18080/v1",
        "QWEN_MODEL": "auto",
        "QWEN_MAX_CONCURRENCY": "4",
        "QWEN_DEFAULT_MAX_TOKENS": "16384",
        "QWEN_TASK_TIMEOUT": "150",
        "QWEN_DEFAULT_MAX_TURNS": "6",
        "QWEN_REASONING_EFFORT": "xhigh",
        "QWEN_DELEGATE_REASONING_EFFORT": "low"
      }
    }
  }
}
```

配置保存后，在 Antigravity UI 中通过 **Additional Options (...) > MCP Servers** 刷新或重载会话即可看到 `qwen-worker` 提供的 4 个工具。

---

## 接入 Codex

当在目标机器上使用 Codex CLI / App 时，将 [`configs/codex.config.toml`](configs/codex.config.toml) 中的片段追加到 `~/.codex/config.toml`：

```toml
[mcp_servers.qwen-worker]
command = "/home/hx/Dev/Qwen4Warper/qwen-worker-mcp/.venv/bin/qwen-worker-mcp"
args = []
startup_timeout_sec = 20
tool_timeout_sec = 600

[mcp_servers.qwen-worker.env]
QWEN_BASE_URL = "http://127.0.0.1:18080/v1"
QWEN_MODEL = "auto"
QWEN_MAX_CONCURRENCY = "4"
QWEN_DEFAULT_MAX_TOKENS = "16384"
QWEN_TASK_TIMEOUT = "360"
QWEN_DEFAULT_MAX_TURNS = "6"
QWEN_REASONING_EFFORT = "xhigh"
QWEN_DELEGATE_REASONING_EFFORT = "low"
```

或使用 `codex mcp add` 命令行注册：

```bash
codex mcp add qwen-worker \
  --env QWEN_BASE_URL=http://127.0.0.1:18080/v1 \
  --env QWEN_MODEL=auto \
  --env QWEN_MAX_CONCURRENCY=4 \
  --env QWEN_DEFAULT_MAX_TOKENS=16384 \
  --env QWEN_TASK_TIMEOUT=360 \
  --env QWEN_DEFAULT_MAX_TURNS=6 \
  --env QWEN_REASONING_EFFORT=xhigh \
  --env QWEN_DELEGATE_REASONING_EFFORT=low \
  -- /home/hx/Dev/Qwen4Warper/qwen-worker-mcp/.venv/bin/qwen-worker-mcp
```

> 注意：如果 `qwen-worker-mcp` 安装在另一台机器的路径下，请将上述 `command` 替换为该机器上的实际绝对路径。

---

## 可选：Streamable HTTP 模式

除默认的 `stdio` 模式外，也支持以本地 HTTP 服务方式启动（端点为 `http://127.0.0.1:8765/mcp`）：

```bash
/home/hx/Dev/Qwen4Warper/qwen-worker-mcp/.venv/bin/qwen-worker-mcp \
  --transport streamable-http --host 127.0.0.1 --port 8765
```

---

## 工具说明

| 工具名 | 只读/写入 | 说明 |
| :--- | :--- | :--- |
| `qwen_status` | 只读 | 检查 `llama.cpp` 连通性、当前模型、`n_ctx`、`total_slots` 与当前并发占用 |
| `ask_qwen` | 只读 | 单次代码分析、算法设计、代码审查或片段生成，可附带 `project_dir` + `files` 作为只读上下文 |
| `batch_ask_qwen` | 只读 | 一次并发执行最多 16 个独立只读子任务（受 `QWEN_MAX_CONCURRENCY` 限制），适合批量写测试或批量 review |
| `delegate_code` | 受控写入 | 让 Qwen 在 `project_dir` 内读取/搜索代码，**仅修改显式指定的 `files`**，并可选执行 `verify_command` 验证 |

### 推荐委派流程与性能调优说明

1. 先用 `qwen_status` 确认远端 4090 节点模型、并发与当前超时/推理档位配置。
2. **大图起草 / 大文件新建（>250 行）优先用 `ask_qwen` / `batch_ask_qwen`**：无多轮工具调用开销，默认使用 `xhigh` 推理且单轮输出上限提高至 `16384`，由主 Agent（Agy / Codex）直接将生成代码落盘。
3. **局部修改与自测用 `delegate_code`**：
   - 最适合 1~2 个小文件、改动 `<200` 行的精准补丁；尽量少挂大尺寸 `context_files`（超出 200 行的只读文件会自动截断并引导使用 `search_text`）。
   - 多轮 `delegate_code` 默认采用 `QWEN_DELEGATE_REASONING_EFFORT=low`、不回传历史 `reasoning_content`、禁止重复读取已完整注入的文件，并由 `QWEN_TASK_TIMEOUT=150`（Agy）在客户端 ~180s 硬超时之前优雅收尾并保留已改 Diff。
   - 复杂算法修改可在单次调用里显式传 `reasoning_effort="high"`；Codex 因 `tool_timeout_sec=600`，配置模板中默认放宽到 `QWEN_TASK_TIMEOUT=360`。

---

## 环境变量

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `QWEN_BASE_URL` | `http://127.0.0.1:18080/v1` | OpenAI 兼容 API 地址 |
| `QWEN_API_KEY` | `local` | API Key |
| `QWEN_MODEL` | `auto` | 模型名；`auto` 时自动读取 `/v1/models` 第一个模型 |
| `QWEN_MAX_CONCURRENCY` | `4` | 单 MCP 进程最大并发请求/任务数 |
| `QWEN_TIMEOUT` | `140.0` | 单次 LLM HTTP 请求超时（秒） |
| `QWEN_TASK_TIMEOUT` | `150.0` | `delegate_code` 软时间预算（秒；Agy 设为 `150` 防 180s 硬超时，Codex 模板设为 `360`） |
| `QWEN_VERIFY_TIMEOUT` | `120.0` | `verify_command` 单次执行超时（秒） |
| `QWEN_DEFAULT_MAX_TOKENS` | `16384` | 默认 `max_tokens` |
| `QWEN_DEFAULT_MAX_TURNS` | `6` | `delegate_code` 默认最大轮次（上限 `15`） |
| `QWEN_TEMPERATURE` | `0.2` | 默认采样温度 |
| `QWEN_REASONING_EFFORT` | `xhigh` | `ask_qwen` / `batch_ask_qwen` 默认推理强度：`off`、`low`、`high`、`xhigh`（设 `none` 用服务端默认） |
| `QWEN_DELEGATE_REASONING_EFFORT` | `low` | 多轮 `delegate_code` 默认推理强度（单次调用可显式覆盖） |
| `QWEN_PRESERVE_REASONING` | `false` | 是否在多轮工具对话历史中保留旧的 `reasoning_content` |
| `QWEN_MAX_FILE_BYTES` | `262144` | 单文件读取上限（字节） |
| `QWEN_MAX_TOOL_OUTPUT_CHARS` | `8000` | 单次工具返回截断长度（字符） |
| `QWEN_MCP_TRANSPORT` | `stdio` | 默认传输模式：`stdio` 或 `streamable-http` |
