#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

BASE_URL="${QWEN_BASE_URL:-http://127.0.0.1:18080/v1}"
MODEL="${QWEN_MODEL:-auto}"
CONCURRENCY="${QWEN_MAX_CONCURRENCY:-4}"
EFFORT="${QWEN_REASONING_EFFORT:-xhigh}"
DELEGATE_EFFORT="${QWEN_DELEGATE_REASONING_EFFORT:-low}"
MAX_TOKENS="${QWEN_DEFAULT_MAX_TOKENS:-16384}"
MAX_TURNS="${QWEN_DEFAULT_MAX_TURNS:-6}"
TARGET="both"
SKIP_CHECK=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Options:
  --base-url <url>          llama.cpp OpenAI endpoint (default: http://127.0.0.1:18080/v1)
  --model <name>            Model ID or 'auto' (default: auto)
  --concurrency <n>         Max concurrent worker requests (default: 4)
  --effort <level>          Default reasoning effort for ask_qwen: off|low|high|xhigh (default: xhigh)
  --delegate-effort <level> Default reasoning effort for delegate_code (default: low)
  --max-tokens <n>          Default max_tokens (default: 16384)
  --max-turns <n>           Default max_turns for delegate_code (default: 6)
  --target <target>         Client config target: agy|codex|both|none (default: both)
  --skip-check              Skip live endpoint check after install
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      BASE_URL="${2:?Missing value for --base-url}"
      shift 2
      ;;
    --model)
      MODEL="${2:?Missing value for --model}"
      shift 2
      ;;
    --concurrency)
      CONCURRENCY="${2:?Missing value for --concurrency}"
      shift 2
      ;;
    --effort)
      EFFORT="${2:?Missing value for --effort}"
      shift 2
      ;;
    --delegate-effort)
      DELEGATE_EFFORT="${2:?Missing value for --delegate-effort}"
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="${2:?Missing value for --max-tokens}"
      shift 2
      ;;
    --max-turns)
      MAX_TURNS="${2:?Missing value for --max-turns}"
      shift 2
      ;;
    --target)
      TARGET="${2:?Missing value for --target}"
      shift 2
      ;;
    --skip-check)
      SKIP_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${TARGET}" in
  agy|codex|both|none) ;;
  *)
    echo "Invalid --target '${TARGET}'. Expected agy|codex|both|none." >&2
    exit 2
    ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is required. Install it from https://docs.astral.sh/uv/" >&2
  exit 1
fi

echo "==> Installing dependencies in ${REPO_DIR}"
(cd "${REPO_DIR}" && uv sync)

PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
WORKER_BIN="${REPO_DIR}/.venv/bin/qwen-worker-mcp"

if [[ "${TARGET}" == "agy" || "${TARGET}" == "both" ]]; then
  AGY_CONFIG="${HOME}/.gemini/config/mcp_config.json"
  mkdir -p "$(dirname "${AGY_CONFIG}")"
  "${PYTHON_BIN}" - "${AGY_CONFIG}" "${WORKER_BIN}" "${BASE_URL}" "${MODEL}" "${CONCURRENCY}" "${EFFORT}" "${DELEGATE_EFFORT}" "${MAX_TOKENS}" "${MAX_TURNS}" <<'PY'
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
(
    worker_bin,
    base_url,
    model,
    concurrency,
    effort,
    delegate_effort,
    max_tokens,
    max_turns,
) = sys.argv[2:10]

data = {}
if config_path.exists() and config_path.read_text(encoding="utf-8").strip():
    data = json.loads(config_path.read_text(encoding="utf-8"))
if not isinstance(data, dict):
    raise SystemExit(f"Expected JSON object in {config_path}")

servers = data.setdefault("mcpServers", {})
if not isinstance(servers, dict):
    raise SystemExit(f"Expected 'mcpServers' object in {config_path}")

env = {
    "QWEN_BASE_URL": base_url,
    "QWEN_MODEL": model,
    "QWEN_MAX_CONCURRENCY": str(concurrency),
    "QWEN_DEFAULT_MAX_TOKENS": str(max_tokens),
    "QWEN_TASK_TIMEOUT": "150",
    "QWEN_DEFAULT_MAX_TURNS": str(max_turns),
}
if effort and effort.lower() not in ("none", "default"):
    env["QWEN_REASONING_EFFORT"] = effort
if delegate_effort and delegate_effort.lower() not in ("none", "default"):
    env["QWEN_DELEGATE_REASONING_EFFORT"] = delegate_effort

servers["qwen-worker"] = {
    "command": worker_bin,
    "args": [],
    "env": env,
}

config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"==> Configured Antigravity MCP in {config_path}")
PY
fi

if [[ "${TARGET}" == "codex" || "${TARGET}" == "both" ]]; then
  CODEX_CONFIG="${HOME}/.codex/config.toml"
  mkdir -p "$(dirname "${CODEX_CONFIG}")"
  touch "${CODEX_CONFIG}"
  if grep -qE '^\[mcp_servers\.qwen-worker\]' "${CODEX_CONFIG}"; then
    echo "==> Codex config ${CODEX_CONFIG} already has [mcp_servers.qwen-worker]; leaving existing entry untouched."
  else
    {
      echo ""
      QWEN_BASE_URL="${BASE_URL}" \
      QWEN_MODEL="${MODEL}" \
      QWEN_MAX_CONCURRENCY="${CONCURRENCY}" \
      QWEN_DEFAULT_MAX_TOKENS="${MAX_TOKENS}" \
      QWEN_DEFAULT_MAX_TURNS="${MAX_TURNS}" \
      QWEN_REASONING_EFFORT="${EFFORT}" \
      QWEN_DELEGATE_REASONING_EFFORT="${DELEGATE_EFFORT}" \
      QWEN_TASK_TIMEOUT="360" \
        "${WORKER_BIN}" --print-config codex
    } >> "${CODEX_CONFIG}"
    echo "==> Appended qwen-worker MCP config to ${CODEX_CONFIG}"
  fi
fi

if [[ "${SKIP_CHECK}" -eq 0 ]]; then
  echo "==> Probing llama.cpp endpoint at ${BASE_URL}"
  if ! QWEN_BASE_URL="${BASE_URL}" QWEN_MODEL="${MODEL}" "${WORKER_BIN}" --check; then
    echo "Warning: Could not reach ${BASE_URL} right now. Verify SSH tunnel or server address later with:" >&2
    echo "  QWEN_BASE_URL=${BASE_URL} ${WORKER_BIN} --check" >&2
  fi
fi

echo "==> Done."
