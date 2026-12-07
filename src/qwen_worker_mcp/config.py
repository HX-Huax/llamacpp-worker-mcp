from __future__ import annotations

import os
from dataclasses import dataclass

VALID_REASONING_EFFORTS = frozenset({"off", "low", "high", "xhigh"})


def _parse_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, value)


def _parse_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return max(minimum, value)


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    return default

def _parse_reasoning_effort(name: str, default: str | None = "xhigh") -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if not normalized:
        return default
    if normalized in ("none", "default"):
        return None
    if normalized in VALID_REASONING_EFFORTS:
        return normalized
    return default


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Runtime configuration for qwen-worker-mcp."""

    base_url: str = "http://127.0.0.1:18080/v1"
    api_key: str = "local"
    model: str = "auto"
    max_concurrency: int = 4
    request_timeout: float = 140.0
    task_timeout: float = 150.0
    verify_timeout: float = 120.0
    default_max_tokens: int = 16384
    default_temperature: float = 0.2
    reasoning_effort: str | None = "xhigh"
    delegate_reasoning_effort: str | None = "low"
    default_max_turns: int = 6
    preserve_reasoning: bool = False
    max_file_bytes: int = 262_144
    max_tool_output_chars: int = 8_000

    @classmethod
    def from_env(cls) -> WorkerConfig:
        """Build configuration from QWEN_* environment variables."""
        raw_url = os.environ.get("QWEN_BASE_URL", "http://127.0.0.1:18080/v1").strip()
        base_url = raw_url.rstrip("/") or "http://127.0.0.1:18080/v1"
        api_key = os.environ.get("QWEN_API_KEY", "local").strip() or "local"
        model = os.environ.get("QWEN_MODEL", "auto").strip() or "auto"
        max_turns = min(15, _parse_int("QWEN_DEFAULT_MAX_TURNS", 6, minimum=1))

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_concurrency=_parse_int("QWEN_MAX_CONCURRENCY", 4, minimum=1),
            request_timeout=_parse_float("QWEN_TIMEOUT", 140.0, minimum=1.0),
            task_timeout=_parse_float("QWEN_TASK_TIMEOUT", 150.0, minimum=5.0),
            verify_timeout=_parse_float("QWEN_VERIFY_TIMEOUT", 120.0, minimum=1.0),
            default_max_tokens=_parse_int("QWEN_DEFAULT_MAX_TOKENS", 16384, minimum=64),
            default_temperature=_parse_float("QWEN_TEMPERATURE", 0.2, minimum=0.0),
            reasoning_effort=_parse_reasoning_effort("QWEN_REASONING_EFFORT", "xhigh"),
            delegate_reasoning_effort=_parse_reasoning_effort(
                "QWEN_DELEGATE_REASONING_EFFORT", "low"
            ),
            default_max_turns=max_turns,
            preserve_reasoning=_parse_bool("QWEN_PRESERVE_REASONING", False),
            max_file_bytes=_parse_int("QWEN_MAX_FILE_BYTES", 262_144, minimum=1024),
            max_tool_output_chars=_parse_int(
                "QWEN_MAX_TOOL_OUTPUT_CHARS", 8_000, minimum=1000
            ),
        )

    @property
    def server_root_url(self) -> str:
        """Return the base server URL without a trailing /v1 path."""
        trimmed = self.base_url.rstrip("/")
        if trimmed.endswith("/v1"):
            return trimmed[:-3] or trimmed
        return trimmed
