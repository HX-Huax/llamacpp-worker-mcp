from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, BadRequestError

from .config import VALID_REASONING_EFFORTS, WorkerConfig

try:
    import httpx2 as _httpx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback handled below
    _httpx = None


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """Normalized tool call returned by the chat completions API."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ChatResult:
    """Normalized response from a chat completion request."""

    content: str
    reasoning_content: str
    tool_calls: tuple[ToolCallRequest, ...]
    finish_reason: str | None
    model: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float


def _extract_reasoning(message: Any) -> str:
    direct = getattr(message, "reasoning_content", None)
    if isinstance(direct, str) and direct:
        return direct
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        val = extra.get("reasoning_content") or extra.get("reasoning")
        if isinstance(val, str):
            return val
    return ""


def _build_extra_body(reasoning_effort: str | None) -> dict[str, Any] | None:
    if not reasoning_effort:
        return None
    effort = reasoning_effort.strip().lower()
    if effort not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort '{reasoning_effort}'. "
            f"Expected one of: {sorted(VALID_REASONING_EFFORTS)}"
        )
    if effort == "off":
        return {"chat_template_kwargs": {"effort": "off"}}
    return {"reasoning_effort": effort}


def _is_reasoning_bad_request(exc: BadRequestError) -> bool:
    text = str(exc).lower()
    return "reasoning_effort" in text or "chat_template_kwargs" in text or "effort" in text


class LlamaCppClient:
    """Async client for a remote or local llama.cpp OpenAI-compatible endpoint."""

    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.request_timeout,
            max_retries=1,
        )
        self._cached_model: str | None = None
        self._cached_model_ts: float = 0.0

    async def resolve_model(self, force_refresh: bool = False) -> str:
        """Resolve the active model ID, discovering from /v1/models when set to auto."""
        configured = self.config.model.strip()
        if configured and configured.lower() != "auto":
            return configured

        now = time.monotonic()
        if (
            not force_refresh
            and self._cached_model is not None
            and (now - self._cached_model_ts) < 60.0
        ):
            return self._cached_model

        try:
            models = await self._client.models.list()
        except (APIConnectionError, APITimeoutError) as exc:
            raise RuntimeError(
                f"Cannot reach llama.cpp server at {self.config.base_url}: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to query /v1/models at {self.config.base_url}: {exc}"
            ) from exc

        data = getattr(models, "data", None) or []
        if not data:
            raise RuntimeError(
                f"llama.cpp server at {self.config.base_url} returned no loaded models."
            )

        model_id = getattr(data[0], "id", None)
        if not isinstance(model_id, str) or not model_id:
            raise RuntimeError(
                f"llama.cpp server at {self.config.base_url} returned an invalid model entry."
            )

        self._cached_model = model_id
        self._cached_model_ts = now
        return model_id

    async def _fetch_props(self) -> dict[str, Any] | None:
        props_url = f"{self.config.server_root_url}/props"
        try:
            if _httpx is not None:
                async with _httpx.AsyncClient(timeout=5.0) as http:
                    resp = await http.get(props_url)
                    if resp.status_code == 200:
                        data = resp.json()
                        return data if isinstance(data, dict) else None
                    return None

            def _sync_get() -> dict[str, Any] | None:
                req = urllib.request.Request(props_url, method="GET")
                with urllib.request.urlopen(req, timeout=5.0) as resp:  # noqa: S310
                    if resp.status != 200:
                        return None
                    parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                    return parsed if isinstance(parsed, dict) else None

            return await asyncio.to_thread(_sync_get)
        except Exception:
            return None

    async def get_status(self) -> dict[str, Any]:
        """Probe /v1/models and llama.cpp /props to inspect server readiness."""
        status: dict[str, Any] = {
            "reachable": False,
            "base_url": self.config.base_url,
            "configured_model": self.config.model,
            "active_model": None,
            "available_models": [],
            "n_ctx": None,
            "total_slots": None,
            "model_ftype": None,
            "supports_tools": None,
            "reasoning_effort_levels": None,
            "error": None,
        }

        try:
            models = await self._client.models.list()
            data = getattr(models, "data", None) or []
            available = [m.id for m in data if getattr(m, "id", None)]
            status["available_models"] = available
            status["reachable"] = True

            if self.config.model.strip().lower() == "auto":
                status["active_model"] = available[0] if available else None
                if available:
                    self._cached_model = available[0]
                    self._cached_model_ts = time.monotonic()
            else:
                status["active_model"] = self.config.model

            for item in data:
                if getattr(item, "id", None) == status["active_model"]:
                    meta = getattr(item, "meta", None)
                    if isinstance(meta, dict) and meta.get("n_ctx") is not None:
                        status["n_ctx"] = meta.get("n_ctx")
                    break
        except Exception as exc:
            status["error"] = f"Failed to connect to {self.config.base_url}: {exc}"
            return status

        props = await self._fetch_props()
        if props:
            default_gen = props.get("default_generation_settings")
            if isinstance(default_gen, dict) and default_gen.get("n_ctx") is not None:
                status["n_ctx"] = default_gen.get("n_ctx")
            if props.get("total_slots") is not None:
                status["total_slots"] = props.get("total_slots")
            if props.get("model_ftype") is not None:
                status["model_ftype"] = props.get("model_ftype")
            caps = props.get("chat_template_caps")
            if isinstance(caps, dict):
                status["supports_tools"] = caps.get("supports_tools")
                status["reasoning_effort_levels"] = caps.get("reasoning_effort_levels")

        return status

    async def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        timeout_s: float | None = None,
    ) -> ChatResult:
        """Execute a chat completion call with optional tools and reasoning effort."""
        model = await self.resolve_model()
        effective_effort = (
            reasoning_effort if reasoning_effort is not None else self.config.reasoning_effort
        )
        extra_body = _build_extra_body(effective_effort)
        effective_timeout = (
            timeout_s if timeout_s is not None else self.config.request_timeout
        )

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": (
                self.config.default_temperature if temperature is None else temperature
            ),
            "max_tokens": (
                self.config.default_max_tokens if max_tokens is None else max_tokens
            ),
        }
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        if tools:
            kwargs["tools"] = tools
        if extra_body:
            kwargs["extra_body"] = extra_body

        started = time.monotonic()
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            if extra_body and _is_reasoning_bad_request(exc):
                kwargs.pop("extra_body", None)
                response = await self._client.chat.completions.create(**kwargs)
            else:
                raise RuntimeError(
                    f"llama.cpp rejected request at {self.config.base_url}: {exc}"
                ) from exc
        except APITimeoutError as exc:
            raise RuntimeError(
                f"Request to llama.cpp at {self.config.base_url} timed out after "
                f"{effective_timeout:.1f}s: {exc}"
            ) from exc
        except APIConnectionError as exc:
            raise RuntimeError(
                f"Cannot reach llama.cpp server at {self.config.base_url}: {exc}"
            ) from exc

        elapsed_s = time.monotonic() - started
        choice = response.choices[0]
        msg = choice.message
        raw_calls = getattr(msg, "tool_calls", None) or []
        parsed_calls = tuple(
            ToolCallRequest(
                id=str(getattr(tc, "id", "") or f"call_{idx}"),
                name=str(tc.function.name),
                arguments=str(tc.function.arguments or "{}"),
            )
            for idx, tc in enumerate(raw_calls)
            if getattr(tc, "function", None) is not None
        )

        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

        return ChatResult(
            content=msg.content or "",
            reasoning_content=_extract_reasoning(msg),
            tool_calls=parsed_calls,
            finish_reason=getattr(choice, "finish_reason", None),
            model=getattr(response, "model", None) or model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_s=elapsed_s,
        )
