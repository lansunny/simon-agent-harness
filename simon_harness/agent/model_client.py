"""Pure-stdlib model clients with resilience gates and secret-safe errors."""

from __future__ import annotations

import inspect
import json
import os
import ssl
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol
from urllib.request import Request

from ..runtime.resilience import (
    DependencyFailure,
    FailureKind,
    classify_failure,
)

urlopen = urllib.request.urlopen
_ORIGINAL_URLOPEN = urlopen


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: Any


@dataclass
class ModelResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    raw: Any = None


class ModelClient(Protocol):
    def complete(
        self,
        messages,
        *,
        tools=None,
        response_format=None,
    ) -> ModelResponse: ...


def _coerce_tool_call(raw: Any, index: int) -> ToolCall:
    if isinstance(raw, ToolCall):
        return raw
    if not isinstance(raw, dict):
        return ToolCall(f"call-{index}", str(raw), {})
    if "function" in raw and isinstance(raw["function"], dict):
        function = raw["function"]
        name = function.get("name", "")
        raw_args = function.get("arguments", {})
    else:
        name = raw.get("name", "")
        raw_args = raw.get("arguments", raw.get("args", {}))
    if isinstance(raw_args, str):
        if raw_args.strip():
            try:
                arguments = json.loads(raw_args)
            except Exception:
                arguments = {"_raw": raw_args}
        else:
            arguments = {}
    elif isinstance(raw_args, dict):
        arguments = raw_args
    else:
        arguments = {}
    return ToolCall(
        call_id=str(raw.get("id", raw.get("call_id", f"call-{index}"))),
        name=str(name),
        arguments=arguments,
    )


def _coerce_response(value: Any, model: str) -> ModelResponse:
    if isinstance(value, ModelResponse):
        if not value.model:
            value.model = model
        if value.tool_calls is None:
            value.tool_calls = []
        if value.usage is None:
            value.usage = {}
        return value
    if isinstance(value, str):
        return ModelResponse(
            content=value,
            tool_calls=[],
            usage={},
            model=model,
            raw=None,
        )
    if isinstance(value, dict):
        raw_calls = value.get("tool_calls") or []
        calls = [
            _coerce_tool_call(item, index)
            for index, item in enumerate(raw_calls)
        ]
        content = value.get("content", "")
        return ModelResponse(
            content="" if content is None else str(content),
            tool_calls=calls,
            usage=dict(value.get("usage") or {}),
            model=str(value.get("model") or model),
            raw=value.get("raw", value),
        )
    raise ValueError(f"unsupported mock response type: {type(value).__name__}")


def _call_mock_fn(fn: Callable, messages, tools, response_format):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(messages, tools, response_format)
    values = {
        "messages": messages,
        "tools": tools,
        "response_format": response_format,
    }
    fallback = (messages, tools, response_format)
    positional = []
    keyword_only = []
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
            keyword_only.append(param)
        else:
            positional.append(param)
    args = []
    for index, param in enumerate(positional):
        if param.name in values:
            args.append(values[param.name])
        elif param.default is not inspect.Parameter.empty:
            args.append(param.default)
        elif index < len(fallback):
            args.append(fallback[index])
        else:
            args.append(None)
    if has_varargs and len(fallback) > len(positional):
        args.extend(fallback[len(positional):])
    kwargs = {}
    for param in keyword_only:
        if param.name in values:
            kwargs[param.name] = values[param.name]
        elif param.default is inspect.Parameter.empty:
            kwargs[param.name] = None
    return fn(*args, **kwargs)


class MockModelClient:
    """Deterministic offline model client enforcing resilience gates."""

    def __init__(
        self,
        responses_or_fn,
        *,
        model: str = "mock-model",
        breaker=None,
        budget=None,
        scope=None,
    ) -> None:
        self.model = model
        self.breaker = breaker
        self.budget = budget
        self.scope = scope
        if callable(responses_or_fn):
            self._fn = responses_or_fn
            self._responses = None
        else:
            self._fn = None
            if isinstance(responses_or_fn, (ModelResponse, str, dict)):
                items = [responses_or_fn]
            else:
                items = list(responses_or_fn)
            self._responses = iter(items)

    def _admit(self) -> None:
        if self.scope is not None:
            self.scope.check()
        if self.breaker is not None and not self.breaker.allow():
            raise DependencyFailure(
                FailureKind.CIRCUIT_OPEN,
                retryable=False,
                detail="circuit breaker is open",
            )
        if self.budget is not None:
            self.budget.consume(calls=1)

    def complete(
        self,
        messages,
        *,
        tools=None,
        response_format=None,
    ) -> ModelResponse:
        self._admit()
        try:
            if self._fn is not None:
                raw = _call_mock_fn(
                    self._fn, messages, tools, response_format
                )
            else:
                try:
                    raw = next(self._responses)
                except StopIteration:
                    raise DependencyFailure(
                        FailureKind.UNKNOWN,
                        retryable=False,
                        detail="mock responses exhausted",
                    ) from None
            response = _coerce_response(raw, self.model)
        except Exception:
            if self.breaker is not None:
                self.breaker.record_failure()
            raise
        if self.breaker is not None:
            self.breaker.record_success()
        return response


class OpenAICompatibleClient:
    """OpenAI-compatible ``/chat/completions`` client using urllib only."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        breaker=None,
        budget=None,
        scope=None,
        timeout: float = 45,
        temperature: float = 0,
    ) -> None:
        if not isinstance(api_key, str) or not api_key:
            raise ValueError("api_key is required")
        if not isinstance(base_url, str) or not base_url:
            raise ValueError("base_url is required")
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.breaker = breaker
        self.budget = budget
        self.scope = scope
        self.timeout = timeout
        self.temperature = temperature

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    @property
    def api_key(self) -> str:
        return self._api_key

    def _sanitize(self, text: str) -> str:
        if self._api_key:
            return str(text).replace(self._api_key, "[redacted]")
        return str(text)

    def _admit(self) -> None:
        if self.scope is not None:
            self.scope.check()
        if self.breaker is not None and not self.breaker.allow():
            raise DependencyFailure(
                FailureKind.CIRCUIT_OPEN,
                retryable=False,
                detail="circuit breaker is open",
            )
        if self.budget is not None:
            self.budget.consume(calls=1)

    def _do_urlopen(self, request, **kwargs):
        opener = globals().get("urlopen", _ORIGINAL_URLOPEN)
        if (
            opener is _ORIGINAL_URLOPEN
            and urllib.request.urlopen is not _ORIGINAL_URLOPEN
        ):
            opener = urllib.request.urlopen
        return opener(request, **kwargs)

    def _open_request(self, request, kwargs):
        try:
            return self._do_urlopen(request, **kwargs)
        except TypeError as exc:
            if "context" in kwargs and "context" in str(exc):
                fallback = dict(kwargs)
                fallback.pop("context", None)
                return self._do_urlopen(request, **fallback)
            raise

    def complete(
        self,
        messages,
        *,
        tools=None,
        response_format=None,
    ) -> ModelResponse:
        self._admit()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": False,
        }
        if tools is not None:
            payload["tools"] = tools
        if response_format is not None:
            payload["response_format"] = response_format
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.endpoint,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self._api_key,
            },
            method="POST",
        )
        try:
            kwargs: dict[str, Any] = {"timeout": self.timeout}
            if self.endpoint.lower().startswith("https://"):
                kwargs["context"] = ssl.create_default_context()
            with self._open_request(request, kwargs) as response:
                raw = json.load(response)
            return self._parse_response(raw)
        except Exception as exc:
            failure = classify_failure(exc)
            detail = self._sanitize(str(exc) or type(exc).__name__)
            failure = DependencyFailure(
                failure.kind,
                retryable=failure.retryable,
                detail=detail,
            )
            if self.breaker is not None:
                self.breaker.record_failure()
            raise failure from None

    def _parse_response(self, raw: Any) -> ModelResponse:
        if not isinstance(raw, dict):
            raise ValueError("invalid model response")
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("response has no choices")
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first, dict) else {}
        if not isinstance(message, dict):
            message = {}
        content = message.get("content")
        if content is None:
            content = ""
        raw_calls = message.get("tool_calls") or []
        tool_calls = [
            _coerce_tool_call(item, index)
            for index, item in enumerate(raw_calls)
        ]
        usage = raw.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        model = raw.get("model")
        if not isinstance(model, str) or not model:
            model = self.model
        response = ModelResponse(
            content=str(content),
            tool_calls=tool_calls,
            usage=usage,
            model=model,
            raw=raw,
        )
        if self.breaker is not None:
            self.breaker.record_success()
        return response

    @classmethod
    def from_simon_env(cls, simon_root=None) -> "OpenAICompatibleClient":
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        base_url = os.environ.get(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        )
        if not api_key and simon_root is not None:
            api_key, model, base_url = _load_config_from_root(simon_root)
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not configured; no network call was made"
            )
        return cls(api_key, base_url, model)


def _load_config_from_root(simon_root) -> tuple[str, str, str]:
    """Only called when simon_root is explicitly supplied."""
    root = Path(simon_root)
    json_path = root / "simon_config.json"
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        api_key = data.get("api_key") or data.get("deepseek_api_key")
        model = data.get("model") or data.get("deepseek_model") or "deepseek-chat"
        base = (
            data.get("base_url")
            or data.get("deepseek_base_url")
            or "https://api.deepseek.com"
        )
        if api_key:
            return str(api_key), str(model), str(base)
    module_path = root / "simon_config.py"
    if module_path.is_file():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_simon_local_config", module_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        getter = getattr(module, "config", None) or getattr(
            module, "get_config", None
        )
        if callable(getter):
            value = getter()
        else:
            value = {
                "api_key": getattr(
                    module, "api_key", getattr(module, "DEEPSEEK_API_KEY", "")
                ),
                "model": getattr(module, "model", "deepseek-chat"),
                "base_url": getattr(
                    module, "base_url", "https://api.deepseek.com"
                ),
            }
        if isinstance(value, tuple) and len(value) >= 3:
            return str(value[0]), str(value[1]), str(value[2])
        if isinstance(value, dict):
            api_key = value.get("api_key") or value.get("deepseek_api_key")
            if api_key:
                return (
                    str(api_key),
                    str(
                        value.get("model")
                        or value.get("deepseek_model")
                        or "deepseek-chat"
                    ),
                    str(
                        value.get("base_url")
                        or value.get("deepseek_base_url")
                        or "https://api.deepseek.com"
                    ),
                )
    raise RuntimeError(
        "No model configuration found for the supplied simon_root"
    )


__all__ = [
    "ToolCall",
    "ModelResponse",
    "ModelClient",
    "OpenAICompatibleClient",
    "MockModelClient",
]
