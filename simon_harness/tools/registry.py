"""Tool specifications, side-effect stratification, and reversible holds."""

from __future__ import annotations

import copy
import inspect
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class SideEffectLevel(str, Enum):
    READ_ONLY = "read_only"
    REVERSIBLE_HOLD = "reversible_hold"
    IRREVERSIBLE_COMMIT = "irreversible_commit"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    side_effect: SideEffectLevel
    handler: Callable[..., Any]
    rollback_handler: Callable[..., Any] | None = None
    domain: str = "general"
    schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolCallResult:
    call_id: str
    tool_name: str
    ok: bool
    output: Any
    side_effect: SideEffectLevel | None = None
    hold_token: str | None = None
    error: str = ""
    denied: bool = False


def _invoke_flexible(
    fn: Callable[..., Any],
    values: dict[str, Any],
    fallback: tuple[Any, ...],
) -> Any:
    """Call a handler with a canonical binding set while tolerating short signatures."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*fallback)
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
            value = values[param.name]
        elif param.default is not inspect.Parameter.empty:
            value = param.default
        elif index < len(fallback):
            value = fallback[index]
        else:
            value = None
        args.append(value)
    if has_varargs and len(fallback) > len(positional):
        args.extend(fallback[len(positional):])
    kwargs = {}
    for param in keyword_only:
        if param.name in values:
            kwargs[param.name] = values[param.name]
        elif param.default is not inspect.Parameter.empty:
            continue
        else:
            kwargs[param.name] = None
    return fn(*args, **kwargs)


class ToolRegistry:
    """Thread-safe registry with allowlists, holds, and rollback support."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._holds: dict[str, dict[str, Any]] = {}
        self._seq = 0
        self._lock = threading.RLock()

    def register(self, spec: ToolSpec) -> None:
        with self._lock:
            if spec.name in self._specs:
                raise ValueError(f"duplicate tool name: {spec.name}")
            self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        with self._lock:
            return self._specs.get(name)

    def names(self) -> list[str]:
        with self._lock:
            return list(self._specs)

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._specs

    def schemas(self, allowed_tools=None) -> list[dict[str, Any]]:
        if allowed_tools is not None:
            if isinstance(allowed_tools, str):
                allowed = {allowed_tools}
            else:
                allowed = set(allowed_tools)
        else:
            allowed = None
        with self._lock:
            specs = list(self._specs.values())
        result = []
        for spec in specs:
            if allowed is not None and spec.name not in allowed:
                continue
            parameters = (
                copy.deepcopy(spec.schema)
                if spec.schema is not None
                else {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                }
            )
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": parameters,
                    },
                }
            )
        return result

    def execute(
        self,
        call_id: str,
        name: str,
        args: Any,
        *,
        allowed_tools=None,
        allow_irreversible: bool = False,
        agent_id: str = "agent",
    ) -> ToolCallResult:
        with self._lock:
            spec = self._specs.get(name)
            if spec is None:
                return ToolCallResult(
                    call_id=call_id,
                    tool_name=name,
                    ok=False,
                    output=None,
                    side_effect=None,
                    error="unknown_tool",
                    denied=False,
                )
            if allowed_tools is not None:
                if isinstance(allowed_tools, str):
                    allowed = {allowed_tools}
                else:
                    allowed = set(allowed_tools)
                if name not in allowed:
                    return ToolCallResult(
                        call_id=call_id,
                        tool_name=name,
                        ok=False,
                        output=None,
                        side_effect=spec.side_effect,
                        error="tool_not_allowed",
                        denied=True,
                    )
            if (
                spec.side_effect == SideEffectLevel.IRREVERSIBLE_COMMIT
                and not allow_irreversible
            ):
                return ToolCallResult(
                    call_id=call_id,
                    tool_name=name,
                    ok=False,
                    output=None,
                    side_effect=spec.side_effect,
                    error="irreversible_requires_arbiter",
                    denied=True,
                )
            payload_args = {} if args is None else args
            hold_token = None
            if spec.side_effect == SideEffectLevel.REVERSIBLE_HOLD:
                self._seq += 1
                hold_token = f"hold-{self._seq}"
            values = {
                "args": payload_args,
                "arguments": payload_args,
                "payload": payload_args,
                "agent_id": agent_id,
                "agent": agent_id,
                "call_id": call_id,
                "hold_token": hold_token,
                "token": hold_token,
            }
            try:
                output = _invoke_flexible(
                    spec.handler,
                    values,
                    (payload_args, agent_id, hold_token),
                )
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                return ToolCallResult(
                    call_id=call_id,
                    tool_name=name,
                    ok=False,
                    output=None,
                    side_effect=spec.side_effect,
                    hold_token=None,
                    error=message,
                    denied=False,
                )
            if spec.side_effect == SideEffectLevel.REVERSIBLE_HOLD:
                self._holds[hold_token] = {
                    "hold_token": hold_token,
                    "tool_name": name,
                    "call_id": call_id,
                    "agent_id": agent_id,
                    "args": payload_args,
                    "output": output,
                    "spec": spec,
                }
            return ToolCallResult(
                call_id=call_id,
                tool_name=name,
                ok=True,
                output=output,
                side_effect=spec.side_effect,
                hold_token=hold_token,
                error="",
                denied=False,
            )

    def rollback(self, hold_token: str) -> bool:
        with self._lock:
            record = self._holds.get(hold_token)
            if record is None:
                return False
            spec = record["spec"]
            handler = spec.rollback_handler
            if handler is None:
                self._holds.pop(hold_token, None)
                return True
            values = {
                "payload": record["output"],
                "output": record["output"],
                "result": record["output"],
                "args": record["args"],
                "arguments": record["args"],
                "agent_id": record["agent_id"],
                "agent": record["agent_id"],
                "hold_token": hold_token,
                "token": hold_token,
                "call_id": record["call_id"],
            }
            fallback = (
                record["output"]
                if record["output"] is not None
                else record["args"],
                record["agent_id"],
                hold_token,
                record["args"],
            )
            try:
                outcome = _invoke_flexible(handler, values, fallback)
            except Exception:
                return False
            if outcome is False:
                return False
            self._holds.pop(hold_token, None)
            return True

    def active_holds(self) -> list[dict[str, Any]]:
        with self._lock:
            result = []
            for record in self._holds.values():
                try:
                    args = copy.deepcopy(record["args"])
                except Exception:
                    args = record["args"]
                try:
                    output = copy.deepcopy(record["output"])
                except Exception:
                    output = record["output"]
                result.append(
                    {
                        "hold_token": record["hold_token"],
                        "tool_name": record["tool_name"],
                        "call_id": record["call_id"],
                        "agent_id": record["agent_id"],
                        "args": args,
                        "output": output,
                    }
                )
            return result

    def rollback_all(self) -> int:
        with self._lock:
            tokens = list(self._holds)
        count = 0
        for token in tokens:
            if self.rollback(token):
                count += 1
        return count


__all__ = [
    "SideEffectLevel",
    "ToolSpec",
    "ToolCallResult",
    "ToolRegistry",
]
