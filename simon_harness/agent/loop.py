"""Bounded tool-using agent loop with context budget and verification repair."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ..memory import (
    ContextBudgetError,
    ContextBudgeter,
    ContextItem,
    bound_tool_result,
)
from ..runtime.resilience import DependencyFailure, FailureKind
from ..tools.registry import ToolCallResult
from ..trace.recorder import TraceRecorder
from .model_client import ModelResponse, ToolCall


@dataclass(frozen=True)
class AgentLoopResult:
    agent_id: str
    status: str
    output: str
    validated_value: Any = None
    turns: int = 0
    repairs: int = 0
    tool_results: tuple[ToolCallResult, ...] = ()
    hold_tokens: tuple[str, ...] = ()
    context_dropped: tuple[str, ...] = ()
    error: str = ""


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n".join(_as_text(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    return str(value)


def _as_tool_call(item: Any, index: int) -> ToolCall:
    if isinstance(item, ToolCall):
        return item
    if isinstance(item, dict):
        arguments = item.get("arguments", item.get("args", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except Exception:
                arguments = {"_raw": arguments}
        return ToolCall(
            call_id=str(item.get("call_id", item.get("id", f"call-{index}"))),
            name=str(item.get("name", item.get("tool_name", ""))),
            arguments=arguments,
        )
    return ToolCall(
        call_id=getattr(item, "call_id", f"call-{index}"),
        name=getattr(item, "name", ""),
        arguments=getattr(item, "arguments", {}),
    )


class AgentLoop:
    """Budgeted model/tool loop with allowlists and validation repair."""

    def __init__(
        self,
        model_client,
        registry,
        *,
        agent_id: str = "agent",
        allowed_tools=None,
        allow_irreversible: bool = False,
        context_budget: int = 512,
        max_turns: int = 4,
        max_repairs: int = 1,
        validator=None,
        trace=None,
        scope=None,
    ) -> None:
        self.model_client = model_client
        self.registry = registry
        self.agent_id = agent_id
        if isinstance(allowed_tools, str):
            self.allowed_tools = (allowed_tools,)
        elif allowed_tools is None:
            self.allowed_tools = None
        else:
            self.allowed_tools = tuple(allowed_tools)
        self.allow_irreversible = bool(allow_irreversible)
        self.context_budget = int(context_budget)
        self.max_turns = int(max_turns)
        self.max_repairs = max(0, int(max_repairs))
        self.validator = validator
        self.trace = (
            trace
            if trace is not None
            else TraceRecorder(
                session_id=str(agent_id), deterministic=True
            )
        )
        self.scope = scope
        self.budgeter = ContextBudgeter(self.context_budget)

    def _record(self, event_type: str, payload: Any) -> None:
        if self.trace is not None:
            self.trace.record(
                event_type, payload, agent_id=self.agent_id
            )

    def _result(
        self,
        status: str,
        *,
        output: str = "",
        validated_value: Any = None,
        turns: int = 0,
        repairs: int = 0,
        tool_results=(),
        hold_tokens=(),
        context_dropped=(),
        error: str = "",
    ) -> AgentLoopResult:
        return AgentLoopResult(
            agent_id=self.agent_id,
            status=status,
            output=output,
            validated_value=validated_value,
            turns=turns,
            repairs=repairs,
            tool_results=tuple(tool_results),
            hold_tokens=tuple(hold_tokens),
            context_dropped=tuple(context_dropped),
            error=error,
        )

    def _bounded_tool_content(self, result: ToolCallResult) -> str:
        if isinstance(result.output, str):
            raw_output = result.output
        else:
            raw_output = json.dumps(
                result.output,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        max_units = max(16, min(128, self.context_budget))
        bounded = bound_tool_result(
            raw_output,
            max_units,
            f"tool:{result.tool_name}",
        )
        payload = {
            "call_id": result.call_id,
            "tool_name": result.tool_name,
            "ok": result.ok,
            "denied": result.denied,
            "hold_token": result.hold_token,
            "error": result.error,
            "output": bounded["text"],
            "truncated": bounded["truncated"],
            "source_ref": bounded["source_ref"],
        }
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

    @staticmethod
    def _dependency_status(exc: DependencyFailure) -> str:
        if exc.kind == FailureKind.BUDGET:
            return "budget_exceeded"
        return "error"

    def run(
        self,
        hard_constraints,
        active_state,
        *,
        verified_memory="",
        optional_history="",
        task_prompt="",
    ) -> AgentLoopResult:
        hard_text = _as_text(hard_constraints)
        active_text = _as_text(active_state)
        memory_text = _as_text(verified_memory)
        history_text = _as_text(optional_history)
        task_text = _as_text(task_prompt)
        items = [
            ContextItem(
                "hard_constraints",
                hard_text,
                0,
                "hard_constraints",
            ),
            ContextItem("active_state", active_text, 1, "active_state"),
        ]
        if task_text:
            items.append(
                ContextItem("task_prompt", task_text, 1, "task_prompt")
            )
        if memory_text:
            items.append(
                ContextItem(
                    "verified_memory",
                    memory_text,
                    2,
                    "verified_memory",
                )
            )
        if history_text:
            items.append(
                ContextItem(
                    "optional_history",
                    history_text,
                    3,
                    "optional_history",
                )
            )
        try:
            assembled = self.budgeter.assemble(items)
        except ContextBudgetError as exc:
            message = str(exc) or "context budget exceeded"
            self._record(
                "context_budget_error",
                {"error": message},
            )
            return self._result(
                "budget_exceeded",
                error=message,
            )

        dropped_keys = tuple(assembled.truncated_keys)
        if dropped_keys:
            self._record(
                "context_dropped",
                {
                    "keys": list(dropped_keys),
                    "used_units": assembled.used_units,
                    "max_units": assembled.max_units,
                },
            )
        kept = {item.key: item.text for item in assembled.kept}
        system_parts = []
        for key in (
            "hard_constraints",
            "active_state",
            "verified_memory",
            "optional_history",
        ):
            value = kept.get(key)
            if value:
                system_parts.append(f"{key.upper()}:\n{value}")
        system_content = (
            "\n\n".join(system_parts)
            if system_parts
            else "You are a bounded personal agent with tool access."
        )
        user_content = kept.get("task_prompt") or "Complete the requested task."
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        tool_schemas = self.registry.schemas(
            allowed_tools=self.allowed_tools
        )

        turns = 0
        repairs = 0
        tool_results: list[ToolCallResult] = []
        hold_tokens: list[str] = []
        last_output = ""

        for turn_index in range(max(0, self.max_turns)):
            if self.scope is not None:
                try:
                    self.scope.check()
                except DependencyFailure as exc:
                    status = self._dependency_status(exc)
                    self._record(
                        "scope_error",
                        {"kind": str(exc.kind), "error": str(exc)},
                    )
                    return self._result(
                        status,
                        output=last_output,
                        turns=turns,
                        repairs=repairs,
                        tool_results=tool_results,
                        hold_tokens=hold_tokens,
                        context_dropped=dropped_keys,
                        error=str(exc),
                    )
                except Exception as exc:
                    message = str(exc) or type(exc).__name__
                    self._record("scope_error", {"error": message})
                    return self._result(
                        "error",
                        output=last_output,
                        turns=turns,
                        repairs=repairs,
                        tool_results=tool_results,
                        hold_tokens=hold_tokens,
                        context_dropped=dropped_keys,
                        error=message,
                    )
            turns += 1
            try:
                response = self.model_client.complete(
                    messages,
                    tools=tool_schemas,
                    response_format=None,
                )
            except DependencyFailure as exc:
                status = self._dependency_status(exc)
                self._record(
                    "model_error",
                    {"kind": str(exc.kind), "error": str(exc)},
                )
                return self._result(
                    status,
                    output=last_output,
                    turns=turns,
                    repairs=repairs,
                    tool_results=tool_results,
                    hold_tokens=hold_tokens,
                    context_dropped=dropped_keys,
                    error=str(exc),
                )
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                self._record("model_error", {"error": message})
                return self._result(
                    "error",
                    output=last_output,
                    turns=turns,
                    repairs=repairs,
                    tool_results=tool_results,
                    hold_tokens=hold_tokens,
                    context_dropped=dropped_keys,
                    error=message,
                )
            if not isinstance(response, ModelResponse):
                message = "model client did not return ModelResponse"
                self._record("model_error", {"error": message})
                return self._result(
                    "error",
                    output=last_output,
                    turns=turns,
                    repairs=repairs,
                    tool_results=tool_results,
                    hold_tokens=hold_tokens,
                    context_dropped=dropped_keys,
                    error=message,
                )
            raw_calls = list(response.tool_calls or [])
            tool_calls = [
                _as_tool_call(item, index)
                for index, item in enumerate(raw_calls)
            ]
            self._record(
                "model_response",
                {
                    "turn": turns,
                    "model": response.model,
                    "content_preview": (
                        response.content or ""
                    )[:200],
                    "tool_calls": [
                        {
                            "call_id": call.call_id,
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                        for call in tool_calls
                    ],
                    "usage": response.usage,
                },
            )

            if tool_calls:
                assistant_message = {
                    "role": "assistant",
                    "content": response.content or "",
                    "tool_calls": [
                        {
                            "id": call.call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments,
                                    ensure_ascii=False,
                                    sort_keys=True,
                                    default=str,
                                ),
                            },
                        }
                        for call in tool_calls
                    ],
                }
                messages.append(assistant_message)
                denied_result = None
                for call in tool_calls:
                    self._record(
                        "tool_call",
                        {
                            "call_id": call.call_id,
                            "tool_name": call.name,
                            "arguments": call.arguments,
                            "agent_id": self.agent_id,
                        },
                    )
                    result = self.registry.execute(
                        call.call_id,
                        call.name,
                        call.arguments,
                        allowed_tools=self.allowed_tools,
                        allow_irreversible=self.allow_irreversible,
                        agent_id=self.agent_id,
                    )
                    tool_results.append(result)
                    if result.hold_token:
                        hold_tokens.append(result.hold_token)
                    content = self._bounded_tool_content(result)
                    self._record(
                        "tool_result",
                        {
                            "call_id": result.call_id,
                            "tool_name": result.tool_name,
                            "ok": result.ok,
                            "denied": result.denied,
                            "hold_token": result.hold_token,
                            "error": result.error,
                            "truncated": bool(
                                json.loads(content).get("truncated")
                            ),
                        },
                    )
                    if result.denied and denied_result is None:
                        denied_result = result
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": result.call_id,
                            "name": result.tool_name,
                            "content": content,
                        }
                    )
                if denied_result is not None:
                    self._record(
                        "agent_denied",
                        {
                            "tool_name": denied_result.tool_name,
                            "error": denied_result.error,
                        },
                    )
                    return self._result(
                        "denied",
                        output=response.content or "",
                        turns=turns,
                        repairs=repairs,
                        tool_results=tool_results,
                        hold_tokens=hold_tokens,
                        context_dropped=dropped_keys,
                        error=denied_result.error or "denied",
                    )
                if turn_index + 1 >= self.max_turns:
                    return self._result(
                        "max_turns",
                        output=response.content or "",
                        turns=turns,
                        repairs=repairs,
                        tool_results=tool_results,
                        hold_tokens=hold_tokens,
                        context_dropped=dropped_keys,
                        error="max_turns reached with pending tool calls",
                    )
                continue

            final_text = (
                response.content
                if isinstance(response.content, str)
                else ""
            )
            last_output = final_text
            if self.validator is None:
                self._record(
                    "final",
                    {"turn": turns, "output_preview": final_text[:200]},
                )
                return self._result(
                    "ok",
                    output=final_text,
                    validated_value=final_text,
                    turns=turns,
                    repairs=repairs,
                    tool_results=tool_results,
                    hold_tokens=hold_tokens,
                    context_dropped=dropped_keys,
                )
            try:
                validated_value, issue = self.validator(final_text)
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                self._record("validation", {"ok": False, "error": message})
                return self._result(
                    "error",
                    output=final_text,
                    turns=turns,
                    repairs=repairs,
                    tool_results=tool_results,
                    hold_tokens=hold_tokens,
                    context_dropped=dropped_keys,
                    error=message,
                )
            issue_text = "" if issue is None else str(issue)
            self._record(
                "validation",
                {
                    "ok": not bool(issue_text),
                    "issue": issue_text,
                    "turn": turns,
                    "repairs": repairs,
                },
            )
            if not issue_text:
                return self._result(
                    "ok",
                    output=final_text,
                    validated_value=validated_value,
                    turns=turns,
                    repairs=repairs,
                    tool_results=tool_results,
                    hold_tokens=hold_tokens,
                    context_dropped=dropped_keys,
                )
            if (
                repairs < self.max_repairs
                and turn_index + 1 < self.max_turns
            ):
                repairs += 1
                self._record(
                    "repair",
                    {"issue": issue_text, "repair": repairs},
                )
                messages.append(
                    {"role": "assistant", "content": final_text}
                )
                messages.append({"role": "user", "content": issue_text})
                continue
            return self._result(
                "invalid",
                output=final_text,
                turns=turns,
                repairs=repairs,
                tool_results=tool_results,
                hold_tokens=hold_tokens,
                context_dropped=dropped_keys,
                error=issue_text or "invalid output",
            )

        return self._result(
            "max_turns",
            output=last_output,
            turns=turns,
            repairs=repairs,
            tool_results=tool_results,
            hold_tokens=hold_tokens,
            context_dropped=dropped_keys,
            error="max turns exhausted",
        )


__all__ = ["AgentLoopResult", "AgentLoop"]
