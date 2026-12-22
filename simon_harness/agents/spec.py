"""Frozen data contracts for multi-agent coordination and arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    role: str
    domain: str
    allowed_tools: Any
    memory_scenes: Any
    context_budget: int = 384
    allow_irreversible: bool = False


@dataclass(frozen=True)
class AgentProposal:
    agent_id: str
    domain: str
    action_tool: str
    action_args: Any
    resource_slot: Any
    deadline_min: int
    is_critical: bool = False
    requires_review: bool = False
    memory_deps: Any = None
    certificate_ok: bool = True
    certificate_reason: str = ""
    hold_token: str | None = None
    confidence: float = 1.0
    goal: Any = None
    label: str = ""


ARBITER_STATUSES = (
    "approved",
    "awaiting_review",
    "clarify",
    "rejected_memory",
    "deferred_conflict",
)


@dataclass(frozen=True)
class ArbiterVerdict:
    agent_id: str
    action_tool: str
    status: str
    reason: str
    resource_slot: Any
    hold_token: str | None = None
    rolled_back: bool = False
    proposal: AgentProposal | None = None


@dataclass(frozen=True)
class CoordinationReport:
    verdicts: list[ArbiterVerdict] = field(default_factory=list)
    approved: list[ArbiterVerdict] = field(default_factory=list)
    clarifying: list[ArbiterVerdict] = field(default_factory=list)
    rejected_memory: list[ArbiterVerdict] = field(default_factory=list)
    deferred_conflicts: list[ArbiterVerdict] = field(default_factory=list)
    awaiting_review: list[ArbiterVerdict] = field(default_factory=list)
    collisions_prevented: int = 0
    holds_rolled_back: int = 0
    trace_events: list[Any] = field(default_factory=list)


__all__ = [
    "AgentSpec",
    "AgentProposal",
    "ARBITER_STATUSES",
    "ArbiterVerdict",
    "CoordinationReport",
]
