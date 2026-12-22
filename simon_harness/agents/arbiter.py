"""Verifiable arbiter: memory provenance, certificates, resources, authority."""

from __future__ import annotations

from typing import Any

from .spec import (
    AgentProposal,
    ArbiterVerdict,
    CoordinationReport,
)


class VerifiableArbiter:
    """Deterministic multi-proposal gatekeeper and resource arbitrator."""

    def __init__(self, wiki, registry=None, trace=None) -> None:
        self.wiki = wiki
        self.registry = registry
        self.trace = trace

    def _log(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        agent_id: str = "arbiter",
        local_events: list[Any],
    ) -> None:
        if self.trace is not None:
            event = self.trace.record(
                event_type, payload, agent_id=agent_id
            )
            local_events.append(event)
        else:
            local_events.append(
                {
                    "event_type": event_type,
                    "agent_id": agent_id,
                    "payload": payload,
                }
            )

    def _rollback(self, proposal: AgentProposal) -> bool:
        token = proposal.hold_token
        if not token or self.registry is None:
            return False
        try:
            return bool(self.registry.rollback(token))
        except Exception:
            return False

    def _verdict(
        self,
        proposal: AgentProposal,
        status: str,
        reason: str,
        *,
        rolled_back: bool = False,
    ) -> ArbiterVerdict:
        return ArbiterVerdict(
            agent_id=proposal.agent_id,
            action_tool=proposal.action_tool,
            status=status,
            reason=reason,
            resource_slot=proposal.resource_slot,
            hold_token=proposal.hold_token,
            rolled_back=rolled_back,
            proposal=proposal,
        )

    def arbitrate(
        self,
        proposals,
        *,
        now_ts: float | None = None,
        shared_busy_slots=(),
        require_review_for_critical: bool = False,
    ) -> CoordinationReport:
        proposals = list(proposals or ())
        verdicts: list[ArbiterVerdict] = []
        approved: list[ArbiterVerdict] = []
        clarifying: list[ArbiterVerdict] = []
        rejected_memory: list[ArbiterVerdict] = []
        deferred_conflicts: list[ArbiterVerdict] = []
        awaiting_review: list[ArbiterVerdict] = []
        local_events: list[Any] = []
        holds_rolled_back = 0

        def record_rollback(proposal: AgentProposal) -> bool:
            nonlocal holds_rolled_back
            rolled = self._rollback(proposal)
            if rolled:
                holds_rolled_back += 1
            return rolled

        # 1. Memory provenance gate.
        after_memory: list[AgentProposal] = []
        for proposal in proposals:
            if proposal.memory_deps:
                try:
                    ok, reasons = self.wiki.validate_dependencies(
                        proposal.memory_deps, now_ts=now_ts
                    )
                except Exception as exc:
                    ok = False
                    reasons = [f"memory_validator_error:{exc}"]
                if not ok:
                    rolled = record_rollback(proposal)
                    reason = (
                        "; ".join(str(item) for item in reasons)
                        if reasons
                        else "memory_dependencies_invalid"
                    )
                    verdict = self._verdict(
                        proposal,
                        "rejected_memory",
                        reason,
                        rolled_back=rolled,
                    )
                    rejected_memory.append(verdict)
                    verdicts.append(verdict)
                    self._log(
                        "arbiter_memory_rejected",
                        {
                            "agent_id": proposal.agent_id,
                            "action_tool": proposal.action_tool,
                            "status": "rejected_memory",
                            "reason": reason,
                            "resource_slot": proposal.resource_slot,
                            "hold_token": proposal.hold_token,
                            "rolled_back": rolled,
                        },
                        agent_id=proposal.agent_id,
                        local_events=local_events,
                    )
                    continue
            after_memory.append(proposal)

        # 2. Evidence certificate gate.
        remaining: list[AgentProposal] = []
        for proposal in after_memory:
            if not proposal.certificate_ok:
                rolled = record_rollback(proposal)
                reason = (
                    proposal.certificate_reason
                    or "evidence_certificate_missing"
                )
                verdict = self._verdict(
                    proposal,
                    "clarify",
                    reason,
                    rolled_back=rolled,
                )
                clarifying.append(verdict)
                verdicts.append(verdict)
                self._log(
                    "arbiter_clarify",
                    {
                        "agent_id": proposal.agent_id,
                        "action_tool": proposal.action_tool,
                        "status": "clarify",
                        "reason": reason,
                        "resource_slot": proposal.resource_slot,
                        "hold_token": proposal.hold_token,
                        "rolled_back": rolled,
                    },
                    agent_id=proposal.agent_id,
                    local_events=local_events,
                )
                continue
            remaining.append(proposal)

        # 3-5. Resource conflict, authority/review gate, approval.
        ordered = sorted(
            remaining,
            key=lambda p: (
                not p.is_critical,
                p.deadline_min,
                -float(p.confidence),
                p.agent_id,
            ),
        )
        claimed_slots = set(shared_busy_slots or ())
        collisions_prevented = 0
        for proposal in ordered:
            slot = proposal.resource_slot
            if slot is not None and slot in claimed_slots:
                collisions_prevented += 1
                rolled = record_rollback(proposal)
                reason = f"resource_conflict:{slot}"
                verdict = self._verdict(
                    proposal,
                    "deferred_conflict",
                    reason,
                    rolled_back=rolled,
                )
                deferred_conflicts.append(verdict)
                verdicts.append(verdict)
                self._log(
                    "arbiter_conflict_deferred",
                    {
                        "agent_id": proposal.agent_id,
                        "action_tool": proposal.action_tool,
                        "status": "deferred_conflict",
                        "reason": reason,
                        "resource_slot": slot,
                        "hold_token": proposal.hold_token,
                        "rolled_back": rolled,
                    },
                    agent_id=proposal.agent_id,
                    local_events=local_events,
                )
                continue
            if slot is not None:
                claimed_slots.add(slot)

            needs_review = bool(
                proposal.requires_review
                or (
                    require_review_for_critical
                    and proposal.is_critical
                )
            )
            if needs_review:
                reason = (
                    "critical_review_required"
                    if require_review_for_critical
                    and proposal.is_critical
                    and not proposal.requires_review
                    else "review_required"
                )
                verdict = self._verdict(
                    proposal,
                    "awaiting_review",
                    reason,
                )
                awaiting_review.append(verdict)
                verdicts.append(verdict)
                self._log(
                    "arbiter_awaiting_review",
                    {
                        "agent_id": proposal.agent_id,
                        "action_tool": proposal.action_tool,
                        "status": "awaiting_review",
                        "reason": reason,
                        "resource_slot": slot,
                        "hold_token": proposal.hold_token,
                        "rolled_back": False,
                    },
                    agent_id=proposal.agent_id,
                    local_events=local_events,
                )
                continue

            verdict = self._verdict(
                proposal,
                "approved",
                "approved",
            )
            approved.append(verdict)
            verdicts.append(verdict)
            self._log(
                "arbiter_approved",
                {
                    "agent_id": proposal.agent_id,
                    "action_tool": proposal.action_tool,
                    "status": "approved",
                    "reason": "approved",
                    "resource_slot": slot,
                    "hold_token": proposal.hold_token,
                    "rolled_back": False,
                },
                agent_id=proposal.agent_id,
                local_events=local_events,
            )

        return CoordinationReport(
            verdicts=verdicts,
            approved=approved,
            clarifying=clarifying,
            rejected_memory=rejected_memory,
            deferred_conflicts=deferred_conflicts,
            awaiting_review=awaiting_review,
            collisions_prevented=collisions_prevented,
            holds_rolled_back=holds_rolled_back,
            trace_events=local_events,
        )


__all__ = ["VerifiableArbiter"]
