"""Offline recommendation only. No clocks, notifications, or side effects."""

from __future__ import annotations

from dataclasses import dataclass

from .portfolio import STEP, Plan
from .search import Config, Engine, replay


@dataclass(frozen=True)
class Advice:
    alert_at: int
    status: str  # at now
    witness: Plan | None  # for alert_at, only when every goal is protected
    conflict_by: int | None  # known infeasible point, not necessarily first
    expanded: int
    probes: int
    unknown: int

    @property
    def exact(self):
        return self.status == "conflict_proved" or (
            self.witness is not None
            and self.conflict_by == (self.alert_at // STEP + 1) * STEP
        )


def guard(
    case,
    now,
    budget,
    cfg=Config(width=4, defer=True),
    *,
    reserve=False,
):
    """Total expansion budget across all probes. A positive wait needs a witness.

    If now is unresolved, request attention immediately. A future unknown
    only shortens the interval we explore; it proves no infeasibility.
    """
    expanded = probes = unknown = 0

    def probe(t, keep=0):
        nonlocal expanded, probes, unknown
        engine = Engine(case, t, cfg)
        result = engine.advance(0)
        while (
            result.status == "unresolved"
            and result.expanded < budget - expanded - keep
        ):
            old = result.expanded
            result = engine.advance(old + 1)
            if result.expanded == old:
                break
        expanded += result.expanded
        probes += 1
        unknown += result.status == "unresolved"
        return result

    if budget < 0:
        raise ValueError("negative budget")
    current = probe(now)
    if current.status != "protected":
        return Advice(
            now,
            current.status,
            None,
            now if current.status == "conflict_proved" else None,
            expanded,
            probes,
            unknown,
        )
    safe, plan = now, current.plan
    # One grid point past the first deadline suffices to rule out full coverage.
    stop = conflict = (min(g.deadline for g in case.goals) // STEP + 1) * STEP
    while stop // STEP - safe // STEP > 1:
        t = (safe // STEP + stop // STEP) // 2 * STEP
        if replay(case, t, plan)[0] == 0:
            safe = t
            continue
        # If we can still test a nearer point, reserve half the remaining work.
        keep = (
            (budget - expanded) // 2
            if reserve and t // STEP - safe // STEP > 1
            else 0
        )
        candidate = probe(t, keep)
        if candidate.status == "protected":
            safe, plan = t, candidate.plan
        else:
            stop = t
            if candidate.status == "conflict_proved":
                conflict = t
    return Advice(safe, "protected", plan, conflict, expanded, probes, unknown)


__all__ = ["Advice", "guard"]
