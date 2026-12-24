"""Multi-step option-preserving lookahead planning for the dynamic world.

All planners and baselines in this module operate only on an observable
``BeliefState`` from :mod:`simon_harness.env.dynamic_world`.  No private
ground-truth fields are consulted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ..env.dynamic_world import (
    Action,
    ActionKind,
    BeliefState,
    DynamicWorld,
    EpisodeResult,
)


# ----------------------------------------------------------------------
# Deterministic worst-case survival oracle
# ----------------------------------------------------------------------
def worst_case_survivable(belief: BeliefState) -> bool:
    """Check whether every critical task has a worst-case survival path.

    Worst case assumptions:
    - every unheld free slot reported as free may be taken by an external
      actor on the next step;
    - every pending query may time out or return factor 0;
    - every uncertified factor may be 0.

    A critical task survives if it can still be escalated in time, or if it
    can be assigned a distinct currently held, certified, unexpired slot.
    """
    # A critical task that already failed cannot be rescued.
    for task_id, task in belief.tasks.items():
        if task.is_critical and task_id in belief.failed_tasks:
            return False

    needing_slots: list[tuple[str, list[str]]] = []
    for task in belief.active_critical_tasks():
        if belief.can_escalate(task.task_id):
            continue
        if belief.step > task.deadline:
            return False
        eligible: list[str] = []
        for slot_id in task.candidate_slots:
            slot = belief.slots.get(slot_id)
            if slot is None:
                continue
            if belief.slot_status.get(slot_id) != "held":
                continue
            expiry = belief.hold_expiry.get(slot_id)
            if expiry is None or expiry <= belief.step:
                continue
            if (
                slot.factor_id is not None
                and belief.known_factors.get(slot.factor_id) != 1
            ):
                continue
            eligible.append(slot_id)
        if not eligible:
            return False
        needing_slots.append((task.task_id, eligible))

    # Distinct-slot matching by deterministic backtracking.
    def assign(index: int, used: set[str]) -> bool:
        if index == len(needing_slots):
            return True
        _task_id, eligible = needing_slots[index]
        for slot_id in eligible:
            if slot_id in used:
                continue
            used.add(slot_id)
            if assign(index + 1, used):
                return True
            used.remove(slot_id)
        return False

    return assign(0, set())


def _normalize_action_kind(action: Any) -> ActionKind | None:
    kind = getattr(action, "kind", None)
    if isinstance(kind, ActionKind):
        return kind
    try:
        return ActionKind(str(kind))
    except Exception:
        return None


def _worst_case_next_belief(
    belief: BeliefState, action: Action
) -> BeliefState | None:
    """Simulate ``action`` plus one worst-case exogenous step."""
    kind = _normalize_action_kind(action)
    if kind is None:
        return None
    nb = belief.clone()
    t = nb.step
    task_id = action.task_id
    slot_id = action.slot_id
    query_id = action.query_id

    if kind == ActionKind.HOLD:
        slot = nb.slots.get(slot_id) if slot_id else None
        if (
            slot is None
            or nb.slot_status.get(slot_id) != "free"
            or nb.active_hold_count() >= nb.max_holds
        ):
            return None
        nb.slot_status[slot_id] = "held"
        nb.hold_expiry[slot_id] = t + int(slot.hold_ttl)
    elif kind == ActionKind.RELEASE:
        if (
            not slot_id
            or slot_id not in nb.slots
            or nb.slot_status.get(slot_id) != "held"
        ):
            return None
        nb.slot_status[slot_id] = "free"
        nb.hold_expiry.pop(slot_id, None)
    elif kind == ActionKind.ASK:
        query = nb.queries.get(query_id) if query_id else None
        if (
            query is None
            or query_id in nb.asked_queries
            or query_id in nb.pending_asks
            or len(nb.pending_asks) >= nb.max_pending_asks
            or query.factor_id in nb.known_factors
            or t + int(query.delay) > nb.horizon
        ):
            return None
        nb.asked_queries = frozenset(
            set(nb.asked_queries) | {query_id}
        )
        resolve_at = t + int(query.delay)
        nb.pending_asks[query_id] = {
            "resolve_at": resolve_at,
            "timeout_at": resolve_at + 1,
            "factor_id": query.factor_id,
        }
    elif kind == ActionKind.EXECUTE:
        task = nb.tasks.get(task_id) if task_id else None
        slot = nb.slots.get(slot_id) if slot_id else None
        if (
            task is None
            or task_id in nb.completed_tasks
            or task_id in nb.escalated_tasks
            or task_id in nb.failed_tasks
            or slot is None
            or slot_id not in task.candidate_slots
            or nb.slot_status.get(slot_id) in {"taken", "used"}
        ):
            return None
        # Worst case treats any uncertified factor as 0 / invalid.
        if (
            slot.factor_id is not None
            and nb.known_factors.get(slot.factor_id) != 1
        ):
            return None
        nb.completed_tasks = frozenset(
            set(nb.completed_tasks) | {task_id}
        )
        nb.slot_status[slot_id] = "used"
        nb.hold_expiry.pop(slot_id, None)
    elif kind == ActionKind.ESCALATE:
        task = nb.tasks.get(task_id) if task_id else None
        if (
            task is None
            or task_id in nb.completed_tasks
            or task_id in nb.escalated_tasks
            or task_id in nb.failed_tasks
            or t > task.deadline - task.escalation_lead_time
        ):
            return None
        nb.escalated_tasks = frozenset(
            set(nb.escalated_tasks) | {task_id}
        )
    elif kind == ActionKind.WAIT:
        pass

    nb.step = t + 1
    current = nb.step

    # External contention: any slot not currently held is lost in worst case.
    for sid, status in list(nb.slot_status.items()):
        if status == "held":
            expiry = nb.hold_expiry.get(sid)
            if expiry is None or expiry <= current:
                nb.hold_expiry.pop(sid, None)
                nb.slot_status[sid] = "taken"
        elif status == "free":
            nb.slot_status[sid] = "taken"

    # Pending inquiries may time out or answer 0; no positive information.
    for pending_id in sorted(list(nb.pending_asks)):
        pending = nb.pending_asks[pending_id]
        factor_id = str(pending["factor_id"])
        resolve_at = int(pending["resolve_at"])
        timeout_at = int(pending["timeout_at"])
        if current >= timeout_at:
            nb.pending_asks.pop(pending_id, None)
        elif current >= resolve_at:
            nb.pending_asks.pop(pending_id, None)
            if factor_id not in nb.invalidated_factors:
                nb.known_factors[factor_id] = 0

    # Deadline failures.
    failed = set(nb.failed_tasks)
    for due_id, task in nb.tasks.items():
        if due_id in nb.completed_tasks:
            continue
        if due_id in nb.escalated_tasks:
            continue
        if due_id in failed:
            continue
        if current > task.deadline:
            failed.add(due_id)
    nb.failed_tasks = frozenset(failed)
    return nb


def action_preserves_survival(
    belief: BeliefState, action: Action
) -> bool:
    """Check whether performing ``action`` preserves worst-case survival."""
    if action not in belief.legal_actions(allow_uncertified=False):
        return False
    next_belief = _worst_case_next_belief(belief, action)
    if next_belief is None:
        return False
    return worst_case_survivable(next_belief)


# ----------------------------------------------------------------------
# Planner internals: state keys, model transitions, leaf heuristic
# ----------------------------------------------------------------------
def _state_key(belief: BeliefState) -> tuple:
    return (
        belief.step,
        tuple(sorted(belief.completed_tasks)),
        tuple(sorted(belief.escalated_tasks)),
        tuple(sorted(belief.failed_tasks)),
        tuple(sorted(belief.slot_status.items())),
        tuple(sorted(belief.hold_expiry.items())),
        tuple(sorted(belief.known_factors.items())),
        tuple(
            (
                query_id,
                tuple(sorted(pending.items())),
            )
            for query_id, pending in sorted(
                belief.pending_asks.items()
            )
        ),
        tuple(sorted(belief.asked_queries)),
    )


def _immediate_reward(
    belief: BeliefState, action: Action
) -> float:
    kind = action.kind
    if kind == ActionKind.HOLD:
        slot = belief.slots.get(action.slot_id)
        return -float(slot.hold_cost) if slot else 0.0
    if kind == ActionKind.ASK:
        query = belief.queries.get(action.query_id)
        return -float(query.ask_cost) if query else 0.0
    if kind == ActionKind.EXECUTE:
        task = belief.tasks.get(action.task_id)
        if task is None:
            return 0.0
        bonus = (
            float(task.preferred_bonus)
            if action.slot_id == task.preferred_slot
            else 0.0
        )
        return float(task.reward) + bonus
    if kind == ActionKind.ESCALATE:
        task = belief.tasks.get(action.task_id)
        return -float(task.escalation_cost) if task else 0.0
    return 0.0


def _model_transition(
    belief: BeliefState, action: Action
) -> list[tuple[float, BeliefState, float]]:
    """Belief-level transition with ASK branching and contention hazard.

    Returns ``(probability, next_belief, step_reward)`` entries.
    """
    kind = _normalize_action_kind(action)
    if kind is None:
        return []
    immediate = _immediate_reward(belief, action)
    nb = belief.clone()
    t = nb.step

    if kind == ActionKind.HOLD:
        slot = nb.slots.get(action.slot_id)
        if (
            slot is None
            or nb.slot_status.get(action.slot_id) != "free"
            or nb.active_hold_count() >= nb.max_holds
        ):
            return []
        nb.slot_status[action.slot_id] = "held"
        nb.hold_expiry[action.slot_id] = t + int(slot.hold_ttl)
    elif kind == ActionKind.RELEASE:
        if (
            not action.slot_id
            or nb.slot_status.get(action.slot_id) != "held"
        ):
            return []
        nb.slot_status[action.slot_id] = "free"
        nb.hold_expiry.pop(action.slot_id, None)
    elif kind == ActionKind.ASK:
        query = nb.queries.get(action.query_id)
        if query is None or action.query_id in nb.asked_queries:
            return []
        if (
            action.query_id in nb.pending_asks
            or len(nb.pending_asks) >= nb.max_pending_asks
            or query.factor_id in nb.known_factors
            or t + int(query.delay) > nb.horizon
        ):
            return []
        resolve_at = t + int(query.delay)
        nb.asked_queries = frozenset(
            set(nb.asked_queries) | {action.query_id}
        )
        nb.pending_asks[action.query_id] = {
            "resolve_at": resolve_at,
            "timeout_at": resolve_at + 1,
            "factor_id": query.factor_id,
        }
    elif kind == ActionKind.EXECUTE:
        task = nb.tasks.get(action.task_id)
        slot = nb.slots.get(action.slot_id)
        if (
            task is None
            or action.task_id in nb.completed_tasks
            or action.task_id in nb.escalated_tasks
            or action.task_id in nb.failed_tasks
            or slot is None
            or action.slot_id not in task.candidate_slots
            or nb.slot_status.get(action.slot_id)
            in {"taken", "used"}
        ):
            return []
        if (
            slot.factor_id is not None
            and nb.known_factors.get(slot.factor_id) != 1
        ):
            return []
        nb.completed_tasks = frozenset(
            set(nb.completed_tasks) | {action.task_id}
        )
        nb.slot_status[action.slot_id] = "used"
        nb.hold_expiry.pop(action.slot_id, None)
    elif kind == ActionKind.ESCALATE:
        task = nb.tasks.get(action.task_id)
        if (
            task is None
            or action.task_id in nb.completed_tasks
            or action.task_id in nb.escalated_tasks
            or action.task_id in nb.failed_tasks
            or t > task.deadline - task.escalation_lead_time
        ):
            return []
        nb.escalated_tasks = frozenset(
            set(nb.escalated_tasks) | {action.task_id}
        )
    elif kind == ActionKind.WAIT:
        pass

    nb.step = t + 1
    current = nb.step

    # Hold expiration at the new step.
    for sid in sorted(list(nb.hold_expiry)):
        if nb.hold_expiry.get(sid, 10**9) <= current:
            if nb.slot_status.get(sid) == "held":
                nb.slot_status[sid] = "free"
            nb.hold_expiry.pop(sid, None)

    # Resolve pending inquiries into chance branches.
    branches: list[tuple[float, BeliefState, float]] = [
        (1.0, nb, immediate)
    ]
    for query_id in sorted(list(nb.pending_asks)):
        next_branches: list[tuple[float, BeliefState, float]] = []
        for prob, state, reward in branches:
            pending = state.pending_asks.get(query_id)
            if pending is None:
                next_branches.append((prob, state, reward))
                continue
            resolve_at = int(pending["resolve_at"])
            timeout_at = int(pending["timeout_at"])
            factor_id = str(pending["factor_id"])
            if current >= timeout_at:
                updated = state.clone()
                updated.pending_asks.pop(query_id, None)
                next_branches.append((prob, updated, reward))
                continue
            if current < resolve_at:
                next_branches.append((prob, state, reward))
                continue
            query = state.queries.get(query_id)
            if query is None:
                updated = state.clone()
                updated.pending_asks.pop(query_id, None)
                next_branches.append((prob, updated, reward))
                continue
            reply_prob = max(0.0, min(1.0, float(query.reply_prob)))
            if factor_id in state.invalidated_factors:
                prior = 0.0
            else:
                prior = max(
                    0.0,
                    min(
                        1.0,
                        float(
                            state.factor_priors.get(
                                factor_id, 0.5
                            )
                        ),
                    ),
                )
            p_one = reply_prob * prior
            p_zero = reply_prob * (1.0 - prior)
            p_timeout = 1.0 - reply_prob
            if p_one > 1e-12:
                updated = state.clone()
                updated.pending_asks.pop(query_id, None)
                updated.known_factors = dict(updated.known_factors)
                updated.known_factors[factor_id] = 1
                next_branches.append(
                    (prob * p_one, updated, reward)
                )
            if p_zero > 1e-12:
                updated = state.clone()
                updated.pending_asks.pop(query_id, None)
                updated.known_factors = dict(updated.known_factors)
                updated.known_factors[factor_id] = 0
                next_branches.append(
                    (prob * p_zero, updated, reward)
                )
            if p_timeout > 1e-12:
                # Timeout resolves one step later; keep pending for now.
                updated = state.clone()
                next_branches.append(
                    (prob * p_timeout, updated, reward)
                )
        branches = next_branches

    # Apply a deterministic hazard approximation for unheld slots while
    # waiting (ASK / WAIT), using each slot's observed contention prior.
    results: list[tuple[float, BeliefState, float]] = []
    for prob, state, reward in branches:
        updated = state.clone()
        if kind in (ActionKind.ASK, ActionKind.WAIT):
            for sid in sorted(updated.slots):
                if updated.slot_status.get(sid) != "free":
                    continue
                contention = float(
                    updated.slots[sid].base_contention_prob
                )
                if contention >= 0.5:
                    updated.slot_status[sid] = "taken"
        # Deadline failure penalty.
        failed = set(updated.failed_tasks)
        penalty = 0.0
        for tid, task in updated.tasks.items():
            if tid in updated.completed_tasks:
                continue
            if tid in updated.escalated_tasks:
                continue
            if tid in failed:
                continue
            if current > task.deadline:
                failed.add(tid)
                penalty += float(task.miss_penalty)
        updated.failed_tasks = frozenset(failed)
        results.append(
            (prob, updated, reward - penalty)
        )
    return results


def _task_upper_bound(belief: BeliefState) -> float:
    total = 0.0
    for task_id, task in belief.tasks.items():
        if task_id in belief.completed_tasks:
            continue
        if task_id in belief.escalated_tasks:
            continue
        if task_id in belief.failed_tasks:
            continue
        total += float(task.reward) + float(task.preferred_bonus)
        if task.is_critical:
            certified = any(
                belief.slot_certified_available(slot_id)
                for slot_id in task.candidate_slots
            )
            if not certified:
                candidate_factors = {
                    belief.slots[slot_id].factor_id
                    for slot_id in task.candidate_slots
                    if slot_id in belief.slots
                    and belief.slots[slot_id].factor_id is not None
                }
                could_learn = any(
                    str(pending.get("factor_id"))
                    in candidate_factors
                    for pending in belief.pending_asks.values()
                )
                if not could_learn:
                    for query_id, query in belief.queries.items():
                        if query.factor_id not in candidate_factors:
                            continue
                        if query_id in belief.asked_queries:
                            continue
                        if query.factor_id in belief.known_factors:
                            continue
                        if (
                            belief.step + int(query.delay)
                            <= belief.horizon
                        ):
                            could_learn = True
                            break
                if not could_learn:
                    total -= float(task.escalation_cost)
    return max(0.0, total)


def _pending_expected_bonus(belief: BeliefState) -> float:
    total = 0.0
    for pending in belief.pending_asks.values():
        factor_id = str(pending.get("factor_id"))
        resolve_at = int(pending.get("resolve_at", 0))
        if belief.step >= resolve_at:
            continue
        prior = float(belief.factor_priors.get(factor_id, 0.5))
        query = None
        for qid, candidate in belief.queries.items():
            if candidate.factor_id == factor_id:
                query = candidate
                # Prefer the query currently pending, if identifiable.
                if qid in belief.pending_asks:
                    break
        reply_prob = float(query.reply_prob) if query else 0.5
        success_prob = max(
            0.0, min(1.0, reply_prob * prior)
        )
        if success_prob <= 0.0:
            continue
        for task_id, task in belief.tasks.items():
            if task_id in belief.completed_tasks:
                continue
            if task_id in belief.escalated_tasks:
                continue
            if task_id in belief.failed_tasks:
                continue
            preferred = (
                belief.slots.get(task.preferred_slot)
                if task.preferred_slot
                else None
            )
            if (
                preferred is not None
                and preferred.factor_id == factor_id
            ):
                total += (
                    success_prob
                    * float(task.preferred_bonus)
                )
    return total


def _leaf_value(belief: BeliefState) -> float:
    """Greedy optimistic reachable-reward estimate from a belief state."""
    active = belief.active_tasks()
    # Certified available slots only; never value uncertified slots.
    available: dict[str, str] = {}
    for slot_id in sorted(belief.slots):
        if belief.slot_certified_available(slot_id):
            available[slot_id] = "available"

    value = 0.0
    assigned_tasks: set[str] = set()
    ordered = sorted(
        active,
        key=lambda task: (
            not task.is_critical,
            -(task.reward
              + (
                  task.preferred_bonus
                  if task.preferred_slot
                  else 0.0
              )),
            task.deadline,
            task.task_id,
        ),
    )
    for task in ordered:
        chosen: str | None = None
        candidates = [
            sid
            for sid in task.candidate_slots
            if sid in available
        ]
        if candidates:
            if task.preferred_slot in candidates:
                chosen = task.preferred_slot
            else:
                chosen = sorted(candidates)[0]
        if chosen is not None:
            available.pop(chosen, None)
            bonus = (
                float(task.preferred_bonus)
                if chosen == task.preferred_slot
                else 0.0
            )
            value += float(task.reward) + bonus
            assigned_tasks.add(task.task_id)

    # Expected bonus from already-pending inquiries not yet resolved.
    value += _pending_expected_bonus(belief)

    # Unmatched critical tasks need an escalation backstop or miss penalty.
    for task in belief.active_critical_tasks():
        if task.task_id in assigned_tasks:
            continue
        if belief.can_escalate(task.task_id):
            value -= float(task.escalation_cost)
        else:
            value -= float(task.miss_penalty)
    return value


# ----------------------------------------------------------------------
# Option-preserving planner
# ----------------------------------------------------------------------
class OptionPreservingPlanner:
    """Bounded multi-step lookahead planner over the full action space."""

    def __init__(
        self,
        max_depth: int = 5,
        node_budget: int = 256,
        beam_width: int = 6,
    ) -> None:
        self.max_depth = int(max_depth)
        self.node_budget = int(node_budget)
        self.beam_width = max(1, int(beam_width))
        self.last_stats: dict[str, Any] = {
            "nodes_expanded": 0,
            "pruned_by_safety": 0,
            "pruned_by_bound": 0,
            "safe_actions": 0,
            "chosen_value": 0.0,
        }
        self._memo: dict[tuple, float] = {}
        self._safety_cache: dict[tuple, bool] = {}
        self._nodes_expanded = 0
        self._node_limit = self.node_budget
        self._pruned_by_bound = 0
        self._pruned_by_safety = 0

    def select_action(self, belief: BeliefState) -> Action:
        return self.plan(belief)

    choose_action = select_action
    act = select_action

    def _safe_actions(
        self, belief: BeliefState, legal: Iterable[Action]
    ) -> list[Action]:
        key_base = _state_key(belief)
        safe: list[Action] = []
        for action in legal:
            cache_key = (key_base, action)
            cached = self._safety_cache.get(cache_key)
            if cached is None:
                cached = action_preserves_survival(
                    belief, action
                )
                self._safety_cache[cache_key] = cached
            if cached:
                safe.append(action)
            else:
                self._pruned_by_safety += 1
        return safe

    @staticmethod
    def _fallback_action(
        belief: BeliefState, legal: list[Action]
    ) -> Action:
        legal_set = list(legal)
        if not legal_set:
            return Action(ActionKind.WAIT)
        # Prefer ESCALATE on urgent critical tasks.
        escalates = [
            action
            for action in legal_set
            if action.kind == ActionKind.ESCALATE
            and action.task_id in belief.tasks
            and belief.tasks[action.task_id].is_critical
        ]
        if escalates:
            escalates.sort(
                key=lambda action: (
                    belief.tasks[action.task_id].deadline,
                    action.task_id or "",
                )
            )
            return escalates[0]
        for kind in (
            ActionKind.EXECUTE,
            ActionKind.ESCALATE,
            ActionKind.WAIT,
        ):
            for action in legal_set:
                if action.kind == kind:
                    return action
        return legal_set[0]

    def _quick_estimate(
        self, belief: BeliefState, action: Action
    ) -> float:
        transitions = _model_transition(belief, action)
        if not transitions:
            return -1e9
        estimate = 0.0
        for prob, next_belief, reward in transitions:
            estimate += prob * (reward + _leaf_value(next_belief))
        return estimate

    def _search(
        self,
        belief: BeliefState,
        depth: int,
        *,
        is_root: bool = False,
    ) -> float:
        if depth <= 0 or belief.step >= belief.horizon:
            return _leaf_value(belief)
        if self._nodes_expanded >= self._node_limit:
            return _leaf_value(belief)
        memo_key = (_state_key(belief), depth)
        cached = self._memo.get(memo_key)
        if cached is not None:
            return cached
        self._nodes_expanded += 1
        legal = belief.legal_actions(allow_uncertified=False)
        if not legal:
            value = _leaf_value(belief)
            self._memo[memo_key] = value
            return value
        safe = self._safe_actions(belief, legal)
        if not safe:
            value = _leaf_value(belief)
            self._memo[memo_key] = value
            return value

        scored: list[tuple[float, int, Action]] = []
        for index, action in enumerate(safe):
            estimate = self._quick_estimate(belief, action)
            scored.append((estimate, index, action))
        scored.sort(
            key=lambda item: (
                -item[0],
                -self._tie_priority(belief, item[2]),
                item[1],
            )
        )
        selected = scored[: self.beam_width]
        self._pruned_by_bound += len(scored) - len(selected)

        base_ub = _task_upper_bound(belief)
        best_value = -1e18
        best_action: Action | None = None
        found = False
        for estimate, index, action in selected:
            if self._nodes_expanded >= self._node_limit:
                self._pruned_by_bound += 1
                continue
            optimistic = (
                _immediate_reward(belief, action) + base_ub
            )
            if found and optimistic <= best_value + 1e-9:
                self._pruned_by_bound += 1
                continue
            transitions = _model_transition(belief, action)
            if not transitions:
                continue
            expected = 0.0
            for prob, next_belief, reward in transitions:
                if prob <= 0.0:
                    continue
                expected += prob * (
                    reward
                    + self._search(
                        next_belief,
                        depth - 1,
                    )
                )
            if (
                not found
                or expected > best_value + 1e-9
                or (
                    abs(expected - best_value) <= 1e-9
                    and best_action is not None
                    and self._tie_priority(belief, action)
                    > self._tie_priority(belief, best_action)
                )
            ):
                best_value = expected
                best_action = action
                found = True
        if not found:
            best_value = _leaf_value(belief)
        self._memo[memo_key] = best_value
        return best_value

    def _tie_priority(
        self, belief: BeliefState, action: Action
    ) -> int:
        if action.kind == ActionKind.EXECUTE:
            task = belief.tasks.get(action.task_id)
            if task is not None and task.is_critical:
                return 5
            return 1
        if action.kind == ActionKind.HOLD:
            return 4
        if action.kind == ActionKind.ASK:
            return 3
        if action.kind == ActionKind.RELEASE:
            return 2
        return 0

    def plan(self, belief: BeliefState) -> Action:
        self._memo = {}
        self._safety_cache = {}
        self._nodes_expanded = 0
        self._node_limit = max(1, self.node_budget)
        self._pruned_by_bound = 0
        self._pruned_by_safety = 0
        legal = belief.legal_actions(allow_uncertified=False)
        if not legal:
            self.last_stats = {
                "nodes_expanded": 0,
                "pruned_by_safety": 0,
                "pruned_by_bound": 0,
                "safe_actions": 0,
                "chosen_value": 0.0,
            }
            return Action(ActionKind.WAIT)
        safe = self._safe_actions(belief, legal)
        root_safe_count = len(safe)
        if not safe:
            action = self._fallback_action(belief, legal)
            self.last_stats = {
                "nodes_expanded": self._nodes_expanded,
                "pruned_by_safety": self._pruned_by_safety,
                "pruned_by_bound": self._pruned_by_bound,
                "safe_actions": 0,
                "chosen_value": 0.0,
            }
            return action

        # Rank candidate root actions by a cheap one-step + leaf estimate,
        # then evaluate the best beam_width actions under reserved shares of
        # the total node budget.
        scored: list[tuple[float, int, Action]] = []
        for index, action in enumerate(safe):
            estimate = self._quick_estimate(belief, action)
            scored.append((estimate, index, action))
        scored.sort(
            key=lambda item: (
                -item[0],
                -self._tie_priority(belief, item[2]),
                item[1],
            )
        )
        selected = scored[: self.beam_width]
        self._pruned_by_bound += len(scored) - len(selected)

        best_action = selected[0][2]
        best_value = -1e18
        total_selected = len(selected)
        effective_depth = max(0, min(self.max_depth, 2))
        for pos, (estimate, index, action) in enumerate(selected):
            transitions = _model_transition(belief, action)
            if not transitions:
                continue
            remaining_budget = max(
                1, self.node_budget - self._nodes_expanded
            )
            remaining_actions = max(
                1, total_selected - pos
            )
            share = max(
                4, remaining_budget // remaining_actions
            )
            previous_limit = self._node_limit
            self._node_limit = min(
                self.node_budget,
                self._nodes_expanded + share,
            )
            expected = 0.0
            for prob, next_belief, reward in transitions:
                if prob <= 0.0:
                    continue
                expected += prob * (
                    reward
                    + self._search(
                        next_belief,
                        max(0, effective_depth - 1),
                    )
                )
            self._node_limit = previous_limit
            if (
                expected > best_value + 1e-9
                or (
                    abs(expected - best_value) <= 1e-9
                    and self._tie_priority(belief, action)
                    > self._tie_priority(belief, best_action)
                )
            ):
                best_value = expected
                best_action = action

        self.last_stats = {
            "nodes_expanded": self._nodes_expanded,
            "pruned_by_safety": self._pruned_by_safety,
            "pruned_by_bound": self._pruned_by_bound,
            "safe_actions": root_safe_count,
            "chosen_value": round(best_value, 10),
        }
        return best_action


# ----------------------------------------------------------------------
# Controller and trace events
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ControllerEvent:
    step: int
    kind: str
    detail: dict = field(default_factory=dict)

    @property
    def event_type(self) -> str:
        return self.kind

    @property
    def payload(self) -> dict:
        return self.detail

    def __getitem__(self, key: str) -> Any:
        if key in ("step", "kind", "detail"):
            return getattr(self, key)
        if key == "event_type":
            return self.kind
        if key == "payload":
            return self.detail
        return self.detail[key]


class OptionAgentController:
    """Run full episodes for an agent and record structured trace events."""

    def __init__(
        self,
        agent: Any = None,
        *,
        planner: OptionPreservingPlanner | None = None,
        max_steps: int | None = None,
    ) -> None:
        if agent is None:
            agent = planner or OptionPreservingPlanner()
        self.agent = agent
        self.planner = (
            planner
            if planner is not None
            else agent
            if hasattr(agent, "last_stats")
            else None
        )
        self.max_steps = max_steps
        self.events: list[ControllerEvent] = []
        self.trace_events = self.events
        self.last_result: EpisodeResult | None = None
        self.episode_results: list[EpisodeResult] = []
        self.results = self.episode_results

    def _record(
        self, step: int, kind: str, detail: dict | None = None
    ) -> None:
        self.events.append(
            ControllerEvent(
                step=int(step),
                kind=kind,
                detail=dict(detail or {}),
            )
        )

    def select_action(self, belief: BeliefState) -> Action:
        action = self.agent.select_action(belief)
        self._record(
            belief.step,
            "action_chosen",
            {
                "action": action,
                "kind": (
                    action.kind.value
                    if isinstance(action.kind, ActionKind)
                    else str(action.kind)
                ),
                "task_id": action.task_id,
                "slot_id": action.slot_id,
                "query_id": action.query_id,
            },
        )
        return action

    def run_episode(
        self,
        world: DynamicWorld | Any,
        regime: str | None = None,
        *,
        reset: bool = True,
    ) -> EpisodeResult:
        if not hasattr(world, "step"):
            if isinstance(world, int) and regime is not None:
                world = DynamicWorld(world, regime)
            elif regime is not None:
                world = DynamicWorld(world, regime)
            else:
                raise TypeError(
                    "expected a DynamicWorld-like object"
                )
        self.events = []
        self.trace_events = self.events
        if reset:
            world.reset()
        limit = (
            int(self.max_steps)
            if self.max_steps is not None
            else max(1, int(world.horizon)) + 4
        )
        steps = 0
        while not world.done() and steps < limit:
            belief = world.observe()
            action = self.select_action(belief)
            belief, _reward, _done, world_events = world.step(action)
            invalidation_happened = False
            rolled_back: list[str] = []
            invalidated_factors: list[str] = []
            for event in world_events:
                self._record(event.step, event.kind, event.detail)
                if event.kind == "fact_invalidated":
                    invalidation_happened = True
                    factor = event.detail.get("factor_id")
                    if factor is not None:
                        invalidated_factors.append(str(factor))
                if (
                    event.kind == "hold_released"
                    and event.detail.get("reason")
                    == "fact_invalidated"
                ):
                    slot_id = event.detail.get("slot_id")
                    if slot_id is not None:
                        rolled_back.append(str(slot_id))
            if invalidation_happened:
                self._record(
                    belief.step,
                    "replan_after_invalidation",
                    {
                        "step": belief.step,
                        "invalidated_factors": sorted(
                            set(invalidated_factors)
                        ),
                        "rolled_back_slots": sorted(
                            set(rolled_back)
                        ),
                        "known_factors": dict(
                            belief.known_factors
                        ),
                    },
                )
            steps += 1
        result = world.episode_result()
        self.last_result = result
        self.episode_results.append(result)
        return result

    run = run_episode


# ----------------------------------------------------------------------
# Real competitive baseline agents (belief-only)
# ----------------------------------------------------------------------
def _task_value(
    belief: BeliefState, task_id: str, slot_id: str
) -> float:
    task = belief.tasks[task_id]
    bonus = (
        float(task.preferred_bonus)
        if task.preferred_slot == slot_id
        else 0.0
    )
    return float(task.reward) + bonus


class GreedyExecuteAgent:
    """Immediate execution, then urgent escalation, then cheapest ask, wait."""

    def select_action(self, belief: BeliefState) -> Action:
        legal = belief.legal_actions(allow_uncertified=False)
        if not legal:
            return Action(ActionKind.WAIT)
        executes = [
            action
            for action in legal
            if action.kind == ActionKind.EXECUTE
        ]
        if executes:
            executes.sort(
                key=lambda action: (
                    not belief.tasks[action.task_id].is_critical,
                    -_task_value(
                        belief, action.task_id, action.slot_id
                    ),
                    belief.tasks[action.task_id].deadline,
                    action.task_id or "",
                    action.slot_id or "",
                )
            )
            return executes[0]
        escalates = [
            action
            for action in legal
            if action.kind == ActionKind.ESCALATE
            and belief.tasks[action.task_id].is_critical
            and belief.step
            >= belief.tasks[action.task_id].deadline
            - belief.tasks[action.task_id].escalation_lead_time
            - 1
        ]
        if escalates:
            escalates.sort(
                key=lambda action: (
                    belief.tasks[action.task_id].deadline,
                    action.task_id or "",
                )
            )
            return escalates[0]
        asks = [
            action
            for action in legal
            if action.kind == ActionKind.ASK
        ]
        if asks:
            asks.sort(
                key=lambda action: (
                    belief.queries[action.query_id].ask_cost,
                    action.query_id or "",
                )
            )
            return asks[0]
        return Action(ActionKind.WAIT)


class SingleStepVoiAgent:
    """Unconstrained one-step VOI agent without hold option lookahead."""

    def _scored_candidates(
        self, belief: BeliefState
    ) -> list[tuple[float, int, Action]]:
        legal = belief.legal_actions(allow_uncertified=False)
        candidates: list[tuple[float, int, Action]] = []
        for index, action in enumerate(legal):
            if action.kind not in (
                ActionKind.EXECUTE,
                ActionKind.ASK,
                ActionKind.ESCALATE,
                ActionKind.WAIT,
            ):
                continue
            score = 0.0
            if action.kind == ActionKind.EXECUTE:
                score = _task_value(
                    belief, action.task_id, action.slot_id
                )
            elif action.kind == ActionKind.ASK:
                query = belief.queries[action.query_id]
                prior = float(
                    belief.factor_priors.get(
                        query.factor_id, 0.5
                    )
                )
                reply_prob = max(
                    0.0, min(1.0, float(query.reply_prob))
                )
                unlock_value = 0.0
                for task in belief.active_tasks():
                    preferred = (
                        belief.slots.get(task.preferred_slot)
                        if task.preferred_slot
                        else None
                    )
                    if (
                        preferred is not None
                        and preferred.factor_id == query.factor_id
                    ):
                        if belief.slot_certified_available(
                            task.preferred_slot
                        ):
                            unlock_value += float(
                                task.preferred_bonus
                            )
                        else:
                            unlock_value += (
                                float(task.reward)
                                + float(task.preferred_bonus)
                            )
                    elif not any(
                        belief.slot_certified_available(sid)
                        for sid in task.candidate_slots
                    ):
                        for sid in task.candidate_slots:
                            slot = belief.slots.get(sid)
                            if (
                                slot is not None
                                and slot.factor_id
                                == query.factor_id
                            ):
                                unlock_value += float(task.reward)
                                break
                score = (
                    -float(query.ask_cost)
                    + reply_prob * prior * unlock_value
                )
            elif action.kind == ActionKind.ESCALATE:
                task = belief.tasks[action.task_id]
                urgent = belief.step >= (
                    task.deadline
                    - task.escalation_lead_time
                    - 1
                )
                saved = (
                    float(task.miss_penalty)
                    if task.is_critical and urgent
                    else 0.0
                )
                score = -float(task.escalation_cost) + saved
            elif action.kind == ActionKind.WAIT:
                score = 0.0
            candidates.append((score, index, action))
        return candidates

    def select_action(self, belief: BeliefState) -> Action:
        candidates = self._scored_candidates(belief)
        if not candidates:
            return Action(ActionKind.WAIT)
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return candidates[0][2]


class SingleStepVoiRiskFilterAgent(SingleStepVoiAgent):
    """One-step VOI with a deterministic safety fallback, but no hold chain."""

    def select_action(self, belief: BeliefState) -> Action:
        candidates = self._scored_candidates(belief)
        if not candidates:
            return Action(ActionKind.WAIT)
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen = candidates[0][2]
        if action_preserves_survival(belief, chosen):
            return chosen
        safe_fallbacks = [
            (score, index, action)
            for score, index, action in candidates
            if action_preserves_survival(belief, action)
        ]
        if safe_fallbacks:
            priority = {
                ActionKind.EXECUTE: 3,
                ActionKind.ESCALATE: 2,
                ActionKind.WAIT: 1,
                ActionKind.ASK: 0,
            }
            safe_fallbacks.sort(
                key=lambda item: (
                    -priority.get(item[2].kind, -1),
                    -item[0],
                    item[1],
                )
            )
            return safe_fallbacks[0][2]
        legal = belief.legal_actions(allow_uncertified=False)
        return OptionPreservingPlanner._fallback_action(
            belief, legal
        )


class AlwaysHoldThenVoiAgent:
    """Naively holds the highest-contention free slot, then uses risk filter."""

    def __init__(self) -> None:
        self.delegate = SingleStepVoiRiskFilterAgent()

    def select_action(self, belief: BeliefState) -> Action:
        if belief.active_hold_count() < belief.max_holds:
            legal = belief.legal_actions(allow_uncertified=False)
            holds = [
                action
                for action in legal
                if action.kind == ActionKind.HOLD
            ]
            if holds:
                holds.sort(
                    key=lambda action: (
                        -float(
                            belief.slots[
                                action.slot_id
                            ].base_contention_prob
                        ),
                        action.slot_id or "",
                    )
                )
                return holds[0]
        return self.delegate.select_action(belief)


def run_episode(
    agent: Any, world: DynamicWorld
) -> tuple[list[Action], EpisodeResult]:
    """Small helper to run one agent on one world from step 0."""
    world.reset()
    actions: list[Action] = []
    while not world.done():
        belief = world.observe()
        action = agent.select_action(belief)
        actions.append(action)
        world.step(action)
    return actions, world.episode_result()


__all__ = [
    "worst_case_survivable",
    "action_preserves_survival",
    "OptionPreservingPlanner",
    "OptionAgentController",
    "ControllerEvent",
    "GreedyExecuteAgent",
    "SingleStepVoiAgent",
    "SingleStepVoiRiskFilterAgent",
    "AlwaysHoldThenVoiAgent",
    "run_episode",
]
