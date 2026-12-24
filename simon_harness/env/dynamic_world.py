"""Deterministic multi-step coupled-resource dynamic world.

The world is a finite-horizon partially observable resource allocation problem.
Tasks compete for the same shared resource slots. Unheld slots can be taken by
external actors at scheduled steps. Inquiries have delay and possible silence.
Holds protect a slot from external contention, cost utility, and expire after a
TTL. Hidden binary factors determine whether some slots are usable; they can be
learned through delayed inquiries and can be invalidated mid-episode.

All exogenous realizations (hidden factors, reply outcomes, external contention
schedule, invalidation schedule) are pre-sampled deterministically from the
scenario seed so that different policies face identical realizations for the
same ``(seed, regime)`` pair.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


REGIMES = (
    "hold_enables_ask",
    "shared_contention",
    "delayed_silence",
    "mid_horizon_invalidation",
)


class ActionKind(str, Enum):
    HOLD = "HOLD"
    RELEASE = "RELEASE"
    ASK = "ASK"
    EXECUTE = "EXECUTE"
    WAIT = "WAIT"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    task_id: str | None = None
    slot_id: str | None = None
    query_id: str | None = None


@dataclass(frozen=True)
class ResourceSlot:
    slot_id: str
    base_contention_prob: float
    is_shared: bool = True
    hold_cost: float = 0.08
    hold_ttl: int = 3
    factor_id: str | None = None


@dataclass(frozen=True)
class WorldTask:
    task_id: str
    is_critical: bool
    deadline: int
    reward: float
    miss_penalty: float
    escalation_cost: float
    escalation_lead_time: int
    candidate_slots: tuple[str, ...]
    preferred_slot: str | None = None
    preferred_bonus: float = 0.0
    requires_certificate: bool = True


@dataclass(frozen=True)
class HiddenQuery:
    query_id: str
    factor_id: str
    delay: int
    reply_prob: float
    ask_cost: float


@dataclass(frozen=True)
class WorldEvent:
    step: int
    kind: str
    detail: dict = field(default_factory=dict)


@dataclass
class BeliefState:
    """Agent-visible snapshot. Contains no private ground-truth fields."""

    step: int
    horizon: int
    tasks: dict[str, WorldTask]
    slots: dict[str, ResourceSlot]
    queries: dict[str, HiddenQuery]
    completed_tasks: frozenset[str]
    escalated_tasks: frozenset[str]
    failed_tasks: frozenset[str]
    slot_status: dict[str, str]
    hold_expiry: dict[str, int]
    max_holds: int
    max_pending_asks: int
    factor_priors: dict[str, float]
    known_factors: dict[str, int]
    pending_asks: dict[str, dict]
    asked_queries: frozenset[str]
    invalidated_factors: frozenset[str]

    def clone(self) -> "BeliefState":
        return BeliefState(
            step=self.step,
            horizon=self.horizon,
            tasks=dict(self.tasks),
            slots=dict(self.slots),
            queries=dict(self.queries),
            completed_tasks=frozenset(self.completed_tasks),
            escalated_tasks=frozenset(self.escalated_tasks),
            failed_tasks=frozenset(self.failed_tasks),
            slot_status=dict(self.slot_status),
            hold_expiry=dict(self.hold_expiry),
            max_holds=self.max_holds,
            max_pending_asks=self.max_pending_asks,
            factor_priors=dict(self.factor_priors),
            known_factors=dict(self.known_factors),
            pending_asks={
                key: dict(value)
                for key, value in self.pending_asks.items()
            },
            asked_queries=frozenset(self.asked_queries),
            invalidated_factors=frozenset(self.invalidated_factors),
        )

    def active_hold_count(self) -> int:
        return sum(
            1
            for status in self.slot_status.values()
            if status == "held"
        )

    def active_tasks(self) -> list[WorldTask]:
        return [
            self.tasks[task_id]
            for task_id in sorted(self.tasks)
            if task_id not in self.completed_tasks
            and task_id not in self.escalated_tasks
            and task_id not in self.failed_tasks
        ]

    def active_critical_tasks(self) -> list[WorldTask]:
        return [
            task for task in self.active_tasks() if task.is_critical
        ]

    def slot_certified_available(self, slot_id: str) -> bool:
        if slot_id not in self.slots:
            return False
        if self.slot_status.get(slot_id) not in {"free", "held"}:
            return False
        slot = self.slots[slot_id]
        if slot.factor_id is None:
            return True
        return self.known_factors.get(slot.factor_id) == 1

    def slot_guaranteed_safe_to_hold(self, slot_id: str) -> bool:
        if slot_id not in self.slots:
            return False
        return (
            self.slot_status.get(slot_id) == "free"
            and self.active_hold_count() < self.max_holds
        )

    def can_escalate(self, task_id: str) -> bool:
        task = self.tasks.get(task_id)
        if task is None:
            return False
        if (
            task_id in self.completed_tasks
            or task_id in self.escalated_tasks
            or task_id in self.failed_tasks
        ):
            return False
        return self.step <= task.deadline - task.escalation_lead_time

    def legal_actions(
        self, allow_uncertified: bool = False
    ) -> list[Action]:
        actions: list[Action] = []
        if self.step >= self.horizon:
            return actions
        hold_full = self.active_hold_count() >= self.max_holds
        if not hold_full:
            for slot_id in sorted(self.slots):
                if self.slot_status.get(slot_id) == "free":
                    actions.append(
                        Action(ActionKind.HOLD, slot_id=slot_id)
                    )
        for slot_id in sorted(self.slots):
            if self.slot_status.get(slot_id) == "held":
                actions.append(
                    Action(ActionKind.RELEASE, slot_id=slot_id)
                )
        ask_full = len(self.pending_asks) >= self.max_pending_asks
        if not ask_full:
            for query_id in sorted(self.queries):
                query = self.queries[query_id]
                if query_id in self.asked_queries:
                    continue
                if query_id in self.pending_asks:
                    continue
                if query.factor_id in self.known_factors:
                    continue
                if self.step + query.delay > self.horizon:
                    continue
                actions.append(
                    Action(ActionKind.ASK, query_id=query_id)
                )
        active = self.active_tasks()
        for task in active:
            seen_slots: set[str] = set()
            for slot_id in task.candidate_slots:
                if slot_id in seen_slots:
                    continue
                seen_slots.add(slot_id)
                slot = self.slots.get(slot_id)
                if slot is None:
                    continue
                if self.slot_status.get(slot_id) in {
                    "taken",
                    "used",
                }:
                    continue
                certified = self.slot_certified_available(slot_id)
                if (
                    allow_uncertified
                    or not task.requires_certificate
                    or certified
                ):
                    actions.append(
                        Action(
                            ActionKind.EXECUTE,
                            task_id=task.task_id,
                            slot_id=slot_id,
                        )
                    )
        actions.append(Action(ActionKind.WAIT))
        for task in active:
            if self.can_escalate(task.task_id):
                actions.append(
                    Action(
                        ActionKind.ESCALATE, task_id=task.task_id
                    )
                )
        return actions


@dataclass
class EpisodeResult:
    seed: int
    regime: str
    net_utility: float
    task_reward: float
    hold_cost: float
    ask_cost: float
    escalation_cost: float
    miss_penalty: float
    critical_total: int
    critical_survived: int
    critical_missed: int
    ordinary_completed: int
    ordinary_total: int
    invalid_commits: int
    escalations: int
    holds_acquired: int
    asks_sent: int
    waits: int
    events: tuple[WorldEvent, ...]
    invalidated_rollbacks: int


class Scenario(dict):
    """Scenario mapping with attribute access convenience."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _integer_param(
    rng: random.Random, low: int, high: int
) -> int:
    return int(rng.randint(low, high))


def _uniform_param(
    rng: random.Random, low: float, high: float
) -> float:
    return float(rng.uniform(low, high))


def _generate_hold_enables_ask(
    seed: int, rng: random.Random
) -> Scenario:
    horizon = 8
    f_pref_prior = _uniform_param(rng, 0.55, 0.80)
    q_pref_reply = _uniform_param(rng, 0.65, 0.90)
    factor_priors = {"f_pref": f_pref_prior}
    queries = [
        HiddenQuery(
            query_id="q_pref",
            factor_id="f_pref",
            delay=1,
            reply_prob=q_pref_reply,
            ask_cost=0.06,
        )
    ]
    slots = [
        ResourceSlot(
            slot_id="s_pref",
            base_contention_prob=_uniform_param(rng, 0.05, 0.15),
            is_shared=True,
            hold_cost=0.12,
            hold_ttl=4,
            factor_id="f_pref",
        ),
        ResourceSlot(
            slot_id="s_fb",
            base_contention_prob=0.85,
            is_shared=True,
            hold_cost=0.10,
            hold_ttl=5,
            factor_id=None,
        ),
    ]
    if seed % 2 == 0:
        factor_priors["f_extra"] = _uniform_param(rng, 0.50, 0.75)
        queries.append(
            HiddenQuery(
                query_id="q_extra",
                factor_id="f_extra",
                delay=1,
                reply_prob=0.75,
                ask_cost=0.05,
            )
        )
        slots.append(
            ResourceSlot(
                slot_id="s_extra",
                base_contention_prob=_uniform_param(rng, 0.20, 0.35),
                is_shared=True,
                hold_cost=0.08,
                hold_ttl=3,
                factor_id="f_extra",
            )
        )
    else:
        slots.append(
            ResourceSlot(
                slot_id="s_extra",
                base_contention_prob=_uniform_param(rng, 0.55, 0.75),
                is_shared=True,
                hold_cost=0.08,
                hold_ttl=3,
                factor_id=None,
            )
        )
    tasks = [
        WorldTask(
            task_id="crit",
            is_critical=True,
            deadline=5,
            reward=2.0,
            miss_penalty=10.0,
            escalation_cost=0.85,
            escalation_lead_time=1,
            candidate_slots=("s_pref", "s_fb"),
            preferred_slot="s_pref",
            preferred_bonus=1.4,
        ),
        WorldTask(
            task_id="ord_1",
            is_critical=False,
            deadline=6,
            reward=1.5,
            miss_penalty=0.0,
            escalation_cost=0.20,
            escalation_lead_time=1,
            candidate_slots=("s_fb", "s_extra"),
            preferred_slot="s_fb",
            preferred_bonus=0.0,
        ),
    ]
    if rng.random() < 0.5:
        tasks.append(
            WorldTask(
                task_id="ord_2",
                is_critical=False,
                deadline=_integer_param(rng, 6, 7),
                reward=_uniform_param(rng, 1.3, 1.6),
                miss_penalty=0.0,
                escalation_cost=0.20,
                escalation_lead_time=1,
                candidate_slots=("s_extra", "s_fb"),
                preferred_slot="s_extra",
                preferred_bonus=0.0,
            )
        )

    contention: dict[int, list[str]] = {}
    fb_step = rng.choice((1, 2))
    contention.setdefault(fb_step, []).append("s_fb")
    if seed % 2 == 1 and rng.random() < 0.7:
        extra_step = rng.choice((2, 3))
        contention.setdefault(extra_step, []).append("s_extra")
    contention_schedule = {
        step: tuple(slot_ids)
        for step, slot_ids in sorted(contention.items())
    }
    return _finish_scenario(
        seed=seed,
        regime="hold_enables_ask",
        horizon=horizon,
        tasks=tasks,
        slots=slots,
        queries=queries,
        max_holds=1,
        max_pending_asks=2,
        factor_priors=factor_priors,
        rng=rng,
        contention_schedule=contention_schedule,
        invalidation_events=(),
    )


def _generate_shared_contention(
    seed: int, rng: random.Random
) -> Scenario:
    horizon = 8
    factor_priors = {
        "f_pref": _uniform_param(rng, 0.45, 0.75)
    }
    queries = [
        HiddenQuery(
            query_id="q_pref",
            factor_id="f_pref",
            delay=1,
            reply_prob=_uniform_param(rng, 0.55, 0.85),
            ask_cost=0.05,
        )
    ]
    slots = [
        ResourceSlot(
            slot_id="s_pref",
            base_contention_prob=_uniform_param(rng, 0.15, 0.30),
            is_shared=True,
            hold_cost=_uniform_param(rng, 0.20, 0.32),
            hold_ttl=4,
            factor_id="f_pref",
        ),
        ResourceSlot(
            slot_id="s_fb",
            base_contention_prob=0.80,
            is_shared=True,
            hold_cost=_uniform_param(rng, 0.25, 0.38),
            hold_ttl=4,
            factor_id=None,
        ),
        ResourceSlot(
            slot_id="s_ord",
            base_contention_prob=0.75,
            is_shared=True,
            hold_cost=_uniform_param(rng, 0.25, 0.38),
            hold_ttl=4,
            factor_id=None,
        ),
    ]
    tasks = [
        WorldTask(
            task_id="crit",
            is_critical=True,
            deadline=5,
            reward=2.0,
            miss_penalty=10.0,
            escalation_cost=0.90,
            escalation_lead_time=1,
            candidate_slots=("s_pref", "s_fb"),
            preferred_slot="s_pref",
            preferred_bonus=1.2,
        ),
        WorldTask(
            task_id="ord_1",
            is_critical=False,
            deadline=_integer_param(rng, 5, 7),
            reward=_uniform_param(rng, 1.3, 1.6),
            miss_penalty=0.0,
            escalation_cost=0.20,
            escalation_lead_time=1,
            candidate_slots=("s_fb", "s_ord"),
            preferred_slot="s_fb",
            preferred_bonus=0.0,
        ),
        WorldTask(
            task_id="ord_2",
            is_critical=False,
            deadline=_integer_param(rng, 6, 7),
            reward=_uniform_param(rng, 1.3, 1.6),
            miss_penalty=0.0,
            escalation_cost=0.20,
            escalation_lead_time=1,
            candidate_slots=("s_ord", "s_fb"),
            preferred_slot="s_ord",
            preferred_bonus=0.0,
        ),
    ]
    contention: dict[int, list[str]] = {}
    if seed % 2 == 0:
        fb_step = rng.choice((1, 2))
        contention.setdefault(fb_step, []).append("s_fb")
    else:
        ord_step = rng.choice((1, 2))
        contention.setdefault(ord_step, []).append("s_ord")
    contention_schedule = {
        step: tuple(slot_ids)
        for step, slot_ids in sorted(contention.items())
    }
    return _finish_scenario(
        seed=seed,
        regime="shared_contention",
        horizon=horizon,
        tasks=tasks,
        slots=slots,
        queries=queries,
        max_holds=1,
        max_pending_asks=2,
        factor_priors=factor_priors,
        rng=rng,
        contention_schedule=contention_schedule,
        invalidation_events=(),
    )


def _generate_delayed_silence(
    seed: int, rng: random.Random
) -> Scenario:
    horizon = 8
    deadline = rng.choice((4, 5))
    factor_priors = {
        "f_pref": _uniform_param(rng, 0.40, 0.70)
    }
    queries = [
        HiddenQuery(
            query_id="q_pref",
            factor_id="f_pref",
            delay=_integer_param(rng, 1, 2),
            reply_prob=_uniform_param(rng, 0.25, 0.55),
            ask_cost=0.06,
        )
    ]
    uncertain_fallback = seed % 2 == 0
    if uncertain_fallback:
        factor_priors["f_fb"] = _uniform_param(rng, 0.35, 0.65)
        queries.append(
            HiddenQuery(
                query_id="q_fb",
                factor_id="f_fb",
                delay=_integer_param(rng, 1, 2),
                reply_prob=_uniform_param(rng, 0.25, 0.55),
                ask_cost=0.06,
            )
        )
    slots = [
        ResourceSlot(
            slot_id="s_pref",
            base_contention_prob=_uniform_param(rng, 0.05, 0.15),
            is_shared=True,
            hold_cost=0.10,
            hold_ttl=5,
            factor_id="f_pref",
        ),
        ResourceSlot(
            slot_id="s_fb",
            base_contention_prob=0.65,
            is_shared=True,
            hold_cost=0.10,
            hold_ttl=5,
            factor_id="f_fb" if uncertain_fallback else None,
        ),
    ]
    tasks = [
        WorldTask(
            task_id="crit",
            is_critical=True,
            deadline=deadline,
            reward=2.0,
            miss_penalty=10.0,
            escalation_cost=0.65,
            escalation_lead_time=1,
            candidate_slots=("s_pref", "s_fb"),
            preferred_slot="s_pref",
            preferred_bonus=_uniform_param(rng, 1.0, 1.5),
        )
    ]
    contention: dict[int, list[str]] = {}
    if rng.random() < 0.75:
        fb_step = rng.choice((1, 2))
        contention.setdefault(fb_step, []).append("s_fb")
    contention_schedule = {
        step: tuple(slot_ids)
        for step, slot_ids in sorted(contention.items())
    }
    return _finish_scenario(
        seed=seed,
        regime="delayed_silence",
        horizon=horizon,
        tasks=tasks,
        slots=slots,
        queries=queries,
        max_holds=1,
        max_pending_asks=2,
        factor_priors=factor_priors,
        rng=rng,
        contention_schedule=contention_schedule,
        invalidation_events=(),
    )


def _generate_mid_horizon_invalidation(
    seed: int, rng: random.Random
) -> Scenario:
    horizon = 9
    factor_priors = {
        "f_a": _uniform_param(rng, 0.65, 0.85),
        "f_b": _uniform_param(rng, 0.50, 0.75),
    }
    queries = [
        HiddenQuery(
            query_id="q_a",
            factor_id="f_a",
            delay=1,
            reply_prob=_uniform_param(rng, 0.65, 0.90),
            ask_cost=0.05,
        ),
        HiddenQuery(
            query_id="q_b",
            factor_id="f_b",
            delay=1,
            reply_prob=_uniform_param(rng, 0.65, 0.90),
            ask_cost=0.05,
        ),
    ]
    slots = [
        ResourceSlot(
            slot_id="s_a",
            base_contention_prob=_uniform_param(rng, 0.05, 0.15),
            is_shared=True,
            hold_cost=_uniform_param(rng, 0.06, 0.12),
            hold_ttl=5,
            factor_id="f_a",
        ),
        ResourceSlot(
            slot_id="s_b",
            base_contention_prob=_uniform_param(rng, 0.10, 0.25),
            is_shared=True,
            hold_cost=_uniform_param(rng, 0.06, 0.12),
            hold_ttl=5,
            factor_id="f_b",
        ),
        ResourceSlot(
            slot_id="s_fb",
            base_contention_prob=0.80,
            is_shared=True,
            hold_cost=0.10,
            hold_ttl=5,
            factor_id=None,
        ),
    ]
    tasks = [
        WorldTask(
            task_id="crit",
            is_critical=True,
            deadline=6,
            reward=2.0,
            miss_penalty=10.0,
            escalation_cost=0.80,
            escalation_lead_time=1,
            candidate_slots=("s_a", "s_b", "s_fb"),
            preferred_slot="s_a",
            preferred_bonus=_uniform_param(rng, 1.0, 1.4),
        )
    ]
    invalidation_step = rng.choice((2, 3))
    contention: dict[int, list[str]] = {}
    fb_step = rng.choice((2, 3))
    contention.setdefault(fb_step, []).append("s_fb")
    contention_schedule = {
        step: tuple(slot_ids)
        for step, slot_ids in sorted(contention.items())
    }
    scenario = _finish_scenario(
        seed=seed,
        regime="mid_horizon_invalidation",
        horizon=horizon,
        tasks=tasks,
        slots=slots,
        queries=queries,
        max_holds=2,
        max_pending_asks=2,
        factor_priors=factor_priors,
        rng=rng,
        contention_schedule=contention_schedule,
        invalidation_events=((invalidation_step, "f_a"),),
    )
    scenario["true_factors"]["f_a"] = 1
    return scenario


def _finish_scenario(
    *,
    seed: int,
    regime: str,
    horizon: int,
    tasks: list[WorldTask],
    slots: list[ResourceSlot],
    queries: list[HiddenQuery],
    max_holds: int,
    max_pending_asks: int,
    factor_priors: dict[str, float],
    rng: random.Random,
    contention_schedule: dict[int, tuple[str, ...]],
    invalidation_events: tuple[tuple[int, str], ...],
) -> Scenario:
    true_factors = {
        factor_id: (
            1 if rng.random() < factor_priors[factor_id] else 0
        )
        for factor_id in sorted(factor_priors)
    }
    reply_outcomes = {
        query.query_id: (
            True if rng.random() < query.reply_prob else False
        )
        for query in sorted(queries, key=lambda item: item.query_id)
    }
    return Scenario(
        {
            "seed": int(seed),
            "regime": regime,
            "horizon": int(horizon),
            "tasks": tuple(
                sorted(tasks, key=lambda item: item.task_id)
            ),
            "slots": tuple(
                sorted(slots, key=lambda item: item.slot_id)
            ),
            "queries": tuple(
                sorted(queries, key=lambda item: item.query_id)
            ),
            "max_holds": int(max_holds),
            "max_pending_asks": int(max_pending_asks),
            "factor_priors": {
                key: float(value)
                for key, value in sorted(factor_priors.items())
            },
            "true_factors": {
                key: int(value)
                for key, value in sorted(true_factors.items())
            },
            "reply_outcomes": {
                key: bool(value)
                for key, value in sorted(reply_outcomes.items())
            },
            "contention_schedule": {
                int(step): tuple(slot_ids)
                for step, slot_ids in sorted(
                    contention_schedule.items()
                )
            },
            "invalidation_events": tuple(
                (int(step), str(factor_id))
                for step, factor_id in invalidation_events
            ),
        }
    )


def generate_scenario(seed: int, regime: str) -> Scenario:
    """Generate a deterministic scenario for ``(seed, regime)``."""
    if regime not in REGIMES:
        raise ValueError(
            f"unknown regime {regime!r}; expected one of {REGIMES!r}"
        )
    seed_int = int(seed)
    rng = random.Random(seed_int)
    if regime == "hold_enables_ask":
        return _generate_hold_enables_ask(seed_int, rng)
    if regime == "shared_contention":
        return _generate_shared_contention(seed_int, rng)
    if regime == "delayed_silence":
        return _generate_delayed_silence(seed_int, rng)
    return _generate_mid_horizon_invalidation(seed_int, rng)


def _scenario_get(scenario: Any, key: str, default: Any = None) -> Any:
    if isinstance(scenario, dict):
        return scenario.get(key, default)
    return getattr(scenario, key, default)


def _as_task_map(value: Any) -> dict[str, WorldTask]:
    if isinstance(value, dict):
        return dict(value)
    return {task.task_id: task for task in value}


def _as_slot_map(value: Any) -> dict[str, ResourceSlot]:
    if isinstance(value, dict):
        return dict(value)
    return {slot.slot_id: slot for slot in value}


def _as_query_map(value: Any) -> dict[str, HiddenQuery]:
    if isinstance(value, dict):
        return dict(value)
    return {query.query_id: query for query in value}


class DynamicWorld:
    """Deterministic partially observable multi-step resource world."""

    def __init__(
        self,
        scenario: Any = None,
        regime: str | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        if isinstance(scenario, int) and regime is not None:
            scenario = generate_scenario(scenario, regime)
        elif scenario is None:
            if seed is None or regime is None:
                raise ValueError(
                    "provide a scenario, or both seed and regime"
                )
            scenario = generate_scenario(seed, regime)
        self.seed = int(_scenario_get(scenario, "seed", 0))
        self.regime = str(
            _scenario_get(scenario, "regime", REGIMES[0])
        )
        self.horizon = int(_scenario_get(scenario, "horizon", 8))
        self._tasks = _as_task_map(
            _scenario_get(scenario, "tasks", ())
        )
        self._slots = _as_slot_map(
            _scenario_get(scenario, "slots", ())
        )
        self._queries = _as_query_map(
            _scenario_get(scenario, "queries", ())
        )
        self._max_holds = int(
            _scenario_get(scenario, "max_holds", 1)
        )
        self._max_pending_asks = int(
            _scenario_get(scenario, "max_pending_asks", 2)
        )
        self._factor_priors = {
            str(key): float(value)
            for key, value in dict(
                _scenario_get(scenario, "factor_priors", {}) or {}
            ).items()
        }
        true_factors_raw = _scenario_get(
            scenario, "true_factors", None
        )
        if isinstance(true_factors_raw, dict):
            self._initial_true_factors = {
                str(key): int(value)
                for key, value in true_factors_raw.items()
            }
        else:
            self._initial_true_factors = {
                factor_id: (
                    1 if self._factor_priors.get(factor_id, 0.5) >= 0.5 else 0
                )
                for factor_id in self._factor_priors
            }
        reply_raw = _scenario_get(
            scenario, "reply_outcomes", {}
        ) or {}
        self._reply_outcomes = {
            str(key): bool(value)
            for key, value in dict(reply_raw).items()
        }
        contention_raw = _scenario_get(
            scenario, "contention_schedule", {}
        ) or {}
        self._contention_schedule: dict[int, tuple[str, ...]] = {}
        for step, slot_ids in dict(contention_raw).items():
            if isinstance(slot_ids, str):
                ids: tuple[str, ...] = (slot_ids,)
            else:
                ids = tuple(str(slot_id) for slot_id in slot_ids)
            self._contention_schedule[int(step)] = ids
        self._invalidation_events: tuple[tuple[int, str], ...] = tuple(
            (int(step), str(factor_id))
            for step, factor_id in (
                _scenario_get(scenario, "invalidation_events", ())
                or ()
            )
        )
        self.scenario = Scenario(
            {
                "seed": self.seed,
                "regime": self.regime,
                "horizon": self.horizon,
                "tasks": tuple(self._tasks.values()),
                "slots": tuple(self._slots.values()),
                "queries": tuple(self._queries.values()),
                "max_holds": self._max_holds,
                "max_pending_asks": self._max_pending_asks,
                "factor_priors": dict(self._factor_priors),
                "true_factors": dict(self._initial_true_factors),
                "reply_outcomes": dict(self._reply_outcomes),
                "contention_schedule": dict(
                    self._contention_schedule
                ),
                "invalidation_events": self._invalidation_events,
            }
        )
        self._true_factors: dict[str, int] = {}
        self._step = 0
        self._slot_status: dict[str, str] = {}
        self._hold_expiry: dict[str, int] = {}
        self._completed_tasks: set[str] = set()
        self._escalated_tasks: set[str] = set()
        self._failed_tasks: set[str] = set()
        self._known_factors: dict[str, int] = {}
        self._pending_asks: dict[str, dict] = {}
        self._asked_queries: set[str] = set()
        self._invalidated_factors: set[str] = set()
        self._task_reward = 0.0
        self._hold_cost = 0.0
        self._ask_cost = 0.0
        self._escalation_cost = 0.0
        self._miss_penalty = 0.0
        self._invalid_commits = 0
        self._escalations = 0
        self._holds_acquired = 0
        self._asks_sent = 0
        self._waits = 0
        self._invalidated_rollbacks = 0
        self._events: list[WorldEvent] = []
        self.reset()

    # ------------------------------------------------------------------
    # Observable state helpers
    # ------------------------------------------------------------------
    @property
    def tasks(self) -> dict[str, WorldTask]:
        return dict(self._tasks)

    @property
    def slots(self) -> dict[str, ResourceSlot]:
        return dict(self._slots)

    @property
    def queries(self) -> dict[str, HiddenQuery]:
        return dict(self._queries)

    @property
    def max_holds(self) -> int:
        return self._max_holds

    @property
    def max_pending_asks(self) -> int:
        return self._max_pending_asks

    @property
    def factor_priors(self) -> dict[str, float]:
        return dict(self._factor_priors)

    def observe(self) -> BeliefState:
        return BeliefState(
            step=self._step,
            horizon=self.horizon,
            tasks=dict(self._tasks),
            slots=dict(self._slots),
            queries=dict(self._queries),
            completed_tasks=frozenset(self._completed_tasks),
            escalated_tasks=frozenset(self._escalated_tasks),
            failed_tasks=frozenset(self._failed_tasks),
            slot_status=dict(self._slot_status),
            hold_expiry=dict(self._hold_expiry),
            max_holds=self._max_holds,
            max_pending_asks=self._max_pending_asks,
            factor_priors=dict(self._factor_priors),
            known_factors=dict(self._known_factors),
            pending_asks={
                key: dict(value)
                for key, value in self._pending_asks.items()
            },
            asked_queries=frozenset(self._asked_queries),
            invalidated_factors=frozenset(
                self._invalidated_factors
            ),
        )

    def reset(self) -> BeliefState:
        self._step = 0
        self._true_factors = dict(self._initial_true_factors)
        self._slot_status = {
            slot_id: "free" for slot_id in self._slots
        }
        self._hold_expiry = {}
        self._completed_tasks = set()
        self._escalated_tasks = set()
        self._failed_tasks = set()
        self._known_factors = {}
        self._pending_asks = {}
        self._asked_queries = set()
        self._invalidated_factors = set()
        self._task_reward = 0.0
        self._hold_cost = 0.0
        self._ask_cost = 0.0
        self._escalation_cost = 0.0
        self._miss_penalty = 0.0
        self._invalid_commits = 0
        self._escalations = 0
        self._holds_acquired = 0
        self._asks_sent = 0
        self._waits = 0
        self._invalidated_rollbacks = 0
        self._events = []
        return self.observe()

    def done(self) -> bool:
        return self._step >= self.horizon

    def _net_utility(self) -> float:
        return (
            self._task_reward
            - self._hold_cost
            - self._ask_cost
            - self._escalation_cost
            - self._miss_penalty
        )

    def _emit(
        self, events: list[WorldEvent], step: int, kind: str, **detail
    ) -> None:
        event = WorldEvent(step=step, kind=kind, detail=detail)
        events.append(event)
        self._events.append(event)

    def _active_task_ids(self) -> list[str]:
        return [
            task_id
            for task_id in sorted(self._tasks)
            if task_id not in self._completed_tasks
            and task_id not in self._escalated_tasks
            and task_id not in self._failed_tasks
        ]

    def _can_escalate_now(self, task: WorldTask) -> bool:
        return (
            task.task_id not in self._completed_tasks
            and task.task_id not in self._escalated_tasks
            and task.task_id not in self._failed_tasks
            and self._step
            <= task.deadline - task.escalation_lead_time
        )

    @staticmethod
    def _normalize_kind(kind: Any) -> ActionKind | None:
        if isinstance(kind, ActionKind):
            return kind
        try:
            return ActionKind(str(kind))
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Step transition
    # ------------------------------------------------------------------
    def step(
        self, action: Action
    ) -> tuple[BeliefState, float, bool, list[WorldEvent]]:
        if self.done():
            events = [
                WorldEvent(
                    step=self._step,
                    kind="action_denied",
                    detail={
                        "action": str(getattr(action, "kind", "")),
                        "reason": "episode_done",
                    },
                )
            ]
            return self.observe(), 0.0, True, events

        t = self._step
        events: list[WorldEvent] = []
        utility_before = self._net_utility()
        kind = self._normalize_kind(getattr(action, "kind", None))
        task_id = getattr(action, "task_id", None)
        slot_id = getattr(action, "slot_id", None)
        query_id = getattr(action, "query_id", None)
        action_detail = {
            "action": kind.value if kind is not None else "UNKNOWN",
            "task_id": task_id,
            "slot_id": slot_id,
            "query_id": query_id,
        }

        def deny(reason: str) -> None:
            self._emit(
                events,
                t,
                "action_denied",
                **action_detail,
                reason=reason,
            )

        if kind is None:
            deny("unknown_action")
        elif kind == ActionKind.HOLD:
            slot = self._slots.get(slot_id) if slot_id else None
            if slot is None:
                deny("unknown_slot")
            elif self._slot_status.get(slot_id) != "free":
                deny("slot_not_free")
            elif (
                sum(
                    1
                    for status in self._slot_status.values()
                    if status == "held"
                )
                >= self._max_holds
            ):
                deny("hold_quota_full")
            else:
                self._slot_status[slot_id] = "held"
                expiry = t + int(slot.hold_ttl)
                self._hold_expiry[slot_id] = expiry
                self._hold_cost += float(slot.hold_cost)
                self._holds_acquired += 1
                self._emit(
                    events,
                    t,
                    "action_executed",
                    **action_detail,
                )
                self._emit(
                    events,
                    t,
                    "hold_acquired",
                    slot_id=slot_id,
                    expiry=expiry,
                    cost=float(slot.hold_cost),
                )
        elif kind == ActionKind.RELEASE:
            if not slot_id or slot_id not in self._slots:
                deny("unknown_slot")
            elif self._slot_status.get(slot_id) != "held":
                deny("slot_not_held")
            else:
                self._slot_status[slot_id] = "free"
                self._hold_expiry.pop(slot_id, None)
                self._emit(
                    events,
                    t,
                    "action_executed",
                    **action_detail,
                )
                self._emit(
                    events,
                    t,
                    "hold_released",
                    slot_id=slot_id,
                    reason="released",
                )
        elif kind == ActionKind.ASK:
            query = (
                self._queries.get(query_id) if query_id else None
            )
            if query is None:
                deny("unknown_query")
            elif query_id in self._asked_queries:
                deny("query_already_asked")
            elif query_id in self._pending_asks:
                deny("query_already_pending")
            elif len(self._pending_asks) >= self._max_pending_asks:
                deny("pending_ask_quota_full")
            elif query.factor_id in self._known_factors:
                deny("factor_already_known")
            elif t + int(query.delay) > self.horizon:
                deny("response_would_exceed_horizon")
            else:
                resolve_at = t + int(query.delay)
                timeout_at = resolve_at + 1
                self._asked_queries.add(query_id)
                self._pending_asks[query_id] = {
                    "resolve_at": resolve_at,
                    "timeout_at": timeout_at,
                    "factor_id": query.factor_id,
                }
                self._ask_cost += float(query.ask_cost)
                self._asks_sent += 1
                self._emit(
                    events,
                    t,
                    "action_executed",
                    **action_detail,
                    factor_id=query.factor_id,
                    resolve_at=resolve_at,
                    timeout_at=timeout_at,
                )
        elif kind == ActionKind.EXECUTE:
            task = self._tasks.get(task_id) if task_id else None
            slot = self._slots.get(slot_id) if slot_id else None
            if task is None:
                deny("unknown_task")
            elif task.task_id not in self._active_task_ids():
                deny("task_not_active")
            elif slot is None or slot_id not in task.candidate_slots:
                deny("invalid_slot_for_task")
            else:
                unavailable = (
                    self._slot_status.get(slot_id) in {"taken", "used"}
                )
                factor_ok = True
                factor_reason = ""
                if slot.factor_id is not None:
                    known = self._known_factors.get(slot.factor_id)
                    true_value = self._true_factors.get(
                        slot.factor_id, 0
                    )
                    if known != 1:
                        factor_ok = False
                        factor_reason = "factor_not_certified"
                    elif int(true_value) != 1:
                        factor_ok = False
                        factor_reason = "factor_false"
                if unavailable or not factor_ok:
                    self._invalid_commits += 1
                    self._failed_tasks.add(task.task_id)
                    self._miss_penalty += float(task.miss_penalty)
                    reason = (
                        "slot_unavailable"
                        if unavailable
                        else factor_reason
                    )
                    self._emit(
                        events,
                        t,
                        "invalid_commit",
                        **action_detail,
                        reason=reason,
                    )
                    deny("invalid_commit")
                else:
                    self._completed_tasks.add(task.task_id)
                    self._slot_status[slot_id] = "used"
                    self._hold_expiry.pop(slot_id, None)
                    bonus = (
                        float(task.preferred_bonus)
                        if task.preferred_slot == slot_id
                        else 0.0
                    )
                    gained = float(task.reward) + bonus
                    self._task_reward += gained
                    self._emit(
                        events,
                        t,
                        "action_executed",
                        **action_detail,
                        reward=gained,
                        preferred_bonus=bonus,
                    )
        elif kind == ActionKind.WAIT:
            self._waits += 1
            self._emit(
                events,
                t,
                "action_executed",
                **action_detail,
            )
        elif kind == ActionKind.ESCALATE:
            task = self._tasks.get(task_id) if task_id else None
            if task is None:
                deny("unknown_task")
            elif task.task_id not in self._active_task_ids():
                deny("task_not_active")
            elif not self._can_escalate_now(task):
                deny("too_late_to_escalate")
            else:
                self._escalated_tasks.add(task.task_id)
                self._escalation_cost += float(
                    task.escalation_cost
                )
                self._escalations += 1
                self._emit(
                    events,
                    t,
                    "action_executed",
                    **action_detail,
                )
                self._emit(
                    events,
                    t,
                    "task_escalated",
                    task_id=task.task_id,
                    cost=float(task.escalation_cost),
                )

        # Exogenous dynamics at the end of step t -> t + 1.
        self._step += 1
        current = self._step

        # 1. Scheduled fact invalidations.
        for sched_step, factor_id in self._invalidation_events:
            if sched_step != current:
                continue
            self._known_factors.pop(factor_id, None)
            self._invalidated_factors.add(factor_id)
            self._true_factors[factor_id] = 0
            self._emit(
                events,
                current,
                "fact_invalidated",
                factor_id=factor_id,
            )
            for held_slot_id in sorted(self._slots):
                slot = self._slots[held_slot_id]
                if (
                    slot.factor_id == factor_id
                    and self._slot_status.get(held_slot_id)
                    == "held"
                ):
                    self._slot_status[held_slot_id] = "free"
                    self._hold_expiry.pop(held_slot_id, None)
                    self._invalidated_rollbacks += 1
                    self._emit(
                        events,
                        current,
                        "hold_released",
                        slot_id=held_slot_id,
                        reason="fact_invalidated",
                        factor_id=factor_id,
                    )

        # 2. Hold TTL expiration.
        for held_slot_id in sorted(self._slots):
            if self._slot_status.get(held_slot_id) != "held":
                continue
            expiry = self._hold_expiry.get(held_slot_id)
            if expiry is not None and expiry <= current:
                self._slot_status[held_slot_id] = "free"
                self._hold_expiry.pop(held_slot_id, None)
                self._emit(
                    events,
                    current,
                    "hold_expired",
                    slot_id=held_slot_id,
                    expiry=expiry,
                )

        # 3. Resolve pending inquiries.
        for pending_query_id in sorted(self._pending_asks):
            pending = self._pending_asks.get(pending_query_id)
            if pending is None:
                continue
            factor_id = str(pending["factor_id"])
            replied = bool(
                self._reply_outcomes.get(
                    pending_query_id, False
                )
            )
            if replied:
                if current >= int(pending["resolve_at"]):
                    self._pending_asks.pop(
                        pending_query_id, None
                    )
                    if factor_id not in self._invalidated_factors:
                        value = int(
                            self._true_factors.get(factor_id, 0)
                        )
                        self._known_factors[factor_id] = value
                        self._emit(
                            events,
                            current,
                            "reply_received",
                            query_id=pending_query_id,
                            factor_id=factor_id,
                            value=value,
                        )
            else:
                if current >= int(pending["timeout_at"]):
                    self._pending_asks.pop(
                        pending_query_id, None
                    )
                    self._emit(
                        events,
                        current,
                        "reply_timeout",
                        query_id=pending_query_id,
                        factor_id=factor_id,
                    )

        # 4. External contention at this step.
        for contended_slot_id in self._contention_schedule.get(
            current, ()
        ):
            if contended_slot_id not in self._slots:
                continue
            if (
                self._slot_status.get(contended_slot_id)
                == "free"
            ):
                self._slot_status[contended_slot_id] = "taken"
                self._emit(
                    events,
                    current,
                    "external_slot_taken",
                    slot_id=contended_slot_id,
                )

        # 5. Deadline failures.
        for due_task_id in sorted(self._tasks):
            if due_task_id in self._completed_tasks:
                continue
            if due_task_id in self._escalated_tasks:
                continue
            if due_task_id in self._failed_tasks:
                continue
            task = self._tasks[due_task_id]
            if current > task.deadline:
                self._failed_tasks.add(due_task_id)
                self._miss_penalty += float(task.miss_penalty)
                if task.is_critical:
                    self._emit(
                        events,
                        current,
                        "critical_missed",
                        task_id=due_task_id,
                        penalty=float(task.miss_penalty),
                    )

        reward = self._net_utility() - utility_before
        return self.observe(), round(reward, 10), self.done(), events

    def episode_result(self) -> EpisodeResult:
        critical_total = sum(
            1
            for task in self._tasks.values()
            if task.is_critical
        )
        critical_survived = sum(
            1
            for task_id, task in self._tasks.items()
            if task.is_critical
            and (
                task_id in self._completed_tasks
                or task_id in self._escalated_tasks
            )
        )
        critical_missed = sum(
            1
            for task_id, task in self._tasks.items()
            if task.is_critical
            and task_id in self._failed_tasks
        )
        ordinary_total = sum(
            1
            for task in self._tasks.values()
            if not task.is_critical
        )
        ordinary_completed = sum(
            1
            for task_id, task in self._tasks.items()
            if not task.is_critical
            and task_id in self._completed_tasks
        )
        net_utility = round(self._net_utility(), 10)
        return EpisodeResult(
            seed=self.seed,
            regime=self.regime,
            net_utility=net_utility,
            task_reward=round(self._task_reward, 10),
            hold_cost=round(self._hold_cost, 10),
            ask_cost=round(self._ask_cost, 10),
            escalation_cost=round(self._escalation_cost, 10),
            miss_penalty=round(self._miss_penalty, 10),
            critical_total=critical_total,
            critical_survived=critical_survived,
            critical_missed=critical_missed,
            ordinary_completed=ordinary_completed,
            ordinary_total=ordinary_total,
            invalid_commits=self._invalid_commits,
            escalations=self._escalations,
            holds_acquired=self._holds_acquired,
            asks_sent=self._asks_sent,
            waits=self._waits,
            events=tuple(self._events),
            invalidated_rollbacks=self._invalidated_rollbacks,
        )


__all__ = [
    "REGIMES",
    "ActionKind",
    "Action",
    "ResourceSlot",
    "WorldTask",
    "HiddenQuery",
    "WorldEvent",
    "BeliefState",
    "EpisodeResult",
    "Scenario",
    "generate_scenario",
    "DynamicWorld",
]
