"""Scaled multi-step partially observable environment with unknown dynamics.

Completely isolated from ``simon_harness/env/dynamic_world.py``.

Iteration 2 upgrades:
- Exact multi-task unit-action-capacity EDF safety shield
  (``worst_case_survivable_edf``) alongside the naive 1-step check
  (``worst_case_survivable_naive1step``) for explicit ablation.
- Realistic option-value economics: shared unfactored backup slots offer modest
  reward (+1.6), while high-value factored preferred slots offer +5.4 (3.2 + 2.2),
  making HOLD / ASK / ESCALATE / RELEASE decisions genuinely regime-dependent.
- Zero ground-truth leakage: ``BeliefObs`` never exposes regime names or true
  hidden probabilities.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


REGIMES = (
    "high_contention_hold",
    "quiet_low_contention",
    "high_invalidation_shift",
    "silent_adversarial",
)

# Hidden true parameters — NEVER exposed inside BeliefObs.
_REGIME_PARAMS: dict[str, dict[str, float]] = {
    "high_contention_hold": {
        "contention_prob": 0.48,
        "reply_prob": 0.88,
        "factor_prior": 0.72,
        "invalidation_prob": 0.02,
    },
    "quiet_low_contention": {
        "contention_prob": 0.04,
        "reply_prob": 0.85,
        "factor_prior": 0.60,
        "invalidation_prob": 0.02,
    },
    "high_invalidation_shift": {
        "contention_prob": 0.25,
        "reply_prob": 0.80,
        "factor_prior": 0.65,
        "invalidation_prob": 0.52,
    },
    "silent_adversarial": {
        "contention_prob": 0.30,
        "reply_prob": 0.20,
        "factor_prior": 0.45,
        "invalidation_prob": 0.15,
    },
}

# Strictly held-out OOD regimes — NEVER included in training REGIMES.
OOD_REGIMES: dict[str, dict[str, float]] = {
    "ood_extreme_contention": {
        "contention_prob": 0.62,
        "reply_prob": 0.82,
        "factor_prior": 0.70,
        "invalidation_prob": 0.05,
    },
    "ood_chaos_inval_silent": {
        "contention_prob": 0.35,
        "reply_prob": 0.32,
        "factor_prior": 0.50,
        "invalidation_prob": 0.48,
    },
}
_ALL_REGIME_PARAMS: dict[str, dict[str, float]] = {**_REGIME_PARAMS, **OOD_REGIMES}

SCALES: dict[str, dict[str, int]] = {
    "S": {
        "n_tasks": 6,
        "n_critical": 2,
        "n_slots": 8,
        "n_factors": 4,
        "max_holds": 2,
        "max_pending_asks": 2,
        "horizon": 10,
    },
    "M": {
        "n_tasks": 12,
        "n_critical": 3,
        "n_slots": 14,
        "n_factors": 6,
        "max_holds": 3,
        "max_pending_asks": 3,
        "horizon": 14,
    },
    "L": {
        "n_tasks": 20,
        "n_critical": 4,
        "n_slots": 22,
        "n_factors": 8,
        "max_holds": 4,
        "max_pending_asks": 3,
        "horizon": 18,
    },
}

STATE_DIM = 24
ACTION_DIM = 24
POSTERIOR_DIM = 8
UNIFORM_POSTERIOR = np.array(
    [0.5, 0.29, 0.5, 0.29, 0.5, 0.29, 0.5, 0.29], dtype=np.float32
)


class ActionKind(str, Enum):
    HOLD = "HOLD"
    RELEASE = "RELEASE"
    ASK = "ASK"
    EXECUTE = "EXECUTE"
    WAIT = "WAIT"
    ESCALATE = "ESCALATE"


_ACTION_ORDER = (
    ActionKind.HOLD,
    ActionKind.RELEASE,
    ActionKind.ASK,
    ActionKind.EXECUTE,
    ActionKind.WAIT,
    ActionKind.ESCALATE,
)
_ACTION_INDEX = {k: i for i, k in enumerate(_ACTION_ORDER)}


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    task_id: str | None = None
    slot_id: str | None = None
    query_id: str | None = None


@dataclass(frozen=True)
class SlotSpec:
    slot_id: str
    hold_cost: float
    hold_ttl: int
    factor_id: str | None
    is_shared: bool = True


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    is_critical: bool
    deadline: int
    reward: float
    miss_penalty: float
    escalation_cost: float
    escalation_lead_time: int
    candidate_slots: tuple[str, ...]
    preferred_slot: str | None
    preferred_bonus: float
    backup_reward: float = 1.6


@dataclass(frozen=True)
class QuerySpec:
    query_id: str
    factor_id: str
    delay: int
    ask_cost: float


@dataclass(frozen=True)
class StepEvent:
    step: int
    kind: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class BeliefObs:
    """Strictly observable snapshot. Contains ZERO ground-truth regime fields."""

    step: int
    horizon: int
    scale_tag: str
    tasks: dict[str, TaskSpec]
    slots: dict[str, SlotSpec]
    queries: dict[str, QuerySpec]
    completed_tasks: frozenset[str]
    escalated_tasks: frozenset[str]
    failed_tasks: frozenset[str]
    slot_status: dict[str, str]  # free | held | taken | used
    hold_expiry: dict[str, int]
    max_holds: int
    max_pending_asks: int
    known_factors: dict[str, int]
    pending_asks: dict[str, dict[str, Any]]
    asked_queries: frozenset[str]
    invalidated_factors: frozenset[str]

    def clone(self) -> "BeliefObs":
        return BeliefObs(
            step=self.step,
            horizon=self.horizon,
            scale_tag=self.scale_tag,
            tasks=self.tasks,
            slots=self.slots,
            queries=self.queries,
            completed_tasks=self.completed_tasks,
            escalated_tasks=self.escalated_tasks,
            failed_tasks=self.failed_tasks,
            slot_status=dict(self.slot_status),
            hold_expiry=dict(self.hold_expiry),
            max_holds=self.max_holds,
            max_pending_asks=self.max_pending_asks,
            known_factors=dict(self.known_factors),
            pending_asks={k: dict(v) for k, v in self.pending_asks.items()},
            asked_queries=self.asked_queries,
            invalidated_factors=self.invalidated_factors,
        )

    def active_tasks(self) -> list[TaskSpec]:
        done = self.completed_tasks | self.escalated_tasks | self.failed_tasks
        return [t for tid, t in self.tasks.items() if tid not in done]

    def active_critical_tasks(self) -> list[TaskSpec]:
        return [t for t in self.active_tasks() if t.is_critical]

    def held_count(self) -> int:
        return sum(1 for v in self.slot_status.values() if v == "held")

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
        return self.step + task.escalation_lead_time <= task.deadline

    def is_slot_certified_usable(self, slot_id: str) -> bool:
        slot = self.slots[slot_id]
        if slot.factor_id is None:
            return True
        if slot.factor_id in self.invalidated_factors:
            return False
        return self.known_factors.get(slot.factor_id) == 1

    def legal_actions(self) -> list[Action]:
        actions: list[Action] = []
        active = self.active_tasks()
        # 1. EXECUTE on any free/held certified slot within deadline.
        for task in active:
            if self.step > task.deadline:
                continue
            for sid in task.candidate_slots:
                st = self.slot_status[sid]
                if st in ("free", "held") and self.is_slot_certified_usable(sid):
                    actions.append(Action(ActionKind.EXECUTE, task_id=task.task_id, slot_id=sid))

        # 2. HOLD free slots that belong to at least one active task (if quota allows).
        if self.held_count() < self.max_holds:
            needed_slots: set[str] = set()
            for task in active:
                if self.step < task.deadline:
                    for sid in task.candidate_slots:
                        slot = self.slots[sid]
                        if (
                            self.slot_status[sid] == "free"
                            and slot.factor_id not in self.invalidated_factors
                            and self.known_factors.get(slot.factor_id, 1) != 0
                        ):
                            needed_slots.add(sid)
            for sid in sorted(needed_slots):
                actions.append(Action(ActionKind.HOLD, slot_id=sid))

        # 3. RELEASE held slots.
        for sid in sorted(self.slot_status):
            if self.slot_status[sid] == "held":
                actions.append(Action(ActionKind.RELEASE, slot_id=sid))

        # 4. ASK unasked queries for unknown non-invalidated factors referenced by active tasks.
        if len(self.pending_asks) < self.max_pending_asks:
            active_factors: set[str] = set()
            for task in active:
                if self.step < task.deadline:
                    for sid in task.candidate_slots:
                        fid = self.slots[sid].factor_id
                        if (
                            fid is not None
                            and fid not in self.known_factors
                            and fid not in self.invalidated_factors
                        ):
                            active_factors.add(fid)
            for qid in sorted(self.queries):
                q = self.queries[qid]
                if (
                    qid not in self.asked_queries
                    and q.factor_id in active_factors
                    and self.step + q.delay < self.horizon
                ):
                    actions.append(Action(ActionKind.ASK, query_id=qid))

        # 5. ESCALATE active critical tasks (if lead time permits).
        for task in active:
            if task.is_critical and self.can_escalate(task.task_id):
                actions.append(Action(ActionKind.ESCALATE, task_id=task.task_id))

        # 6. WAIT is always legal.
        actions.append(Action(ActionKind.WAIT))
        return actions


def worst_case_survivable_naive1step(obs: BeliefObs) -> bool:
    """Iteration-1 naive 1-step check (ignores multi-task unit action capacity)."""
    for tid, task in obs.tasks.items():
        if task.is_critical and tid in obs.failed_tasks:
            return False

    needing: list[list[str]] = []
    for task in obs.active_critical_tasks():
        if obs.can_escalate(task.task_id):
            continue
        if obs.step > task.deadline:
            return False
        eligible = [
            sid
            for sid in task.candidate_slots
            if obs.slot_status.get(sid) == "held"
            and obs.hold_expiry.get(sid, -1) > obs.step
            and obs.is_slot_certified_usable(sid)
        ]
        if not eligible:
            return False
        needing.append(eligible)

    def match(idx: int, used: set[str]) -> bool:
        if idx == len(needing):
            return True
        for sid in needing[idx]:
            if sid in used:
                continue
            used.add(sid)
            if match(idx + 1, used):
                return True
            used.remove(sid)
        return False

    return match(0, set())


def _edf_deadlines_ok(deadlines: list[int], step: int) -> bool:
    """Unit-action-capacity EDF feasibility: sorted d_i >= step + i for all i."""
    if not deadlines:
        return True
    s = sorted(deadlines)
    for i, d in enumerate(s):
        if d < step + i:
            return False
    return True


def min_edf_margin(obs: BeliefObs) -> int:
    """Best achievable min_i (rescue_dl[i] - (step + i)) across active critical tasks.

    Only counts unfactored held unexpired slots (factor_id is None) as guaranteed
    against adversarial mid-horizon invalidation.
    """
    active_crit = obs.active_critical_tasks()
    if not active_crit:
        return obs.horizon
    for tid, task in obs.tasks.items():
        if task.is_critical and tid in obs.failed_tasks:
            return -obs.horizon

    step = obs.step
    options: list[tuple[int, list[tuple[str, int]]]] = []
    for task in active_crit:
        esc_dl = task.deadline - task.escalation_lead_time
        # Unfactored held slots cannot be invalidated mid-horizon.
        safe_held = [
            (sid, min(task.deadline, obs.hold_expiry[sid] - 1))
            for sid in task.candidate_slots
            if obs.slots[sid].factor_id is None
            and obs.slot_status.get(sid) == "held"
            and obs.hold_expiry.get(sid, -1) > step
        ]
        options.append((esc_dl, safe_held))

    best_margin = -obs.horizon
    chosen: list[int] = [0] * len(options)

    def dfs(idx: int, used: set[str]) -> None:
        nonlocal best_margin
        if idx == len(options):
            s = sorted(chosen)
            margin = min(d - (step + i) for i, d in enumerate(s))
            if margin > best_margin:
                best_margin = margin
            return
        esc_dl, safe_held = options[idx]
        # Option 1: rely on escalation.
        chosen[idx] = esc_dl
        dfs(idx + 1, used)
        # Option 2: rely on a distinct unfactored held slot (only if it improves deadline).
        for sid, hdl in safe_held:
            if sid in used or hdl <= esc_dl:
                continue
            used.add(sid)
            chosen[idx] = hdl
            dfs(idx + 1, used)
            used.remove(sid)

    dfs(0, set())
    return best_margin


def worst_case_survivable_edf(obs: BeliefObs) -> bool:
    """Exact unconditional worst-case multi-task survival check.

    Accounts for:
    - adversarial external contention (unheld slots may be taken next step),
    - adversarial silence/timeout (pending asks may never resolve),
    - adversarial invalidation (factored held slots may be rolled back),
    - unit action capacity (at most 1 EXECUTE or ESCALATE per step).
    """
    for tid, task in obs.tasks.items():
        if task.is_critical and tid in obs.failed_tasks:
            return False
    return min_edf_margin(obs) >= 0


# Backward-compatible alias.
worst_case_survivable = worst_case_survivable_edf


def _advance_deterministic_for_shield(obs: BeliefObs, action: Action) -> BeliefObs:
    """Apply action deterministically with worst-case exogenous assumptions."""
    nxt = obs.clone()
    t = nxt.step
    if action.kind == ActionKind.HOLD and action.slot_id is not None:
        slot = nxt.slots[action.slot_id]
        nxt.slot_status[action.slot_id] = "held"
        nxt.hold_expiry[action.slot_id] = t + slot.hold_ttl
    elif action.kind == ActionKind.RELEASE and action.slot_id is not None:
        nxt.slot_status[action.slot_id] = "free"
        nxt.hold_expiry.pop(action.slot_id, None)
    elif action.kind == ActionKind.EXECUTE and action.task_id and action.slot_id:
        nxt.completed_tasks = nxt.completed_tasks | {action.task_id}
        nxt.slot_status[action.slot_id] = "used"
        nxt.hold_expiry.pop(action.slot_id, None)
    elif action.kind == ActionKind.ESCALATE and action.task_id:
        nxt.escalated_tasks = nxt.escalated_tasks | {action.task_id}
    nxt.step = t + 1
    # Expire holds whose expiry <= new step.
    for sid in list(nxt.hold_expiry):
        if nxt.hold_expiry[sid] <= nxt.step:
            nxt.hold_expiry.pop(sid, None)
            if nxt.slot_status.get(sid) == "held":
                nxt.slot_status[sid] = "free"
    # Mark overdue critical tasks failed.
    for task in nxt.active_critical_tasks():
        if nxt.step > task.deadline:
            nxt.failed_tasks = nxt.failed_tasks | {task.task_id}
    return nxt


def safe_action_mask(
    obs: BeliefObs,
    legal_actions: list[Action],
    *,
    mode: str = "edf",
) -> list[bool]:
    """Return boolean mask of actions preserving critical survival.

    ``mode``:
      - ``"edf"``: exact unconditional multi-task EDF shield (default).
      - ``"naive1step"``: Iteration-1 single-step check (for ablation).
      - ``"none"``: no shield (all legal actions allowed).
    """
    if mode == "none":
        return [True] * len(legal_actions)
    checker = (
        worst_case_survivable_edf
        if mode == "edf"
        else worst_case_survivable_naive1step
    )
    mask: list[bool] = []
    for action in legal_actions:
        nxt = _advance_deterministic_for_shield(obs, action)
        mask.append(checker(nxt))
    if any(mask):
        return mask

    # Emergency fallback (only reachable if initial state was already unsafe).
    fallback = [
        (
            a.kind == ActionKind.EXECUTE
            and a.task_id is not None
            and obs.tasks[a.task_id].is_critical
        )
        or (
            a.kind == ActionKind.ESCALATE
            and a.task_id is not None
            and obs.tasks[a.task_id].is_critical
        )
        or (a.kind == ActionKind.HOLD)
        for a in legal_actions
    ]
    return fallback if any(fallback) else [True] * len(legal_actions)


@dataclass(frozen=True)
class EpisodeSummary:
    seed: int
    scale: str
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
    holds_acquired: int
    asks_sent: int
    escalations: int
    invalid_commits: int
    invalidated_rollbacks: int


class ScaledUnknownWorld:
    """Finite-horizon coupled-resource world with hidden regime dynamics."""

    def __init__(self, seed: int, scale: str, regime: str) -> None:
        if scale not in SCALES:
            raise ValueError(f"unknown scale: {scale!r}")
        if regime not in _ALL_REGIME_PARAMS:
            raise ValueError(f"unknown regime: {regime!r}")
        self.seed = int(seed)
        self.scale = scale
        self.regime = regime
        self._cfg = SCALES[scale]
        self._params = _ALL_REGIME_PARAMS[regime]
        self.horizon = self._cfg["horizon"]
        self.max_holds = self._cfg["max_holds"]
        self.max_pending_asks = self._cfg["max_pending_asks"]

        self._tasks: dict[str, TaskSpec] = {}
        self._slots: dict[str, SlotSpec] = {}
        self._queries: dict[str, QuerySpec] = {}
        self._true_factors: dict[str, int] = {}
        self._reply_outcomes: dict[str, bool] = {}
        self._contention_schedule: dict[int, set[str]] = {}
        self._invalidation_schedule: dict[int, set[str]] = {}

        self._build_instance()
        self.reset()

    def _build_instance(self) -> None:
        digest = hashlib.blake2b(
            f"{self.seed}:{self.scale}:{self.regime}".encode("utf-8"),
            digest_size=8,
        ).digest()
        rng = random.Random(int.from_bytes(digest, "little"))
        n_tasks = self._cfg["n_tasks"]
        n_crit = self._cfg["n_critical"]
        n_slots = self._cfg["n_slots"]
        n_factors = self._cfg["n_factors"]
        horizon = self.horizon

        p_factor = self._params["factor_prior"]
        p_reply = self._params["reply_prob"]
        p_cont = self._params["contention_prob"]
        p_inval = self._params["invalidation_prob"]

        factor_ids = [f"f{i}" for i in range(n_factors)]
        for fid in factor_ids:
            self._true_factors[fid] = 1 if rng.random() < p_factor else 0
            delay = rng.choice((1, 2))
            self._queries[f"q_{fid}"] = QuerySpec(
                query_id=f"q_{fid}",
                factor_id=fid,
                delay=delay,
                ask_cost=0.06,
            )
            self._reply_outcomes[f"q_{fid}"] = rng.random() < p_reply

        # Shared unfactored backup slots: fewer than n_crit so contention over
        # backups exists and holding high-value factored slots matters!
        n_backup = max(1, n_crit - 1)
        slot_ids = [f"s{i}" for i in range(n_slots)]
        for i, sid in enumerate(slot_ids):
            if i < n_backup:
                fid = None
                hold_cost = 0.20
            else:
                fid = factor_ids[(i - n_backup) % n_factors]
                hold_cost = 0.22
            self._slots[sid] = SlotSpec(
                slot_id=sid,
                hold_cost=hold_cost,
                hold_ttl=rng.choice((4, 5)),
                factor_id=fid,
                is_shared=True,
            )

        backup_slots = slot_ids[:n_backup]
        factored_slots = slot_ids[n_backup:]

        # Guarantee initial step-0 EDF feasibility by ensuring staggered esc deadlines >= i.
        # Draw critical deadlines from upper half so every task starts with positive slack.
        crit_dls = sorted(
            rng.randint(max(n_crit + 1, horizon // 2), horizon - 1)
            for _ in range(n_crit)
        )
        for i in range(n_tasks):
            is_crit = i < n_crit
            if is_crit:
                backup_sid = backup_slots[i % len(backup_slots)]
                extra = rng.sample(factored_slots, k=min(2, len(factored_slots)))
                cands = tuple(dict.fromkeys([backup_sid] + extra))
                pref = extra[0] if extra else backup_sid
                esc_lead = rng.choice((1, 2))
                dl = max(crit_dls[i], i + esc_lead + 1)
                dl = min(dl, horizon - 1)
                if dl - esc_lead < i + 1:
                    esc_lead = max(1, dl - i - 1)
                self._tasks[f"t{i}"] = TaskSpec(
                    task_id=f"t{i}",
                    is_critical=True,
                    deadline=dl,
                    reward=3.2,
                    miss_penalty=7.0,
                    escalation_cost=2.0,
                    escalation_lead_time=esc_lead,
                    candidate_slots=cands,
                    preferred_slot=pref,
                    preferred_bonus=2.2,
                    backup_reward=1.6,
                )
            else:
                k = min(2, len(factored_slots))
                picked = rng.sample(factored_slots, k=k)
                if rng.random() < 0.35:
                    picked.append(rng.choice(backup_slots))
                cands = tuple(dict.fromkeys(picked))
                pref = cands[0]
                dl = rng.randint(3, horizon - 1)
                self._tasks[f"t{i}"] = TaskSpec(
                    task_id=f"t{i}",
                    is_critical=False,
                    deadline=dl,
                    reward=1.8,
                    miss_penalty=0.0,
                    escalation_cost=0.0,
                    escalation_lead_time=0,
                    candidate_slots=cands,
                    preferred_slot=pref,
                    preferred_bonus=1.0,
                    backup_reward=1.1,
                )

        # Pre-sample exogenous contention arrival steps.
        for t in range(1, horizon + 1):
            taken: set[str] = set()
            for sid in slot_ids:
                if rng.random() < p_cont:
                    taken.add(sid)
            if taken:
                self._contention_schedule[t] = taken

        # Pre-sample exogenous mid-horizon invalidation steps for each factor.
        for fid in factor_ids:
            if rng.random() < p_inval:
                inv_step = rng.randint(2, max(2, horizon - 2))
                self._invalidation_schedule.setdefault(inv_step, set()).add(fid)

    def reset(self) -> BeliefObs:
        self._step = 0
        self._completed: set[str] = set()
        self._escalated: set[str] = set()
        self._failed: set[str] = set()
        self._slot_status: dict[str, str] = {sid: "free" for sid in self._slots}
        self._hold_expiry: dict[str, int] = {}
        self._known_factors: dict[str, int] = {}
        self._pending_asks: dict[str, dict[str, Any]] = {}
        self._asked_queries: set[str] = set()
        self._invalidated: set[str] = set()
        self._live_factors: dict[str, int] = dict(self._true_factors)

        self._task_reward = 0.0
        self._hold_cost = 0.0
        self._ask_cost = 0.0
        self._escalation_cost = 0.0
        self._miss_penalty = 0.0
        self._holds_acquired = 0
        self._asks_sent = 0
        self._escalations = 0
        self._invalid_commits = 0
        self._invalidated_rollbacks = 0
        return self.observe()

    def _utility(self) -> float:
        return (
            self._task_reward
            - self._hold_cost
            - self._ask_cost
            - self._escalation_cost
            - self._miss_penalty
        )

    def done(self) -> bool:
        if self._step >= self.horizon:
            return True
        all_done = len(self._completed) + len(self._escalated) + len(self._failed)
        return all_done >= len(self._tasks)

    def observe(self) -> BeliefObs:
        return BeliefObs(
            step=self._step,
            horizon=self.horizon,
            scale_tag=self.scale,
            tasks=self._tasks,
            slots=self._slots,
            queries=self._queries,
            completed_tasks=frozenset(self._completed),
            escalated_tasks=frozenset(self._escalated),
            failed_tasks=frozenset(self._failed),
            slot_status=dict(self._slot_status),
            hold_expiry=dict(self._hold_expiry),
            max_holds=self.max_holds,
            max_pending_asks=self.max_pending_asks,
            known_factors=dict(self._known_factors),
            pending_asks={k: dict(v) for k, v in self._pending_asks.items()},
            asked_queries=frozenset(self._asked_queries),
            invalidated_factors=frozenset(self._invalidated),
        )

    def step(self, action: Action) -> tuple[BeliefObs, float, bool, list[StepEvent]]:
        if self.done():
            return self.observe(), 0.0, True, []

        u_before = self._utility()
        t = self._step
        events: list[StepEvent] = []
        active_ids = (
            set(self._tasks)
            - self._completed
            - self._escalated
            - self._failed
        )

        # 1. Execute agent action.
        kind = action.kind
        if kind == ActionKind.HOLD and action.slot_id in self._slots:
            sid = action.slot_id
            held_now = sum(1 for v in self._slot_status.values() if v == "held")
            if self._slot_status[sid] == "free" and held_now < self.max_holds:
                slot = self._slots[sid]
                self._slot_status[sid] = "held"
                self._hold_expiry[sid] = t + slot.hold_ttl
                self._hold_cost += slot.hold_cost
                self._holds_acquired += 1
                events.append(StepEvent(t, "hold_acquired", {"slot_id": sid, "factor_id": slot.factor_id}))
        elif kind == ActionKind.RELEASE and action.slot_id in self._slots:
            sid = action.slot_id
            if self._slot_status[sid] == "held":
                self._slot_status[sid] = "free"
                self._hold_expiry.pop(sid, None)
                events.append(StepEvent(t, "hold_released", {"slot_id": sid, "reason": "voluntary"}))
        elif kind == ActionKind.ASK and action.query_id in self._queries:
            qid = action.query_id
            q = self._queries[qid]
            if (
                qid not in self._asked_queries
                and len(self._pending_asks) < self.max_pending_asks
                and t + q.delay < self.horizon
            ):
                self._asked_queries.add(qid)
                self._pending_asks[qid] = {
                    "resolve_at": t + q.delay,
                    "timeout_at": t + q.delay + 1,
                    "factor_id": q.factor_id,
                }
                self._ask_cost += q.ask_cost
                self._asks_sent += 1
                events.append(StepEvent(t, "ask_sent", {"query_id": qid, "factor_id": q.factor_id}))
        elif kind == ActionKind.EXECUTE and action.task_id in active_ids and action.slot_id in self._slots:
            tid = action.task_id
            sid = action.slot_id
            task = self._tasks[tid]
            slot = self._slots[sid]
            unavail = self._slot_status[sid] in ("taken", "used")
            fact_ok = (
                slot.factor_id is None
                or (
                    self._known_factors.get(slot.factor_id) == 1
                    and self._live_factors.get(slot.factor_id, 0) == 1
                    and slot.factor_id not in self._invalidated
                )
            )
            if unavail or not fact_ok or sid not in task.candidate_slots:
                self._invalid_commits += 1
                self._failed.add(tid)
                self._miss_penalty += task.miss_penalty
                events.append(StepEvent(t, "invalid_commit", {"task_id": tid, "slot_id": sid}))
            else:
                self._completed.add(tid)
                self._slot_status[sid] = "used"
                self._hold_expiry.pop(sid, None)
                if slot.factor_id is None:
                    gained = task.backup_reward
                else:
                    bonus = task.preferred_bonus if task.preferred_slot == sid else 0.0
                    gained = task.reward + bonus
                self._task_reward += gained
                events.append(StepEvent(t, "task_completed", {"task_id": tid, "slot_id": sid}))
        elif kind == ActionKind.ESCALATE and action.task_id in active_ids:
            tid = action.task_id
            task = self._tasks[tid]
            if task.is_critical and t + task.escalation_lead_time <= task.deadline:
                self._escalated.add(tid)
                self._escalation_cost += task.escalation_cost
                self._escalations += 1
                events.append(StepEvent(t, "task_escalated", {"task_id": tid}))

        # 2. Exogenous transitions t -> t + 1.
        self._step = t + 1
        cur = self._step

        # 2a. Fact invalidations (also roll back held slots backed by invalidated factor).
        for fid in sorted(self._invalidation_schedule.get(cur, ())):
            self._known_factors.pop(fid, None)
            self._invalidated.add(fid)
            self._live_factors[fid] = 0
            events.append(StepEvent(cur, "fact_invalidated", {"factor_id": fid}))
            for sid, slot in self._slots.items():
                if slot.factor_id == fid and self._slot_status[sid] == "held":
                    self._slot_status[sid] = "free"
                    self._hold_expiry.pop(sid, None)
                    self._invalidated_rollbacks += 1
                    events.append(
                        StepEvent(
                            cur,
                            "hold_released",
                            {"slot_id": sid, "reason": "fact_invalidated", "factor_id": fid},
                        )
                    )

        # 2b. Hold TTL expiry.
        for sid in sorted(self._hold_expiry):
            if self._hold_expiry[sid] <= cur:
                self._hold_expiry.pop(sid, None)
                if self._slot_status[sid] == "held":
                    self._slot_status[sid] = "free"
                    events.append(StepEvent(cur, "hold_expired", {"slot_id": sid}))

        # 2c. Resolve pending asks.
        for qid in sorted(list(self._pending_asks)):
            info = self._pending_asks[qid]
            fid = str(info["factor_id"])
            replied = bool(self._reply_outcomes.get(qid, False))
            if replied and cur >= int(info["resolve_at"]):
                self._pending_asks.pop(qid, None)
                if fid not in self._invalidated:
                    val = int(self._live_factors.get(fid, 0))
                    self._known_factors[fid] = val
                    events.append(
                        StepEvent(
                            cur,
                            "reply_received",
                            {"query_id": qid, "factor_id": fid, "value": val},
                        )
                    )
            elif (not replied) and cur >= int(info["timeout_at"]):
                self._pending_asks.pop(qid, None)
                events.append(
                    StepEvent(cur, "reply_timeout", {"query_id": qid, "factor_id": fid})
                )

        # 2d. External contention takes free unheld slots.
        for sid in sorted(self._contention_schedule.get(cur, ())):
            if self._slot_status.get(sid) == "free":
                self._slot_status[sid] = "taken"
                events.append(StepEvent(cur, "external_slot_taken", {"slot_id": sid}))

        # 2e. Deadline failures.
        for tid, task in self._tasks.items():
            if tid in self._completed or tid in self._escalated or tid in self._failed:
                continue
            if cur > task.deadline:
                self._failed.add(tid)
                self._miss_penalty += task.miss_penalty
                if task.is_critical:
                    events.append(StepEvent(cur, "critical_missed", {"task_id": tid}))

        reward = self._utility() - u_before
        return self.observe(), float(reward), self.done(), events

    def summary(self) -> EpisodeSummary:
        crit_total = sum(1 for t in self._tasks.values() if t.is_critical)
        crit_surv = sum(
            1
            for tid, t in self._tasks.items()
            if t.is_critical and (tid in self._completed or tid in self._escalated)
        )
        crit_miss = sum(
            1
            for tid, t in self._tasks.items()
            if t.is_critical and tid in self._failed
        )
        ord_total = sum(1 for t in self._tasks.values() if not t.is_critical)
        ord_done = sum(
            1
            for tid, t in self._tasks.items()
            if (not t.is_critical) and tid in self._completed
        )
        return EpisodeSummary(
            seed=self.seed,
            scale=self.scale,
            regime=self.regime,
            net_utility=float(self._utility()),
            task_reward=float(self._task_reward),
            hold_cost=float(self._hold_cost),
            ask_cost=float(self._ask_cost),
            escalation_cost=float(self._escalation_cost),
            miss_penalty=float(self._miss_penalty),
            critical_total=crit_total,
            critical_survived=crit_surv,
            critical_missed=crit_miss,
            ordinary_completed=ord_done,
            ordinary_total=ord_total,
            holds_acquired=self._holds_acquired,
            asks_sent=self._asks_sent,
            escalations=self._escalations,
            invalid_commits=self._invalid_commits,
            invalidated_rollbacks=self._invalidated_rollbacks,
        )


def simulate_action_belief(
    obs: BeliefObs,
    action: Action,
    *,
    contention_prob: float,
    reply_prob: float,
    factor_prior: float,
    invalidation_prob: float,
) -> list[tuple[float, BeliefObs, float]]:
    """Compact stochastic belief-space 1-step transition for lookahead planners."""
    base = obs.clone()
    t = base.step
    reward = 0.0

    held_slot_id: str | None = None
    if action.kind == ActionKind.HOLD and action.slot_id is not None:
        slot = base.slots[action.slot_id]
        base.slot_status[action.slot_id] = "held"
        base.hold_expiry[action.slot_id] = t + slot.hold_ttl
        reward -= slot.hold_cost
        held_slot_id = action.slot_id
    elif action.kind == ActionKind.RELEASE and action.slot_id is not None:
        base.slot_status[action.slot_id] = "free"
        base.hold_expiry.pop(action.slot_id, None)
    elif action.kind == ActionKind.ASK and action.query_id is not None:
        q = base.queries[action.query_id]
        base.asked_queries = base.asked_queries | {action.query_id}
        base.pending_asks[action.query_id] = {
            "resolve_at": t + q.delay,
            "timeout_at": t + q.delay + 1,
            "factor_id": q.factor_id,
        }
        reward -= q.ask_cost
    elif action.kind == ActionKind.EXECUTE and action.task_id and action.slot_id:
        task = base.tasks[action.task_id]
        slot = base.slots[action.slot_id]
        base.completed_tasks = base.completed_tasks | {action.task_id}
        base.slot_status[action.slot_id] = "used"
        base.hold_expiry.pop(action.slot_id, None)
        if slot.factor_id is None:
            reward += task.backup_reward
        else:
            bonus = task.preferred_bonus if task.preferred_slot == action.slot_id else 0.0
            reward += task.reward + bonus
    elif action.kind == ActionKind.ESCALATE and action.task_id:
        task = base.tasks[action.task_id]
        base.escalated_tasks = base.escalated_tasks | {action.task_id}
        reward -= task.escalation_cost

    base.step = t + 1
    cur = base.step
    for sid in list(base.hold_expiry):
        if base.hold_expiry[sid] <= cur:
            base.hold_expiry.pop(sid, None)
            if base.slot_status.get(sid) == "held":
                base.slot_status[sid] = "free"

    for task in base.active_tasks():
        if cur > task.deadline:
            base.failed_tasks = base.failed_tasks | {task.task_id}
            reward -= task.miss_penalty

    if action.kind == ActionKind.HOLD and held_slot_id is not None:
        slot = base.slots[held_slot_id]
        if slot.factor_id is not None and invalidation_prob > 1e-6:
            p_inv = min(0.95, max(0.0, float(invalidation_prob)))
            inv_obs = base.clone()
            inv_obs.known_factors.pop(slot.factor_id, None)
            inv_obs.invalidated_factors = inv_obs.invalidated_factors | {slot.factor_id}
            if inv_obs.slot_status.get(held_slot_id) == "held":
                inv_obs.slot_status[held_slot_id] = "free"
                inv_obs.hold_expiry.pop(held_slot_id, None)
            return [
                (1.0 - p_inv, base, reward),
                (p_inv, inv_obs, reward),
            ]

    resolving = [
        (qid, info)
        for qid, info in sorted(base.pending_asks.items())
        if cur >= int(info["resolve_at"])
    ]
    if resolving:
        qid, info = resolving[0]
        fid = str(info["factor_id"])
        p_r = min(1.0, max(0.0, float(reply_prob)))
        p_f = min(1.0, max(0.0, float(factor_prior)))

        o_yes = base.clone()
        o_yes.pending_asks.pop(qid, None)
        o_yes.known_factors[fid] = 1

        o_no = base.clone()
        o_no.pending_asks.pop(qid, None)
        o_no.known_factors[fid] = 0

        o_miss = base.clone()
        o_miss.pending_asks.pop(qid, None)

        branches = [
            (p_r * p_f, o_yes, reward),
            (p_r * (1.0 - p_f), o_no, reward),
            (1.0 - p_r, o_miss, reward),
        ]
        return [(p, o, r) for p, o, r in branches if p > 1e-6]

    if contention_prob > 1e-6 and action.kind in (ActionKind.WAIT, ActionKind.ASK, ActionKind.RELEASE):
        free_active = [
            sid
            for task in base.active_tasks()
            if base.step <= task.deadline
            for sid in task.candidate_slots
            if base.slot_status.get(sid) == "free"
        ]
        if free_active:
            target_sid = free_active[0]
            p_c = min(0.95, max(0.0, float(contention_prob)))
            o_taken = base.clone()
            o_taken.slot_status[target_sid] = "taken"
            return [
                (1.0 - p_c, base, reward),
                (p_c, o_taken, reward),
            ]

    return [(1.0, base, reward)]


def extract_features(
    obs: BeliefObs,
    legal_actions: list[Action],
    posterior_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``(obs, legal_actions, posterior_vec)`` into fixed-size float32 arrays."""
    post = UNIFORM_POSTERIOR if posterior_vec is None else np.asarray(posterior_vec, dtype=np.float32)
    h = float(max(1, obs.horizon))
    n_t = float(max(1, len(obs.tasks)))
    n_s = float(max(1, len(obs.slots)))
    n_f = float(max(1, len({s.factor_id for s in obs.slots.values() if s.factor_id is not None})))

    active = obs.active_tasks()
    active_crit = [t for t in active if t.is_critical]
    active_ord = [t for t in active if not t.is_critical]

    crit_total = float(max(1, sum(1 for t in obs.tasks.values() if t.is_critical)))
    ord_total = float(max(1, sum(1 for t in obs.tasks.values() if not t.is_critical)))

    edf_m = float(min_edf_margin(obs)) / h
    crit_unprotected = 0.0
    for t in active_crit:
        has_held_safe = any(
            obs.slot_status.get(sid) == "held" and obs.slots[sid].factor_id is None
            for sid in t.candidate_slots
        )
        if not has_held_safe:
            crit_unprotected += 1.0

    held_cnt = sum(1 for v in obs.slot_status.values() if v == "held")
    free_cnt = sum(1 for v in obs.slot_status.values() if v == "free")
    taken_cnt = sum(1 for v in obs.slot_status.values() if v == "taken")
    known_yes = sum(1 for v in obs.known_factors.values() if v == 1)
    known_no = sum(1 for v in obs.known_factors.values() if v == 0)

    state_feat = np.array(
        [
            obs.step / h,
            (obs.horizon - obs.step) / h,
            len(active_crit) / crit_total,
            len(active_ord) / ord_total,
            edf_m,
            crit_unprotected / crit_total,
            held_cnt / float(max(1, obs.max_holds)),
            free_cnt / n_s,
            taken_cnt / n_s,
            len(obs.pending_asks) / float(max(1, obs.max_pending_asks)),
            known_yes / n_f,
            known_no / n_f,
            len(obs.invalidated_factors) / n_f,
            1.0 if obs.scale_tag == "S" else 0.0,
            1.0 if obs.scale_tag == "M" else 0.0,
            1.0 if obs.scale_tag == "L" else 0.0,
            post[0],
            post[1],
            post[2],
            post[3],
            post[4],
            post[5],
            post[6],
            post[7],
        ],
        dtype=np.float32,
    )

    slot_active_tasks: dict[str, int] = {}
    slot_crit_tasks: dict[str, int] = {}
    factor_active_tasks: dict[str, int] = {}
    for task in active:
        for sid in task.candidate_slots:
            slot_active_tasks[sid] = slot_active_tasks.get(sid, 0) + 1
            if task.is_critical:
                slot_crit_tasks[sid] = slot_crit_tasks.get(sid, 0) + 1
            fid = obs.slots[sid].factor_id
            if fid is not None:
                factor_active_tasks[fid] = factor_active_tasks.get(fid, 0) + 1

    shield_mask = safe_action_mask(obs, legal_actions, mode="edf")
    n_act = len(legal_actions)
    act_feats = np.zeros((n_act, ACTION_DIM), dtype=np.float32)

    for i, action in enumerate(legal_actions):
        row = act_feats[i]
        row[_ACTION_INDEX[action.kind]] = 1.0  # 0..5

        if action.task_id is not None:
            task = obs.tasks[action.task_id]
            row[6] = 1.0 if task.is_critical else 0.0
            row[7] = (task.deadline - obs.step) / h
            if action.slot_id is not None and obs.slots[action.slot_id].factor_id is None:
                row[8] = task.backup_reward / 4.0
                row[12] = 0.0
            else:
                row[8] = task.reward / 4.0
                if action.slot_id is not None and task.preferred_slot == action.slot_id:
                    row[12] = task.preferred_bonus / 2.5
            row[9] = task.miss_penalty / 7.0
            row[10] = task.escalation_cost / 2.5
            row[11] = 1.0 if obs.can_escalate(task.task_id) else 0.0

        if action.slot_id is not None:
            slot = obs.slots[action.slot_id]
            st = obs.slot_status[action.slot_id]
            row[13] = 1.0 if st == "held" else 0.0
            row[14] = 1.0 if st == "free" else 0.0
            row[15] = (
                max(0, obs.hold_expiry.get(action.slot_id, obs.step) - obs.step) / 4.0
                if st == "held"
                else 0.0
            )
            row[16] = slot.hold_cost / 0.25
            row[17] = 1.0 if slot.factor_id is None else 0.0
            row[18] = (
                1.0
                if (slot.factor_id is not None and obs.known_factors.get(slot.factor_id) == 1)
                else 0.0
            )
            row[19] = float(slot_active_tasks.get(action.slot_id, 0)) / n_t
            row[20] = float(slot_crit_tasks.get(action.slot_id, 0)) / crit_total

        if action.query_id is not None:
            q = obs.queries[action.query_id]
            row[21] = q.delay / 3.0
            row[22] = float(factor_active_tasks.get(q.factor_id, 0)) / n_t

        row[23] = 1.0 if shield_mask[i] else 0.0

    return state_feat, act_feats


def sample_belief_step(
    obs: BeliefObs,
    action: Action,
    *,
    contention_prob: float,
    reply_prob: float,
    factor_prior: float,
    invalidation_prob: float,
    rng: random.Random,
) -> tuple[BeliefObs, float, bool]:
    """Full-state stochastic belief-space 1-step transition for MCTS/rollouts.

    Strictly belief-only: uses ONLY the supplied estimated dynamics rates.
    Applies independent contention across EVERY unheld free slot, per-step
    factor invalidation hazard (with hold rollback), ask resolution/timeout,
    hold TTL expiry, and deadline penalties.
    """
    nxt = obs.clone()
    t = nxt.step
    reward = 0.0

    # 1. Agent action.
    kind = action.kind
    if kind == ActionKind.HOLD and action.slot_id in nxt.slots:
        sid = action.slot_id
        if nxt.slot_status.get(sid) == "free" and nxt.held_count() < nxt.max_holds:
            slot = nxt.slots[sid]
            nxt.slot_status[sid] = "held"
            nxt.hold_expiry[sid] = t + slot.hold_ttl
            reward -= slot.hold_cost
    elif kind == ActionKind.RELEASE and action.slot_id in nxt.slots:
        sid = action.slot_id
        if nxt.slot_status.get(sid) == "held":
            nxt.slot_status[sid] = "free"
            nxt.hold_expiry.pop(sid, None)
    elif kind == ActionKind.ASK and action.query_id in nxt.queries:
        qid = action.query_id
        q = nxt.queries[qid]
        if (
            qid not in nxt.asked_queries
            and len(nxt.pending_asks) < nxt.max_pending_asks
            and t + q.delay < nxt.horizon
        ):
            nxt.asked_queries = nxt.asked_queries | {qid}
            nxt.pending_asks[qid] = {
                "resolve_at": t + q.delay,
                "timeout_at": t + q.delay + 1,
                "factor_id": q.factor_id,
            }
            reward -= q.ask_cost
    elif kind == ActionKind.EXECUTE and action.task_id and action.slot_id:
        tid, sid = action.task_id, action.slot_id
        task = nxt.tasks.get(tid)
        slot = nxt.slots.get(sid)
        if (
            task is not None
            and slot is not None
            and tid not in nxt.completed_tasks
            and tid not in nxt.escalated_tasks
            and tid not in nxt.failed_tasks
        ):
            unavail = nxt.slot_status.get(sid) in ("taken", "used")
            fact_ok = nxt.is_slot_certified_usable(sid)
            if unavail or not fact_ok or sid not in task.candidate_slots:
                nxt.failed_tasks = nxt.failed_tasks | {tid}
                reward -= task.miss_penalty
            else:
                nxt.completed_tasks = nxt.completed_tasks | {tid}
                nxt.slot_status[sid] = "used"
                nxt.hold_expiry.pop(sid, None)
                if slot.factor_id is None:
                    reward += task.backup_reward
                else:
                    bonus = task.preferred_bonus if task.preferred_slot == sid else 0.0
                    reward += task.reward + bonus
    elif kind == ActionKind.ESCALATE and action.task_id:
        tid = action.task_id
        task = nxt.tasks.get(tid)
        if task is not None and nxt.can_escalate(tid):
            nxt.escalated_tasks = nxt.escalated_tasks | {tid}
            reward -= task.escalation_cost

    # 2. Exogenous transitions t -> t + 1.
    nxt.step = t + 1
    cur = nxt.step

    # 2a. Per-step invalidation hazard across non-invalidated factors.
    inv_clamped = min(0.95, max(0.0, float(invalidation_prob)))
    if inv_clamped > 1e-6 and 2 <= cur <= max(2, nxt.horizon - 2):
        n_inv_steps = max(1.0, float(nxt.horizon - 3))
        p_step_inv = 1.0 - (1.0 - inv_clamped) ** (1.0 / n_inv_steps)
        factor_ids = sorted({s.factor_id for s in nxt.slots.values() if s.factor_id is not None})
        for fid in factor_ids:
            if fid in nxt.invalidated_factors:
                continue
            if rng.random() < p_step_inv:
                nxt.known_factors.pop(fid, None)
                nxt.invalidated_factors = nxt.invalidated_factors | {fid}
                for sid, slot in nxt.slots.items():
                    if slot.factor_id == fid and nxt.slot_status.get(sid) == "held":
                        nxt.slot_status[sid] = "free"
                        nxt.hold_expiry.pop(sid, None)

    # 2b. Hold TTL expiry.
    for sid in list(nxt.hold_expiry):
        if nxt.hold_expiry[sid] <= cur:
            nxt.hold_expiry.pop(sid, None)
            if nxt.slot_status.get(sid) == "held":
                nxt.slot_status[sid] = "free"

    # 2c. Resolve pending asks.
    p_r = min(1.0, max(0.0, float(reply_prob)))
    p_f = min(1.0, max(0.0, float(factor_prior)))
    for qid in sorted(list(nxt.pending_asks)):
        info = nxt.pending_asks[qid]
        fid = str(info["factor_id"])
        if cur >= int(info["resolve_at"]):
            if rng.random() < p_r:
                nxt.pending_asks.pop(qid, None)
                if fid not in nxt.invalidated_factors:
                    nxt.known_factors[fid] = 1 if rng.random() < p_f else 0
            elif cur >= int(info["timeout_at"]):
                nxt.pending_asks.pop(qid, None)

    # 2d. Independent external contention on EVERY unheld free slot.
    p_c = min(0.95, max(0.0, float(contention_prob)))
    if p_c > 1e-6:
        for sid, st in nxt.slot_status.items():
            if st == "free" and rng.random() < p_c:
                nxt.slot_status[sid] = "taken"

    # 2e. Deadline failures.
    for tid, task in nxt.tasks.items():
        if tid in nxt.completed_tasks or tid in nxt.escalated_tasks or tid in nxt.failed_tasks:
            continue
        if cur > task.deadline:
            nxt.failed_tasks = nxt.failed_tasks | {tid}
            reward -= task.miss_penalty

    done = (
        cur >= nxt.horizon
        or (len(nxt.completed_tasks) + len(nxt.escalated_tasks) + len(nxt.failed_tasks))
        >= len(nxt.tasks)
    )
    return nxt, float(reward), done


def get_hidden_params_for_eval(regime: str) -> dict[str, float]:
    """Read-only helper for scoring estimator MAE in evaluation scripts."""
    return dict(_ALL_REGIME_PARAMS[regime])
