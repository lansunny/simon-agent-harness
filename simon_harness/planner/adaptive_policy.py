"""Unified adaptive decision engine for Simon Agent Harness.

Unifies the four core research components directly into ``simon_harness``:
1. Exact conjugate Beta-Binomial BOCPD (``bocpd.py``).
2. Exact multi-task unit-action-capacity EDF safety shield.
3. Optional lazy-loaded trained Actor-Critic policy checkpoint from
   ``research/checkpoints/`` (zero top-level ``torch``/``numpy`` imports).
4. Metacognitive selective CRN (Common Random Numbers) belief-space PUCT.

Adapters connect this single engine to BOTH:
- :class:`simon_harness.session.store.SessionManager` (real multi-session
  durable runtime decisions), and
- :class:`simon_harness.env.dynamic_world.DynamicWorld` (benchmark episodes
  via :class:`AdaptivePolicyAgent`).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..env.dynamic_world import Action, ActionKind, BeliefState
from .bocpd import BOCPDDynamicsEstimator


STATE_DIM = 24
ACTION_DIM = 24

_ACTION_ORDER = (
    ActionKind.HOLD,
    ActionKind.RELEASE,
    ActionKind.ASK,
    ActionKind.EXECUTE,
    ActionKind.WAIT,
    ActionKind.ESCALATE,
)
_ACTION_INDEX = {kind: idx for idx, kind in enumerate(_ACTION_ORDER)}

_UNIFORM_POSTERIOR = [0.5, 0.29, 0.5, 0.29, 0.5, 0.29, 0.5, 0.29]


def default_checkpoint_path() -> Path | None:
    """Return the default trained research checkpoint path if it exists."""
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "research" / "checkpoints" / "iter4_mlp_exit_r2_s101.pt"
    return candidate if candidate.is_file() else None


# ----------------------------------------------------------------------
# Decision State dataclasses
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class DecisionSlot:
    slot_id: str
    hold_cost: float = 0.22
    hold_ttl: int = 4
    factor_id: str | None = None
    is_shared: bool = True


@dataclass(frozen=True)
class DecisionTask:
    task_id: str
    is_critical: bool
    deadline: int
    reward: float = 3.2
    miss_penalty: float = 7.0
    escalation_cost: float = 2.0
    escalation_lead_time: int = 1
    candidate_slots: tuple[str, ...] = ()
    preferred_slot: str | None = None
    preferred_bonus: float = 2.2
    backup_reward: float = 1.6


@dataclass(frozen=True)
class DecisionQuery:
    query_id: str
    factor_id: str
    delay: int = 1
    ask_cost: float = 0.06


DecisionAction = Action


@dataclass
class DecisionState:
    """Strictly observable multi-task decision snapshot (no ground truth)."""

    step: int
    horizon: int
    scale_tag: str
    tasks: dict[str, DecisionTask]
    slots: dict[str, DecisionSlot]
    queries: dict[str, DecisionQuery]
    completed_tasks: frozenset[str] = field(default_factory=frozenset)
    escalated_tasks: frozenset[str] = field(default_factory=frozenset)
    failed_tasks: frozenset[str] = field(default_factory=frozenset)
    slot_status: dict[str, str] = field(default_factory=dict)
    hold_expiry: dict[str, int] = field(default_factory=dict)
    max_holds: int = 2
    max_pending_asks: int = 2
    known_factors: dict[str, int] = field(default_factory=dict)
    pending_asks: dict[str, dict[str, Any]] = field(default_factory=dict)
    asked_queries: frozenset[str] = field(default_factory=frozenset)
    invalidated_factors: frozenset[str] = field(default_factory=frozenset)

    def clone(self) -> "DecisionState":
        return DecisionState(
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

    def active_tasks(self) -> list[DecisionTask]:
        done = self.completed_tasks | self.escalated_tasks | self.failed_tasks
        return [t for tid, t in self.tasks.items() if tid not in done]

    def active_critical_tasks(self) -> list[DecisionTask]:
        return [t for t in self.active_tasks() if t.is_critical]

    def held_count(self) -> int:
        return sum(1 for st in self.slot_status.values() if st == "held")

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
        slot = self.slots.get(slot_id)
        if slot is None:
            return False
        if slot.factor_id is None:
            return True
        if slot.factor_id in self.invalidated_factors:
            return False
        return self.known_factors.get(slot.factor_id) == 1

    def legal_actions(self) -> list[DecisionAction]:
        actions: list[DecisionAction] = []
        active = self.active_tasks()

        # 1. EXECUTE on certified free/held slots within deadline.
        for task in active:
            if self.step > task.deadline:
                continue
            for sid in task.candidate_slots:
                st = self.slot_status.get(sid)
                if st in ("free", "held") and self.is_slot_certified_usable(sid):
                    actions.append(
                        Action(
                            ActionKind.EXECUTE,
                            task_id=task.task_id,
                            slot_id=sid,
                        )
                    )

        # 2. HOLD free slots referenced by active tasks (within quota).
        if self.held_count() < self.max_holds:
            needed: set[str] = set()
            for task in active:
                if self.step < task.deadline:
                    for sid in task.candidate_slots:
                        slot = self.slots.get(sid)
                        if (
                            slot is not None
                            and self.slot_status.get(sid) == "free"
                            and slot.factor_id not in self.invalidated_factors
                            and self.known_factors.get(slot.factor_id, 1) != 0
                        ):
                            needed.add(sid)
            for sid in sorted(needed):
                actions.append(Action(ActionKind.HOLD, slot_id=sid))

        # 3. RELEASE currently held slots.
        for sid in sorted(self.slot_status):
            if self.slot_status[sid] == "held":
                actions.append(Action(ActionKind.RELEASE, slot_id=sid))

        # 4. ASK unasked queries for unknown non-invalidated active factors.
        if len(self.pending_asks) < self.max_pending_asks:
            active_factors: set[str] = set()
            for task in active:
                if self.step < task.deadline:
                    for sid in task.candidate_slots:
                        slot = self.slots.get(sid)
                        if slot is None:
                            continue
                        fid = slot.factor_id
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

        # 5. ESCALATE active critical tasks when lead time allows.
        for task in active:
            if task.is_critical and self.can_escalate(task.task_id):
                actions.append(
                    Action(ActionKind.ESCALATE, task_id=task.task_id)
                )

        # 6. WAIT is always legal.
        actions.append(Action(ActionKind.WAIT))
        return actions


@dataclass(frozen=True)
class PolicyDecision:
    """Structured audit record of one unified policy decision."""

    action: DecisionAction
    action_kind: str
    task_id: str | None
    slot_id: str | None
    query_id: str | None
    policy_backend: str
    neural_loaded: bool
    checkpoint: str | None
    edf_margin: int
    edf_safe: bool
    bocpd_estimates: dict[str, float]
    epistemic_uncertainty: float
    drift_events: int
    search_triggered: bool
    neural_confidence: float | None
    action_scores: dict[str, float]
    reason: str = ""
    escalation_recommended: bool = False
    recommended_query: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action_kind,
            "task_id": self.task_id,
            "slot_id": self.slot_id,
            "query_id": self.query_id,
            "policy_backend": self.policy_backend,
            "neural_loaded": bool(self.neural_loaded),
            "checkpoint": self.checkpoint,
            "edf_margin": int(self.edf_margin),
            "edf_safe": bool(self.edf_safe),
            "bocpd_estimates": {
                k: round(float(v), 4) for k, v in self.bocpd_estimates.items()
            },
            "epistemic_uncertainty": round(float(self.epistemic_uncertainty), 4),
            "drift_events": int(self.drift_events),
            "search_triggered": bool(self.search_triggered),
            "neural_confidence": (
                None
                if self.neural_confidence is None
                else round(float(self.neural_confidence), 4)
            ),
            "action_scores": {
                k: round(float(v), 4) for k, v in self.action_scores.items()
            },
            "reason": self.reason,
            "escalation_recommended": bool(self.escalation_recommended),
            "recommended_query": self.recommended_query,
        }


# ----------------------------------------------------------------------
# Exact multi-task unit-action-capacity EDF safety shield
# ----------------------------------------------------------------------
def min_edf_margin(state: DecisionState) -> int:
    """Best achievable min_i (rescue_dl[i] - (step + i)) over active critical tasks.

    Only unfactored unexpired held slots (``factor_id is None``) count as
    invalidation-proof backups.
    """
    active_crit = state.active_critical_tasks()
    if not active_crit:
        return state.horizon
    for tid, task in state.tasks.items():
        if task.is_critical and tid in state.failed_tasks:
            return -state.horizon

    step = state.step
    options: list[tuple[int, list[tuple[str, int]]]] = []
    for task in active_crit:
        esc_dl = task.deadline - task.escalation_lead_time
        safe_held = [
            (sid, min(task.deadline, state.hold_expiry[sid] - 1))
            for sid in task.candidate_slots
            if sid in state.slots
            and state.slots[sid].factor_id is None
            and state.slot_status.get(sid) == "held"
            and state.hold_expiry.get(sid, -1) > step
        ]
        options.append((esc_dl, safe_held))

    best_margin = -state.horizon
    chosen: list[int] = [0] * len(options)

    def dfs(idx: int, used: set[str]) -> None:
        nonlocal best_margin
        if idx == len(options):
            ordered = sorted(chosen)
            margin = min(d - (step + i) for i, d in enumerate(ordered))
            if margin > best_margin:
                best_margin = margin
            return
        esc_dl, safe_held = options[idx]
        chosen[idx] = esc_dl
        dfs(idx + 1, used)
        for sid, hdl in safe_held:
            if sid in used or hdl <= esc_dl:
                continue
            used.add(sid)
            chosen[idx] = hdl
            dfs(idx + 1, used)
            used.remove(sid)

    dfs(0, set())
    return best_margin


def worst_case_survivable_edf(state: DecisionState) -> bool:
    """Return True iff every active critical task has an unconditional EDF rescue."""
    for tid, task in state.tasks.items():
        if task.is_critical and tid in state.failed_tasks:
            return False
    return min_edf_margin(state) >= 0


def _advance_deterministic_for_shield(
    state: DecisionState, action: DecisionAction
) -> DecisionState:
    nxt = state.clone()
    t = nxt.step
    if action.kind == ActionKind.HOLD and action.slot_id in nxt.slots:
        slot = nxt.slots[action.slot_id]
        nxt.slot_status[action.slot_id] = "held"
        nxt.hold_expiry[action.slot_id] = t + slot.hold_ttl
    elif action.kind == ActionKind.RELEASE and action.slot_id in nxt.slots:
        nxt.slot_status[action.slot_id] = "free"
        nxt.hold_expiry.pop(action.slot_id, None)
    elif (
        action.kind == ActionKind.EXECUTE
        and action.task_id
        and action.slot_id
    ):
        nxt.completed_tasks = nxt.completed_tasks | {action.task_id}
        nxt.slot_status[action.slot_id] = "used"
        nxt.hold_expiry.pop(action.slot_id, None)
    elif action.kind == ActionKind.ESCALATE and action.task_id:
        nxt.escalated_tasks = nxt.escalated_tasks | {action.task_id}
    nxt.step = t + 1
    for sid in list(nxt.hold_expiry):
        if nxt.hold_expiry[sid] <= nxt.step:
            nxt.hold_expiry.pop(sid, None)
            if nxt.slot_status.get(sid) == "held":
                nxt.slot_status[sid] = "free"
    for task in nxt.active_critical_tasks():
        if nxt.step > task.deadline:
            nxt.failed_tasks = nxt.failed_tasks | {task.task_id}
    return nxt


def safe_action_mask(
    state: DecisionState,
    legal_actions: list[DecisionAction],
    *,
    mode: str = "edf",
) -> list[bool]:
    """Return boolean mask of actions preserving unconditional critical survival."""
    if mode == "none":
        return [True] * len(legal_actions)
    mask: list[bool] = []
    for action in legal_actions:
        nxt = _advance_deterministic_for_shield(state, action)
        mask.append(worst_case_survivable_edf(nxt))
    if any(mask):
        return mask

    fallback = [
        (
            a.kind == ActionKind.EXECUTE
            and a.task_id is not None
            and a.task_id in state.tasks
            and state.tasks[a.task_id].is_critical
        )
        or (
            a.kind == ActionKind.ESCALATE
            and a.task_id is not None
            and a.task_id in state.tasks
            and state.tasks[a.task_id].is_critical
        )
        or (a.kind == ActionKind.HOLD)
        for a in legal_actions
    ]
    return fallback if any(fallback) else [True] * len(legal_actions)


# ----------------------------------------------------------------------
# Feature extraction (matches research/scaled_env.py indices 0..23 1:1)
# ----------------------------------------------------------------------
def extract_decision_features(
    state: DecisionState,
    legal_actions: list[DecisionAction],
    posterior_vec: list[float] | None = None,
) -> tuple[list[float], list[list[float]]]:
    """Encode ``(state, legal_actions, posterior_vec)`` into 24-dim float vectors."""
    post = (
        list(_UNIFORM_POSTERIOR)
        if posterior_vec is None
        else [float(x) for x in posterior_vec]
    )
    if len(post) < 8:
        post = post + _UNIFORM_POSTERIOR[len(post) :]

    h = float(max(1, state.horizon))
    n_t = float(max(1, len(state.tasks)))
    n_s = float(max(1, len(state.slots)))
    n_f = float(
        max(
            1,
            len(
                {
                    s.factor_id
                    for s in state.slots.values()
                    if s.factor_id is not None
                }
            ),
        )
    )

    active = state.active_tasks()
    active_crit = [t for t in active if t.is_critical]
    active_ord = [t for t in active if not t.is_critical]
    crit_total = float(
        max(1, sum(1 for t in state.tasks.values() if t.is_critical))
    )
    ord_total = float(
        max(1, sum(1 for t in state.tasks.values() if not t.is_critical))
    )

    edf_m = float(min_edf_margin(state)) / h
    crit_unprotected = 0.0
    for task in active_crit:
        has_held_safe = any(
            sid in state.slots
            and state.slot_status.get(sid) == "held"
            and state.slots[sid].factor_id is None
            for sid in task.candidate_slots
        )
        if not has_held_safe:
            crit_unprotected += 1.0

    held_cnt = sum(1 for st in state.slot_status.values() if st == "held")
    free_cnt = sum(1 for st in state.slot_status.values() if st == "free")
    taken_cnt = sum(1 for st in state.slot_status.values() if st == "taken")
    known_yes = sum(1 for v in state.known_factors.values() if v == 1)
    known_no = sum(1 for v in state.known_factors.values() if v == 0)

    state_feat = [
        state.step / h,
        (state.horizon - state.step) / h,
        len(active_crit) / crit_total,
        len(active_ord) / ord_total,
        edf_m,
        crit_unprotected / crit_total,
        held_cnt / float(max(1, state.max_holds)),
        free_cnt / n_s,
        taken_cnt / n_s,
        len(state.pending_asks) / float(max(1, state.max_pending_asks)),
        known_yes / n_f,
        known_no / n_f,
        len(state.invalidated_factors) / n_f,
        1.0 if state.scale_tag == "S" else 0.0,
        1.0 if state.scale_tag == "M" else 0.0,
        1.0 if state.scale_tag == "L" else 0.0,
        post[0],
        post[1],
        post[2],
        post[3],
        post[4],
        post[5],
        post[6],
        post[7],
    ]

    slot_active_tasks: dict[str, int] = {}
    slot_crit_tasks: dict[str, int] = {}
    factor_active_tasks: dict[str, int] = {}
    for task in active:
        for sid in task.candidate_slots:
            slot_active_tasks[sid] = slot_active_tasks.get(sid, 0) + 1
            if task.is_critical:
                slot_crit_tasks[sid] = slot_crit_tasks.get(sid, 0) + 1
            slot = state.slots.get(sid)
            if slot is not None and slot.factor_id is not None:
                fid = slot.factor_id
                factor_active_tasks[fid] = (
                    factor_active_tasks.get(fid, 0) + 1
                )

    shield_mask = safe_action_mask(state, legal_actions, mode="edf")
    action_feats: list[list[float]] = []

    for idx, action in enumerate(legal_actions):
        row = [0.0] * ACTION_DIM
        row[_ACTION_INDEX[action.kind]] = 1.0

        if action.task_id is not None and action.task_id in state.tasks:
            task = state.tasks[action.task_id]
            row[6] = 1.0 if task.is_critical else 0.0
            row[7] = (task.deadline - state.step) / h
            slot = state.slots.get(action.slot_id) if action.slot_id else None
            if slot is not None and slot.factor_id is None:
                row[8] = task.backup_reward / 4.0
                row[12] = 0.0
            else:
                row[8] = task.reward / 4.0
                if action.slot_id is not None and task.preferred_slot == action.slot_id:
                    row[12] = task.preferred_bonus / 2.5
            row[9] = task.miss_penalty / 7.0
            row[10] = task.escalation_cost / 2.5
            row[11] = 1.0 if state.can_escalate(task.task_id) else 0.0

        if action.slot_id is not None and action.slot_id in state.slots:
            slot = state.slots[action.slot_id]
            st = state.slot_status.get(action.slot_id, "free")
            row[13] = 1.0 if st == "held" else 0.0
            row[14] = 1.0 if st == "free" else 0.0
            row[15] = (
                max(
                    0,
                    state.hold_expiry.get(action.slot_id, state.step)
                    - state.step,
                )
                / 4.0
                if st == "held"
                else 0.0
            )
            row[16] = slot.hold_cost / 0.25
            row[17] = 1.0 if slot.factor_id is None else 0.0
            row[18] = (
                1.0
                if (
                    slot.factor_id is not None
                    and state.known_factors.get(slot.factor_id) == 1
                )
                else 0.0
            )
            row[19] = float(slot_active_tasks.get(action.slot_id, 0)) / n_t
            row[20] = float(slot_crit_tasks.get(action.slot_id, 0)) / crit_total

        if action.query_id is not None and action.query_id in state.queries:
            q = state.queries[action.query_id]
            row[21] = q.delay / 3.0
            row[22] = float(factor_active_tasks.get(q.factor_id, 0)) / n_t

        row[23] = 1.0 if shield_mask[idx] else 0.0
        action_feats.append(row)

    return state_feat, action_feats


# ----------------------------------------------------------------------
# Optional lazy-torch NeuralPolicyScorer (zero top-level torch imports)
# ----------------------------------------------------------------------
class NeuralPolicyScorer:
    """Lazy-loading wrapper around ``research/checkpoints/*.pt`` Actor-Critic."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._torch: Any = None
        self._model: Any = None
        self._load()

    def _load(self) -> None:
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"checkpoint not found: {self.checkpoint_path}"
            )
        import torch  # noqa: PLC0415 — intentional lazy import
        import torch.nn as nn  # noqa: PLC0415

        class _ActionConditionedActorCritic(nn.Module):
            def __init__(
                self,
                state_dim: int = STATE_DIM,
                action_dim: int = ACTION_DIM,
                hidden: int = 192,
            ) -> None:
                super().__init__()
                self.hidden = hidden
                self.state_enc = nn.Sequential(
                    nn.Linear(state_dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                )
                self.action_enc = nn.Sequential(
                    nn.Linear(action_dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                )
                self.actor_head = nn.Sequential(
                    nn.Linear(hidden * 3, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, 1),
                )
                self.value_head = nn.Sequential(
                    nn.Linear(hidden * 2, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, 1),
                )

            def forward_batch(
                self,
                state_feats: Any,
                action_feats: Any,
                valid_mask: Any,
            ) -> tuple[Any, Any]:
                h_s = self.state_enc(state_feats)
                h_a = self.action_enc(action_feats)
                h_s_exp = h_s.unsqueeze(1).expand_as(h_a)
                inter = torch.cat([h_s_exp, h_a, h_s_exp * h_a], dim=-1)
                logits = self.actor_head(inter).squeeze(-1)
                logits = logits.masked_fill(~valid_mask, -1e9)
                m = valid_mask.unsqueeze(-1).float()
                denom = m.sum(dim=1).clamp_min(1.0)
                a_ctx = (h_a * m).sum(dim=1) / denom
                v_in = torch.cat([h_s, a_ctx], dim=-1)
                values = self.value_head(v_in).squeeze(-1)
                return logits, values

        raw_sd = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=True
        )
        hidden = int(raw_sd["state_enc.0.weight"].shape[0])
        model = _ActionConditionedActorCritic(hidden=hidden)
        model.load_state_dict(raw_sd)
        model.eval()
        self._torch = torch
        self._model = model

    def score(
        self,
        state_feat: list[float],
        action_feats: list[list[float]],
        mask: list[bool],
    ) -> tuple[list[float], float]:
        torch = self._torch
        with torch.no_grad():
            sf = torch.tensor([state_feat], dtype=torch.float32)
            af = torch.tensor([action_feats], dtype=torch.float32)
            vm = torch.tensor([mask], dtype=torch.bool)
            logits, val = self._model.forward_batch(sf, af, vm)
            raw_logits = [float(x) for x in logits[0].tolist()]
            v_scaled = float(val[0].item())

        max_l = max(
            (l for l, ok in zip(raw_logits, mask) if ok), default=0.0
        )
        exps = [
            math.exp(max(-25.0, min(0.0, l - max_l))) if ok else 0.0
            for l, ok in zip(raw_logits, mask)
        ]
        denom = sum(exps)
        if denom <= 1e-12:
            n_ok = max(1, sum(1 for ok in mask if ok))
            probs = [1.0 / n_ok if ok else 0.0 for ok in mask]
        else:
            probs = [e / denom for e in exps]
        return probs, v_scaled


# ----------------------------------------------------------------------
# Belief-space rollout & CRN-PUCT
# ----------------------------------------------------------------------
def _action_value(state: DecisionState, action: DecisionAction) -> float:
    if action.task_id is None or action.slot_id is None:
        return 0.0
    task = state.tasks.get(action.task_id)
    slot = state.slots.get(action.slot_id)
    if task is None or slot is None:
        return 0.0
    if slot.factor_id is None:
        return task.backup_reward
    bonus = task.preferred_bonus if task.preferred_slot == action.slot_id else 0.0
    return task.reward + bonus


def sample_belief_step(
    state: DecisionState,
    action: DecisionAction,
    *,
    contention_prob: float,
    reply_prob: float,
    factor_prior: float,
    invalidation_prob: float,
    rng: random.Random,
) -> tuple[DecisionState, float, bool]:
    """Full-state stochastic belief-space 1-step transition."""
    nxt = state.clone()
    t = nxt.step
    reward = 0.0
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
                    bonus = (
                        task.preferred_bonus
                        if task.preferred_slot == sid
                        else 0.0
                    )
                    reward += task.reward + bonus
    elif kind == ActionKind.ESCALATE and action.task_id:
        tid = action.task_id
        task = nxt.tasks.get(tid)
        if task is not None and nxt.can_escalate(tid):
            nxt.escalated_tasks = nxt.escalated_tasks | {tid}
            reward -= task.escalation_cost

    nxt.step = t + 1
    cur = nxt.step

    # Per-step invalidation hazard across non-invalidated factors.
    inv_clamped = min(0.95, max(0.0, float(invalidation_prob)))
    if inv_clamped > 1e-6 and 2 <= cur <= max(2, nxt.horizon - 2):
        n_inv_steps = max(1.0, float(nxt.horizon - 3))
        p_step_inv = 1.0 - (1.0 - inv_clamped) ** (1.0 / n_inv_steps)
        factor_ids = sorted(
            {
                s.factor_id
                for s in nxt.slots.values()
                if s.factor_id is not None
            }
        )
        for fid in factor_ids:
            u = rng.random()
            if fid not in nxt.invalidated_factors and u < p_step_inv:
                nxt.known_factors.pop(fid, None)
                nxt.invalidated_factors = nxt.invalidated_factors | {fid}
                for sid, slot in nxt.slots.items():
                    if (
                        slot.factor_id == fid
                        and nxt.slot_status.get(sid) == "held"
                    ):
                        nxt.slot_status[sid] = "free"
                        nxt.hold_expiry.pop(sid, None)

    # Hold TTL expiry.
    for sid in list(nxt.hold_expiry):
        if nxt.hold_expiry[sid] <= cur:
            nxt.hold_expiry.pop(sid, None)
            if nxt.slot_status.get(sid) == "held":
                nxt.slot_status[sid] = "free"

    # Resolve pending asks.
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

    # External contention on unheld free slots.
    p_c = min(0.95, max(0.0, float(contention_prob)))
    if p_c > 1e-6:
        for sid in sorted(nxt.slot_status):
            u = rng.random()
            if nxt.slot_status[sid] == "free" and u < p_c:
                nxt.slot_status[sid] = "taken"

    # Deadline failures.
    for tid, task in nxt.tasks.items():
        if (
            tid in nxt.completed_tasks
            or tid in nxt.escalated_tasks
            or tid in nxt.failed_tasks
        ):
            continue
        if cur > task.deadline:
            nxt.failed_tasks = nxt.failed_tasks | {tid}
            reward -= task.miss_penalty

    done = (
        cur >= nxt.horizon
        or (
            len(nxt.completed_tasks)
            + len(nxt.escalated_tasks)
            + len(nxt.failed_tasks)
        )
        >= len(nxt.tasks)
    )
    return nxt, float(reward), done


def _fast_belief_rollout_action(
    state: DecisionState,
    safe_actions: list[DecisionAction],
    est: dict[str, float],
) -> DecisionAction:
    if len(safe_actions) == 1:
        return safe_actions[0]

    cp = est["contention_prob"]
    rp = est["reply_prob"]
    fp = est["factor_prior"]
    ip = est["invalidation_prob"]

    factored_execs = [
        a
        for a in safe_actions
        if a.kind == ActionKind.EXECUTE
        and a.slot_id is not None
        and a.slot_id in state.slots
        and state.slots[a.slot_id].factor_id is not None
    ]
    if factored_execs:
        factored_execs.sort(
            key=lambda a: (
                not state.tasks[a.task_id].is_critical,
                -_action_value(state, a),
                state.tasks[a.task_id].deadline,
            )
        )
        return factored_execs[0]

    asks = [a for a in safe_actions if a.kind == ActionKind.ASK]
    held_factors = {
        state.slots[sid].factor_id
        for sid, st in state.slot_status.items()
        if st == "held"
        and sid in state.slots
        and state.slots[sid].factor_id is not None
    }
    pending_factors = {str(v["factor_id"]) for v in state.pending_asks.values()}

    backup_execs = [
        a
        for a in safe_actions
        if a.kind == ActionKind.EXECUTE
        and a.slot_id is not None
        and a.slot_id in state.slots
        and state.slots[a.slot_id].factor_id is None
    ]
    if backup_execs:
        backup_execs.sort(
            key=lambda a: (
                not state.tasks[a.task_id].is_critical,
                state.tasks[a.task_id].deadline,
            )
        )
        for a in backup_execs:
            task = state.tasks[a.task_id]
            if task.deadline - state.step <= 2:
                return a
            if task.is_critical:
                has_held_or_pending = any(
                    sid in state.slots
                    and state.slots[sid].factor_id is not None
                    and (
                        state.slot_status.get(sid) == "held"
                        or state.slots[sid].factor_id in pending_factors
                    )
                    for sid in task.candidate_slots
                )
                if (not has_held_or_pending) and (rp < 0.45 or ip >= 0.30):
                    return a

    if asks:
        urgent_held_asks = [
            a
            for a in asks
            if state.queries[a.query_id].factor_id in held_factors
        ]
        if urgent_held_asks:
            urgent_held_asks.sort(
                key=lambda a: (
                    state.queries[a.query_id].delay,
                    a.query_id or "",
                )
            )
            return urgent_held_asks[0]

    if (
        len(held_factors) < min(state.max_holds, 2)
        and rp * fp * (1.0 - ip) > 0.16
        and cp >= 0.10
        and ip < 0.42
    ):
        best_hold = None
        best_ev = 0.12
        for a in safe_actions:
            if a.kind != ActionKind.HOLD or a.slot_id is None:
                continue
            sid = a.slot_id
            slot = state.slots[sid]
            if (
                slot.factor_id is None
                or slot.factor_id in state.invalidated_factors
                or slot.factor_id in held_factors
                or state.known_factors.get(slot.factor_id) == 0
            ):
                continue
            max_gain = 0.0
            for task in state.active_tasks():
                rem = task.deadline - state.step
                min_rem = (
                    1
                    if (
                        slot.factor_id in pending_factors
                        or state.known_factors.get(slot.factor_id) == 1
                    )
                    else 3
                )
                if rem < min_rem or sid not in task.candidate_slots:
                    continue
                val = task.reward + (
                    task.preferred_bonus if task.preferred_slot == sid else 0.0
                )
                alt_val = task.backup_reward if task.is_critical else 0.0
                max_gain = max(max_gain, val - alt_val)
            if max_gain <= 0.0:
                continue
            p_taken_2 = 1.0 - (1.0 - cp) ** 2
            p_useful = (
                (1.0 - ip)
                if state.known_factors.get(slot.factor_id) == 1
                else rp * fp * (1.0 - ip)
            )
            ev_protect = p_taken_2 * p_useful * max_gain - slot.hold_cost
            if ev_protect > best_ev:
                best_ev = ev_protect
                best_hold = a
        if best_hold is not None:
            return best_hold

    if asks:
        def ask_prio(a: DecisionAction) -> float:
            q = state.queries[a.query_id]
            fid = q.factor_id
            best_gain = 0.0
            n_avail = 0
            is_crit = False
            for task in state.active_tasks():
                if task.deadline - state.step < q.delay:
                    continue
                for sid in task.candidate_slots:
                    slot = state.slots.get(sid)
                    if (
                        slot is not None
                        and slot.factor_id == fid
                        and state.slot_status.get(sid) in ("free", "held")
                    ):
                        n_avail += 1
                        v = task.reward + (
                            task.preferred_bonus
                            if task.preferred_slot == sid
                            else 0.0
                        )
                        g = v - (task.backup_reward if task.is_critical else 0.0)
                        if g > best_gain:
                            best_gain = g
                        if task.is_critical:
                            is_crit = True
            if n_avail == 0:
                return -1.0
            p_surv = (1.0 - cp) ** q.delay
            ev = rp * fp * (1.0 - ip) * p_surv * best_gain - q.ask_cost
            return (1.5 if is_crit else 0.0) + ev

        asks.sort(key=lambda a: -ask_prio(a))
        if ask_prio(asks[0]) > 0.05:
            return asks[0]

    if backup_execs:
        return backup_execs[0]

    escs = [a for a in safe_actions if a.kind == ActionKind.ESCALATE]
    if escs:
        escs.sort(
            key=lambda a: state.tasks[a.task_id].deadline
            - state.tasks[a.task_id].escalation_lead_time
        )
        top = escs[0]
        t_obj = state.tasks[top.task_id]
        if (
            state.step + t_obj.escalation_lead_time >= t_obj.deadline - 1
            or not state.pending_asks
        ):
            return top

    return (
        Action(ActionKind.WAIT)
        if any(a.kind == ActionKind.WAIT for a in safe_actions)
        else safe_actions[0]
    )


def _truncated_leaf_estimate(
    state: DecisionState, est: dict[str, float]
) -> float:
    active = state.active_tasks()
    if not active:
        return 0.0
    cp = est["contention_prob"]
    rp = est["reply_prob"]
    fp = est["factor_prior"]
    ip = est["invalidation_prob"]
    val = 0.0
    pending_fids = {str(v["factor_id"]) for v in state.pending_asks.values()}
    for task in active:
        if state.step > task.deadline:
            val -= task.miss_penalty
            continue
        if task.is_critical and state.can_escalate(task.task_id):
            best = -task.escalation_cost
        elif task.is_critical:
            best = -task.miss_penalty
        else:
            best = 0.0
        for sid in task.candidate_slots:
            st = state.slot_status.get(sid)
            if st in ("taken", "used") or sid not in state.slots:
                continue
            slot = state.slots[sid]
            if slot.factor_id is None:
                p_avail = 1.0 if st == "held" else (1.0 - cp)
                cand = task.backup_reward * p_avail
            else:
                if (
                    slot.factor_id in state.invalidated_factors
                    or state.known_factors.get(slot.factor_id) == 0
                ):
                    continue
                raw = task.reward + (
                    task.preferred_bonus if task.preferred_slot == sid else 0.0
                )
                if state.known_factors.get(slot.factor_id) == 1:
                    p_f = 1.0 - 0.5 * ip
                elif slot.factor_id in pending_fids:
                    p_f = rp * fp * (1.0 - ip)
                else:
                    p_f = 0.5 * rp * fp * (1.0 - ip)
                p_avail = (
                    (1.0 - 0.25 * ip)
                    if st == "held"
                    else (1.0 - cp) ** 1.5
                )
                cand = raw * p_f * p_avail
            if cand > best:
                best = cand
        val += best
    return val


def _root_heuristic_priors(
    state: DecisionState,
    safe_actions: list[DecisionAction],
    est: dict[str, float],
) -> list[float]:
    cp = est["contention_prob"]
    rp = est["reply_prob"]
    fp = est["factor_prior"]
    ip = est["invalidation_prob"]

    scores: list[float] = []
    held_factors = {
        state.slots[sid].factor_id
        for sid, st in state.slot_status.items()
        if st == "held"
        and sid in state.slots
        and state.slots[sid].factor_id is not None
    }
    p_taken_2 = 1.0 - (1.0 - cp) ** 2
    p_useful = rp * fp * (1.0 - ip)

    for a in safe_actions:
        if a.kind == ActionKind.EXECUTE:
            t = state.tasks[a.task_id]
            s = state.slots[a.slot_id]
            if s.factor_id is not None:
                sc = (
                    3.2
                    + (0.8 if t.is_critical else 0.0)
                    + 0.3 * _action_value(state, a)
                )
            else:
                slack = t.deadline - state.step
                sc = (
                    1.3
                    + (1.4 if slack <= 2 else 0.0)
                    + (0.3 if t.is_critical else 0.0)
                )
        elif a.kind == ActionKind.HOLD:
            s = state.slots[a.slot_id]
            if s.factor_id is not None:
                best_gain = max(
                    (
                        t.reward
                        + (
                            t.preferred_bonus
                            if t.preferred_slot == a.slot_id
                            else 0.0
                        )
                        - (t.backup_reward if t.is_critical else 0.0)
                        for t in state.active_tasks()
                        if a.slot_id in t.candidate_slots
                        and t.deadline - state.step >= 2
                    ),
                    default=0.0,
                )
                ev_hold = p_taken_2 * p_useful * best_gain - s.hold_cost
                sc = 1.2 + ev_hold * 1.4
            else:
                sc = -0.5
        elif a.kind == ActionKind.ASK:
            q = state.queries[a.query_id]
            bonus = 1.5 if q.factor_id in held_factors else 0.0
            sc = 1.5 + bonus + 1.2 * p_useful - q.delay * 0.25
        elif a.kind == ActionKind.ESCALATE:
            t = state.tasks[a.task_id]
            slack = t.deadline - t.escalation_lead_time - state.step
            sc = 1.8 if slack <= 0 else -0.3
        elif a.kind == ActionKind.RELEASE:
            s = state.slots[a.slot_id]
            fragile = (
                s.factor_id in state.invalidated_factors
                or state.known_factors.get(s.factor_id) == 0
                or (s.factor_id is not None and ip >= 0.42)
            )
            sc = 0.8 if fragile else -1.5
        else:
            sc = 0.8 if state.pending_asks else -0.2
        scores.append(sc)

    max_s = max(scores)
    exps = [math.exp(max(-15.0, min(0.0, s - max_s))) for s in scores]
    total = max(1e-12, sum(exps))
    return [e / total for e in exps]


def _action_label(action: DecisionAction) -> str:
    parts = [action.kind.value]
    if action.task_id:
        parts.append(f"t={action.task_id}")
    if action.slot_id:
        parts.append(f"s={action.slot_id}")
    if action.query_id:
        parts.append(f"q={action.query_id}")
    return ":".join(parts)


# ----------------------------------------------------------------------
# Unified AdaptiveDecisionEngine
# ----------------------------------------------------------------------
_SCORER_CACHE: dict[str, NeuralPolicyScorer] = {}


class AdaptiveDecisionEngine:
    """Unified BOCPD + EDF Shield + optional Neural Policy + CRN-PUCT engine."""

    VALID_POLICIES = ("adaptive", "neural_puct", "bocpd_puct", "legacy")

    def __init__(
        self,
        *,
        policy: str = "adaptive",
        checkpoint_path: str | Path | None = None,
        estimator: BOCPDDynamicsEstimator | None = None,
        n_sims: int = 90,
        top_k_root: int = 4,
        rollout_depth: int = 4,
        gamma: float = 0.98,
        reward_scale: float = 0.2,
        selective_margin: float = 0.45,
        selective_unc_thresh: float = 0.14,
        seed: int = 42,
    ) -> None:
        if policy not in self.VALID_POLICIES:
            raise ValueError(
                f"unknown policy {policy!r}; expected one of {self.VALID_POLICIES}"
            )
        self.policy_mode = policy
        self.estimator = estimator if estimator is not None else BOCPDDynamicsEstimator()
        self.n_sims = int(n_sims)
        self.top_k_root = int(top_k_root)
        self.rollout_depth = int(rollout_depth)
        self.gamma = float(gamma)
        self.inv_scale = 1.0 / float(reward_scale)
        self.selective_margin = float(selective_margin)
        self.selective_unc_thresh = float(selective_unc_thresh)
        self._rng = random.Random(int(seed))

        self.scorer: NeuralPolicyScorer | None = None
        self.checkpoint_path: str | None = None
        self.neural_loaded = False

        if policy in ("adaptive", "neural_puct"):
            resolved = (
                Path(checkpoint_path)
                if checkpoint_path is not None
                else default_checkpoint_path()
            )
            if resolved is None:
                if policy == "neural_puct":
                    raise RuntimeError(
                        "neural_puct policy requires a trained checkpoint; none found"
                    )
            else:
                try:
                    cache_key = str(resolved.resolve())
                    cached = _SCORER_CACHE.get(cache_key)
                    if cached is None:
                        cached = NeuralPolicyScorer(resolved)
                        _SCORER_CACHE[cache_key] = cached
                    self.scorer = cached
                    self.checkpoint_path = str(resolved)
                    self.neural_loaded = True
                except Exception as exc:
                    if policy == "neural_puct":
                        raise RuntimeError(
                            f"failed to load neural_puct checkpoint {resolved}: {exc}"
                        ) from exc
                    self.scorer = None
                    self.checkpoint_path = None
                    self.neural_loaded = False

    @property
    def backend_name(self) -> str:
        if self.policy_mode == "legacy":
            return "legacy"
        return "neural_puct" if self.neural_loaded else "bocpd_puct"

    def _is_relevant(
        self, action: DecisionAction, target_task_id: str | None, state: DecisionState
    ) -> bool:
        if target_task_id is None:
            return True
        if action.kind == ActionKind.WAIT:
            return True
        if action.task_id == target_task_id:
            return True
        task = state.tasks.get(target_task_id)
        if task is None:
            return True
        if action.slot_id is not None and action.slot_id in task.candidate_slots:
            return True
        if action.query_id is not None and action.query_id in state.queries:
            q = state.queries[action.query_id]
            return any(
                sid in state.slots and state.slots[sid].factor_id == q.factor_id
                for sid in task.candidate_slots
            )
        return False

    def decide(
        self,
        state: DecisionState,
        *,
        target_task_id: str | None = None,
    ) -> PolicyDecision:
        legal = state.legal_actions()
        edf_margin = min_edf_margin(state)
        edf_safe = edf_margin >= 0
        total_obs = (
            self.estimator.contention.num_updates
            + self.estimator.reply.num_updates
            + self.estimator.factor.num_updates
            + self.estimator.invalidation.num_updates
        )
        est = (
            self.estimator.point_estimates()
            if total_obs == 0
            else self.estimator.shift_gated_estimates()
        )
        unc = self.estimator.epistemic_uncertainty()
        post = self.estimator.posterior_vector()

        if not legal:
            return PolicyDecision(
                action=Action(ActionKind.WAIT),
                action_kind=ActionKind.WAIT.value,
                task_id=target_task_id,
                slot_id=None,
                query_id=None,
                policy_backend=self.backend_name,
                neural_loaded=self.neural_loaded,
                checkpoint=self.checkpoint_path,
                edf_margin=edf_margin,
                edf_safe=edf_safe,
                bocpd_estimates=est,
                epistemic_uncertainty=unc,
                drift_events=self.estimator.drift_events,
                search_triggered=False,
                neural_confidence=None,
                action_scores={},
                reason="no_legal_actions",
                escalation_recommended=not edf_safe,
            )

        mask = safe_action_mask(state, legal, mode="edf")
        safe_idx = [i for i, ok in enumerate(mask) if ok] or list(range(len(legal)))
        safe_actions = [legal[i] for i in safe_idx]

        # Neural prior (when loaded) or heuristic belief prior.
        neural_conf: float | None = None
        if self.scorer is not None:
            sf, af = extract_decision_features(state, legal, post)
            p_full, _v_root = self.scorer.score(sf, af, mask)
            priors_safe = [p_full[i] for i in safe_idx]
            p_sum = max(1e-12, sum(priors_safe))
            priors_safe = [p / p_sum for p in priors_safe]
            sorted_p = sorted(priors_safe, reverse=True)
            neural_conf = sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0)
        else:
            priors_safe = _root_heuristic_priors(state, safe_actions, est)

        # Restrict candidate evaluation to target session actions if requested,
        # while still honoring any urgent global escalation when EDF margin <= 0.
        urgent_global_escs = [
            j
            for j, a in enumerate(safe_actions)
            if a.kind == ActionKind.ESCALATE
            and a.task_id in state.tasks
            and (
                state.tasks[a.task_id].deadline
                - state.tasks[a.task_id].escalation_lead_time
                - state.step
                <= 0
            )
        ]
        if target_task_id is not None and not urgent_global_escs:
            rel_idx = [
                j
                for j, a in enumerate(safe_actions)
                if self._is_relevant(a, target_task_id, state)
            ]
            if rel_idx:
                safe_actions = [safe_actions[j] for j in rel_idx]
                priors_safe = [priors_safe[j] for j in rel_idx]
                p_sum = max(1e-12, sum(priors_safe))
                priors_safe = [p / p_sum for p in priors_safe]
                if neural_conf is not None:
                    sorted_p = sorted(priors_safe, reverse=True)
                    neural_conf = sorted_p[0] - (
                        sorted_p[1] if len(sorted_p) > 1 else 0.0
                    )

        if len(safe_actions) == 1:
            chosen = safe_actions[0]
            return PolicyDecision(
                action=chosen,
                action_kind=chosen.kind.value,
                task_id=chosen.task_id,
                slot_id=chosen.slot_id,
                query_id=chosen.query_id,
                policy_backend=self.backend_name,
                neural_loaded=self.neural_loaded,
                checkpoint=self.checkpoint_path,
                edf_margin=edf_margin,
                edf_safe=edf_safe,
                bocpd_estimates=est,
                epistemic_uncertainty=unc,
                drift_events=self.estimator.drift_events,
                search_triggered=False,
                neural_confidence=neural_conf,
                action_scores={_action_label(chosen): 1.0},
                reason="single_edf_safe_action",
                escalation_recommended=(
                    chosen.kind == ActionKind.ESCALATE or not edf_safe
                ),
            )

        # Metacognitive selective search gate.
        if (
            self.neural_loaded
            and neural_conf is not None
            and neural_conf >= self.selective_margin
            and unc < self.selective_unc_thresh
            and edf_margin > 0
        ):
            best_j = max(range(len(safe_actions)), key=lambda j: priors_safe[j])
            chosen = safe_actions[best_j]
            scores_map = {
                _action_label(a): priors_safe[j]
                for j, a in enumerate(safe_actions)
            }
            return PolicyDecision(
                action=chosen,
                action_kind=chosen.kind.value,
                task_id=chosen.task_id,
                slot_id=chosen.slot_id,
                query_id=chosen.query_id,
                policy_backend=self.backend_name,
                neural_loaded=self.neural_loaded,
                checkpoint=self.checkpoint_path,
                edf_margin=edf_margin,
                edf_safe=edf_safe,
                bocpd_estimates=est,
                epistemic_uncertainty=unc,
                drift_events=self.estimator.drift_events,
                search_triggered=False,
                neural_confidence=neural_conf,
                action_scores=scores_map,
                reason="selective_skip_confident_low_uncertainty",
                escalation_recommended=(
                    chosen.kind == ActionKind.ESCALATE or not edf_safe
                ),
            )

        # Select top-k candidates while preserving action diversity (HOLD/ASK/RELEASE/ESC).
        ranked_local = sorted(
            range(len(safe_actions)),
            key=lambda j: priors_safe[j],
            reverse=True,
        )
        cand_local = list(ranked_local[: self.top_k_root])
        roll_a = _fast_belief_rollout_action(state, safe_actions, est)
        if roll_a in safe_actions:
            rj = safe_actions.index(roll_a)
            if rj not in cand_local:
                cand_local.append(rj)
        for kind in (
            ActionKind.HOLD,
            ActionKind.ASK,
            ActionKind.RELEASE,
            ActionKind.ESCALATE,
        ):
            if not any(safe_actions[j].kind == kind for j in cand_local):
                matches = [
                    j for j, a in enumerate(safe_actions) if a.kind == kind
                ]
                if matches:
                    cand_local.append(
                        max(matches, key=lambda j: priors_safe[j])
                    )

        k = len(cand_local)
        p_cand = [priors_safe[j] for j in cand_local]
        p_sum = max(1e-12, sum(p_cand))
        p_cand = [p / p_sum for p in p_cand]

        q_sum = [0.0] * k
        cp = est["contention_prob"]
        rp = est["reply_prob"]
        fp = est["factor_prior"]
        ip = est["invalidation_prob"]

        n_rounds = max(3, self.n_sims // max(1, k))
        for _ in range(n_rounds):
            base_seed = self._rng.getrandbits(32)
            for c_idx in range(k):
                action = safe_actions[cand_local[c_idx]]
                sim_rng = random.Random(base_seed)
                nxt, rew, done = sample_belief_step(
                    state,
                    action,
                    contention_prob=cp,
                    reply_prob=rp,
                    factor_prior=fp,
                    invalidation_prob=ip,
                    rng=sim_rng,
                )
                if done:
                    val = rew
                else:
                    cur = nxt
                    r_acc = rew
                    disc = self.gamma
                    ended = False
                    for _d in range(self.rollout_depth):
                        if cur.step >= cur.horizon or not cur.active_tasks():
                            ended = True
                            break
                        lg2 = cur.legal_actions()
                        mk2 = safe_action_mask(cur, lg2, mode="edf")
                        sf2 = [a for a, ok in zip(lg2, mk2) if ok] or lg2
                        a2 = _fast_belief_rollout_action(cur, sf2, est)
                        cur, rew2, done2 = sample_belief_step(
                            cur,
                            a2,
                            contention_prob=cp,
                            reply_prob=rp,
                            factor_prior=fp,
                            invalidation_prob=ip,
                            rng=sim_rng,
                        )
                        r_acc += disc * rew2
                        disc *= self.gamma
                        if done2:
                            ended = True
                            break
                    if ended:
                        val = r_acc
                    elif self.scorer is not None:
                        lg_leaf = cur.legal_actions()
                        mk_leaf = safe_action_mask(cur, lg_leaf, mode="edf")
                        sf_l, af_l = extract_decision_features(cur, lg_leaf, post)
                        _, v_leaf = self.scorer.score(sf_l, af_l, mk_leaf)
                        val = r_acc + disc * (v_leaf * self.inv_scale)
                    else:
                        val = r_acc + disc * _truncated_leaf_estimate(cur, est)
                q_sum[c_idx] += val

        q_mean = [s / float(n_rounds) for s in q_sum]
        if self.scorer is not None:
            combined = [
                q + 0.05 * p
                for q, p in zip(q_mean, p_cand)
            ]
        else:
            combined = list(q_mean)

        best_c = max(range(k), key=lambda idx: combined[idx])
        chosen = safe_actions[cand_local[best_c]]
        scores_map = {
            _action_label(safe_actions[cand_local[i]]): combined[i]
            for i in range(k)
        }
        reason = f"crn_puct_edf_safe(c={cp:.2f},r={rp:.2f},i={ip:.2f})"
        return PolicyDecision(
            action=chosen,
            action_kind=chosen.kind.value,
            task_id=chosen.task_id,
            slot_id=chosen.slot_id,
            query_id=chosen.query_id,
            policy_backend=self.backend_name,
            neural_loaded=self.neural_loaded,
            checkpoint=self.checkpoint_path,
            edf_margin=edf_margin,
            edf_safe=edf_safe,
            bocpd_estimates=est,
            epistemic_uncertainty=unc,
            drift_events=self.estimator.drift_events,
            search_triggered=True,
            neural_confidence=neural_conf,
            action_scores=scores_map,
            reason=reason,
            escalation_recommended=(
                chosen.kind == ActionKind.ESCALATE or not edf_safe
            ),
        )


# ----------------------------------------------------------------------
# Bridge 1: DynamicWorld <-> DecisionState (for OptionAgentController)
# ----------------------------------------------------------------------
def belief_state_to_decision_state(belief: BeliefState) -> DecisionState:
    """Losslessly adapt ``DynamicWorld`` ``BeliefState`` to ``DecisionState``."""
    n_t = len(belief.tasks)
    if n_t <= 6:
        scale_tag = "S"
    elif n_t <= 14:
        scale_tag = "M"
    else:
        scale_tag = "L"

    tasks = {
        tid: DecisionTask(
            task_id=t.task_id,
            is_critical=bool(t.is_critical),
            deadline=int(t.deadline),
            reward=float(t.reward),
            miss_penalty=float(t.miss_penalty),
            escalation_cost=float(t.escalation_cost),
            escalation_lead_time=int(t.escalation_lead_time),
            candidate_slots=tuple(t.candidate_slots),
            preferred_slot=t.preferred_slot,
            preferred_bonus=float(t.preferred_bonus),
            backup_reward=float(t.reward),
        )
        for tid, t in belief.tasks.items()
    }
    slots = {
        sid: DecisionSlot(
            slot_id=s.slot_id,
            hold_cost=float(s.hold_cost),
            hold_ttl=int(s.hold_ttl),
            factor_id=s.factor_id,
            is_shared=bool(s.is_shared),
        )
        for sid, s in belief.slots.items()
    }
    queries = {
        qid: DecisionQuery(
            query_id=q.query_id,
            factor_id=q.factor_id,
            delay=int(q.delay),
            ask_cost=float(q.ask_cost),
        )
        for qid, q in belief.queries.items()
    }
    return DecisionState(
        step=int(belief.step),
        horizon=int(belief.horizon),
        scale_tag=scale_tag,
        tasks=tasks,
        slots=slots,
        queries=queries,
        completed_tasks=frozenset(belief.completed_tasks),
        escalated_tasks=frozenset(belief.escalated_tasks),
        failed_tasks=frozenset(belief.failed_tasks),
        slot_status=dict(belief.slot_status),
        hold_expiry=dict(belief.hold_expiry),
        max_holds=int(belief.max_holds),
        max_pending_asks=int(belief.max_pending_asks),
        known_factors=dict(belief.known_factors),
        pending_asks={k: dict(v) for k, v in belief.pending_asks.items()},
        asked_queries=frozenset(belief.asked_queries),
        invalidated_factors=frozenset(belief.invalidated_factors),
    )


class AdaptivePolicyAgent:
    """Adapter exposing :class:`AdaptiveDecisionEngine` as a ``DynamicWorld`` agent."""

    def __init__(
        self,
        *,
        policy: str = "adaptive",
        checkpoint_path: str | Path | None = None,
        n_sims: int = 18,
        seed: int = 42,
    ) -> None:
        self.engine = AdaptiveDecisionEngine(
            policy=policy,
            checkpoint_path=checkpoint_path,
            n_sims=n_sims,
            seed=seed,
        )
        self.last_decision: PolicyDecision | None = None
        self._last_obs: DecisionState | None = None
        self._last_action: DecisionAction | None = None

    def reset_state(self) -> None:
        self.engine.estimator.reset()
        self._last_obs = None
        self._last_action = None

    def select_action(self, belief: BeliefState) -> Action:
        state = belief_state_to_decision_state(belief)
        # Ensure unconditional worst-case safety against DynamicWorld's own rules too.
        decision = self.engine.decide(state)
        self.last_decision = decision
        self._last_obs = state
        self._last_action = decision.action
        return decision.action

    def observe_world_events(self, events: list[Any] | tuple[Any, ...]) -> None:
        if self._last_obs is not None and self._last_action is not None:
            self.engine.estimator.update_from_events(
                self._last_obs, self._last_action, events
            )


# ----------------------------------------------------------------------
# Bridge 2: Durable SessionManager <-> DecisionState
# ----------------------------------------------------------------------
def _minutes_to_steps(remaining_min: int, horizon: int = 10) -> int:
    """Map remaining task minutes into discrete decision steps [1..horizon-1]."""
    rem = max(0, int(remaining_min))
    if rem <= 15:
        return 1
    if rem <= 35:
        return 2
    if rem <= 60:
        return 3
    if rem <= 120:
        return 4
    if rem <= 240:
        return 5
    if rem <= 360:
        return 6
    return min(horizon - 1, 7)


def sessions_to_decision_state(
    sessions: list[dict[str, Any]],
    target_session_id: str,
    now_min: int,
    *,
    horizon: int = 5,
) -> DecisionState:
    """Build a multi-task ``DecisionState`` across all active Harness sessions."""
    tasks: dict[str, DecisionTask] = {}
    slots: dict[str, DecisionSlot] = {}
    queries: dict[str, DecisionQuery] = {}
    slot_status: dict[str, str] = {}
    hold_expiry: dict[str, int] = {}
    known_factors: dict[str, int] = {}
    pending_asks: dict[str, dict[str, Any]] = {}
    asked: set[str] = set()
    invalidated_factors: set[str] = set()
    completed: set[str] = set()
    escalated: set[str] = set()
    failed: set[str] = set()

    for sess in sessions:
        sid = str(sess.get("session_id") or "")
        st = str(sess.get("state") or "")
        if not sid or st in ("REVOKED", "COMMITTED", "FAILED"):
            continue
        parsed_task = sess.get("parsed_task") or {}
        goals = parsed_task.get("goals") or []
        raw_deadline = int(parsed_task.get("deadline_min", 300) or 300)
        max_miss = max(
            (int(g.get("miss", 60) or 0) for g in goals if isinstance(g, dict)),
            default=60,
        )
        requires_review = bool(sess.get("requires_review"))
        evidence_missing = bool(sess.get("evidence_missing"))
        approval_granted = bool(sess.get("approval_granted"))
        is_critical = bool(
            requires_review or evidence_missing or max_miss >= 80
        )
        waiting_user = (st == "WAITING_USER") and (
            evidence_missing or (requires_review and not approval_granted)
        )

        rem_min = raw_deadline - int(now_min)
        deadline_step = _minutes_to_steps(rem_min, horizon=horizon)
        esc_lead = 1 if is_critical else 0

        res_slot = str(sess.get("resource_slot") or f"slot-{sid}")
        fid = f"f_{sid}"
        hold_token = sess.get("hold_token")

        if res_slot not in slots:
            slots[res_slot] = DecisionSlot(
                slot_id=res_slot,
                hold_cost=0.22,
                hold_ttl=4,
                factor_id=fid,
                is_shared=True,
            )
            slot_status[res_slot] = "held" if hold_token else "free"
            if hold_token:
                hold_expiry[res_slot] = 4
        else:
            if waiting_user:
                prev = slots[res_slot]
                slots[res_slot] = DecisionSlot(
                    slot_id=prev.slot_id,
                    hold_cost=0.22,
                    hold_ttl=4,
                    factor_id=fid,
                    is_shared=prev.is_shared,
                )
            if hold_token:
                slot_status[res_slot] = "held"
                hold_expiry[res_slot] = 4

        if not waiting_user:
            backup_sid = f"backup_{sid}"
            slots[backup_sid] = DecisionSlot(
                slot_id=backup_sid,
                hold_cost=0.20,
                hold_ttl=5,
                factor_id=None,
                is_shared=True,
            )
            slot_status[backup_sid] = "free"

        if waiting_user:
            qid = f"q_{sid}"
            queries[qid] = DecisionQuery(
                query_id=qid,
                factor_id=fid,
                delay=2,
                ask_cost=0.06,
            )
            pending_asks[qid] = {
                "resolve_at": 2,
                "timeout_at": 3,
                "factor_id": fid,
            }
            asked.add(qid)
        else:
            known_factors[fid] = 1

        tasks[sid] = DecisionTask(
            task_id=sid,
            is_critical=is_critical,
            deadline=(
                max(esc_lead, min(horizon - 1, deadline_step))
                if is_critical
                else max(esc_lead + 1, deadline_step)
            ),
            reward=3.2 if is_critical else 1.8,
            miss_penalty=7.0 if is_critical else 0.0,
            escalation_cost=2.0 if is_critical else 0.0,
            escalation_lead_time=esc_lead,
            candidate_slots=(res_slot,),
            preferred_slot=res_slot,
            preferred_bonus=2.2 if is_critical else 1.0,
            backup_reward=1.6 if is_critical else 1.1,
        )

    n_t = len(tasks)
    scale_tag = "S" if n_t <= 6 else ("M" if n_t <= 14 else "L")
    max_holds = max(2, min(4, n_t + 1))
    max_pending_asks = max(2, min(3, n_t + 1))
    if target_session_id in tasks:
        pass
    return DecisionState(
        step=0,
        horizon=horizon,
        scale_tag=scale_tag,
        tasks=tasks,
        slots=slots,
        queries=queries,
        completed_tasks=frozenset(completed),
        escalated_tasks=frozenset(escalated),
        failed_tasks=frozenset(failed),
        slot_status=slot_status,
        hold_expiry=hold_expiry,
        max_holds=max_holds,
        max_pending_asks=max_pending_asks,
        known_factors=known_factors,
        pending_asks=pending_asks,
        asked_queries=frozenset(asked),
        invalidated_factors=frozenset(invalidated_factors),
    )


__all__ = [
    "ACTION_DIM",
    "AdaptiveDecisionEngine",
    "AdaptivePolicyAgent",
    "DecisionAction",
    "DecisionQuery",
    "DecisionSlot",
    "DecisionState",
    "DecisionTask",
    "NeuralPolicyScorer",
    "PolicyDecision",
    "STATE_DIM",
    "belief_state_to_decision_state",
    "default_checkpoint_path",
    "extract_decision_features",
    "min_edf_margin",
    "safe_action_mask",
    "sample_belief_step",
    "sessions_to_decision_state",
    "worst_case_survivable_edf",
]
