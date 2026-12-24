"""Online non-stationary Bayesian dynamics estimator and belief-only planners.

All estimators and agents operate strictly on ``BeliefObs`` and observed
``StepEvent`` transitions. Zero ground-truth regime fields are accessed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .scaled_env import (
    Action,
    ActionKind,
    BeliefObs,
    StepEvent,
    safe_action_mask,
    simulate_action_belief,
)


@dataclass
class _DiscountedBeta:
    """Exponentially discounted Beta posterior with surprise-gated forgetting."""

    alpha0: float
    beta0: float
    decay: float
    drift_threshold: float
    fast_forget: float = 0.2

    def __post_init__(self) -> None:
        self.alpha = float(self.alpha0)
        self.beta = float(self.beta0)
        self._ph_stat = 0.0
        self._n_obs = 0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def std(self) -> float:
        s = self.alpha + self.beta
        var = (self.alpha * self.beta) / (s * s * (s + 1.0))
        return math.sqrt(max(1e-8, var))

    def reset(self) -> None:
        self.alpha = float(self.alpha0)
        self.beta = float(self.beta0)
        self._ph_stat = 0.0
        self._n_obs = 0

    def update(self, successes: float, failures: float) -> bool:
        total = successes + failures
        if total <= 0.0:
            return False
        p_hat = min(1.0 - 1e-4, max(1e-4, self.mean))
        p_obs = successes / total
        # Surprise check: signed divergence scaled by batch size, gated after warmup.
        # Uses Brier/absolute surprise relative to current posterior mean.
        surprised = False
        if self._n_obs >= 8:
            # Standardized z-like residual against current posterior mean.
            se = math.sqrt(max(1e-4, p_hat * (1.0 - p_hat) / total))
            z = abs(p_obs - p_hat) / se
            self._ph_stat = 0.7 * self._ph_stat + max(0.0, z - 1.1)
            if self._ph_stat >= self.drift_threshold:
                # Change point detected: aggressively forget stale evidence while
                # preserving the weak prior.
                self.alpha = self.alpha0 + (self.alpha - self.alpha0) * self.fast_forget
                self.beta = self.beta0 + (self.beta - self.beta0) * self.fast_forget
                self._ph_stat = 0.0
                surprised = True
        # Exponential discounting before incorporating new observations.
        eff_decay = self.decay ** min(total, 12.0)
        self.alpha = self.alpha0 + (self.alpha - self.alpha0) * eff_decay + successes
        self.beta = self.beta0 + (self.beta - self.beta0) * eff_decay + failures
        self._n_obs += int(round(total))
        return surprised


class OnlineDynamicsEstimator:
    """Maintains online Beta posteriors over 4 hidden environment rates.

    Tracks:
    - ``contention_prob``: per-step probability an unheld free slot is taken
    - ``reply_prob``: probability a sent inquiry receives a reply
    - ``factor_prior``: probability a hidden factor is usable (1)
    - ``invalidation_prob``: per-episode probability a factor is invalidated
    """

    def __init__(self, *, decay: float = 0.992) -> None:
        self.contention = _DiscountedBeta(
            alpha0=1.0, beta0=3.0, decay=decay, drift_threshold=3.2, fast_forget=0.12
        )
        self.reply = _DiscountedBeta(
            alpha0=1.5, beta0=1.5, decay=0.98, drift_threshold=2.8, fast_forget=0.12
        )
        self.factor = _DiscountedBeta(
            alpha0=1.5, beta0=1.5, decay=0.98, drift_threshold=3.0, fast_forget=0.15
        )
        self.invalidation = _DiscountedBeta(
            alpha0=1.0, beta0=4.0, decay=0.97, drift_threshold=2.5, fast_forget=0.12
        )
        self.drift_events = 0
        self._ep_factor_ids: set[str] = set()
        self._ep_invalidated: set[str] = set()

    def reset(self) -> None:
        self.contention.reset()
        self.reply.reset()
        self.factor.reset()
        self.invalidation.reset()
        self.drift_events = 0
        self._ep_factor_ids.clear()
        self._ep_invalidated.clear()

    def start_episode(self, obs: BeliefObs) -> None:
        self._ep_factor_ids = {
            s.factor_id for s in obs.slots.values() if s.factor_id is not None
        }
        self._ep_invalidated.clear()

    def update_from_events(
        self,
        obs_before: BeliefObs,
        action: Action,
        events: list[StepEvent],
        obs_after: BeliefObs,
    ) -> None:
        # Track contention strictly on slots that were free BEFORE exogenous step.
        # Exclude slots held or consumed by the agent's action on this step.
        held_or_used_by_agent: set[str] = set()
        if action.kind in (ActionKind.HOLD, ActionKind.EXECUTE) and action.slot_id is not None:
            held_or_used_by_agent.add(action.slot_id)
        released_by_agent: set[str] = set()
        if action.kind == ActionKind.RELEASE and action.slot_id is not None:
            released_by_agent.add(action.slot_id)

        free_exposed: set[str] = set()
        for sid, st in obs_before.slot_status.items():
            if st == "free" and sid not in held_or_used_by_agent:
                free_exposed.add(sid)
        for sid in released_by_agent:
            free_exposed.add(sid)
        # Slots whose hold expired or got invalidated this step also became free
        # before contention ran (step ordering: inval -> expiry -> ask -> contention).
        for ev in events:
            if ev.kind in ("hold_expired", "hold_released"):
                sid = ev.detail.get("slot_id")
                if sid:
                    free_exposed.add(str(sid))

        taken_slots: set[str] = set()
        replies_yes = 0
        replies_no = 0
        fact_yes = 0
        fact_no = 0
        for ev in events:
            if ev.kind == "external_slot_taken":
                taken_slots.add(str(ev.detail["slot_id"]))
            elif ev.kind == "reply_received":
                replies_yes += 1
                if int(ev.detail.get("value", 0)) == 1:
                    fact_yes += 1
                else:
                    fact_no += 1
            elif ev.kind == "reply_timeout":
                replies_no += 1
            elif ev.kind == "fact_invalidated":
                fid = str(ev.detail.get("factor_id", ""))
                if fid:
                    self._ep_invalidated.add(fid)

        if free_exposed:
            succ = float(len(free_exposed & taken_slots))
            fail = float(len(free_exposed) - len(free_exposed & taken_slots))
            if self.contention.update(succ, fail):
                self.drift_events += 1
        if replies_yes + replies_no > 0:
            if self.reply.update(float(replies_yes), float(replies_no)):
                self.drift_events += 1
        if fact_yes + fact_no > 0:
            if self.factor.update(float(fact_yes), float(fact_no)):
                self.drift_events += 1

    def end_episode(self) -> None:
        if not self._ep_factor_ids:
            return
        n_inv = float(len(self._ep_invalidated & self._ep_factor_ids))
        n_ok = float(len(self._ep_factor_ids)) - n_inv
        if self.invalidation.update(n_inv, n_ok):
            self.drift_events += 1
        self._ep_invalidated.clear()

    def point_estimates(self) -> dict[str, float]:
        return {
            "contention_prob": self.contention.mean,
            "reply_prob": self.reply.mean,
            "factor_prior": self.factor.mean,
            "invalidation_prob": self.invalidation.mean,
        }

    def posterior_vector(self) -> np.ndarray:
        return np.array(
            [
                self.contention.mean,
                self.contention.std,
                self.reply.mean,
                self.reply.std,
                self.factor.mean,
                self.factor.std,
                self.invalidation.mean,
                self.invalidation.std,
            ],
            dtype=np.float32,
        )


def _heuristic_leaf_value(
    obs: BeliefObs,
    *,
    contention_prob: float,
    reply_prob: float,
    factor_prior: float,
    invalidation_prob: float,
) -> float:
    """Simple belief-based terminal value heuristic for classical lookahead baselines."""
    val = 0.0
    rem = max(0, obs.horizon - obs.step)
    for task in obs.active_tasks():
        if obs.step > task.deadline:
            val -= task.miss_penalty
            continue
        slack = max(0, task.deadline - obs.step)
        best_opt = 0.0
        for sid in task.candidate_slots:
            st = obs.slot_status[sid]
            if st in ("taken", "used"):
                continue
            slot = obs.slots[sid]
            bonus = task.preferred_bonus if task.preferred_slot == sid else 0.0
            if slot.factor_id is None:
                raw = task.backup_reward
                fact_prob = 1.0
                avail_prob = 1.0 if st == "held" else max(0.0, (1.0 - contention_prob) ** min(1.0, float(slack)))
            else:
                raw = task.reward + bonus
                if slot.factor_id in obs.invalidated_factors:
                    fact_prob = 0.0
                elif obs.known_factors.get(slot.factor_id) == 1:
                    fact_prob = 1.0 - 0.5 * invalidation_prob
                elif obs.known_factors.get(slot.factor_id) == 0:
                    fact_prob = 0.0
                else:
                    fact_prob = reply_prob * factor_prior * (1.0 - invalidation_prob) if rem >= 1 else 0.0
                if st == "held":
                    # Only certified non-invalidated held slots are reliably usable.
                    avail_prob = 1.0 - invalidation_prob
                else:
                    avail_prob = max(0.0, (1.0 - contention_prob) ** min(1.0, float(slack)))
            cand = raw * avail_prob * fact_prob
            if cand > best_opt:
                best_opt = cand
        if task.is_critical:
            esc_val = -task.escalation_cost if obs.can_escalate(task.task_id) else -task.miss_penalty
            val += max(best_opt, esc_val)
        else:
            val += best_opt
    return val


class GreedyBaseline:
    name = "greedy"

    def reset_state(self) -> None:
        pass

    def start_episode(self, obs: BeliefObs) -> None:
        pass

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        pass

    def end_episode(self) -> None:
        pass

    def select_action(self, obs: BeliefObs) -> Action:
        legal = obs.legal_actions()
        execs = [a for a in legal if a.kind == ActionKind.EXECUTE]
        if execs:
            execs.sort(
                key=lambda a: (
                    not obs.tasks[a.task_id].is_critical,
                    -(
                        obs.tasks[a.task_id].reward
                        + (
                            obs.tasks[a.task_id].preferred_bonus
                            if obs.tasks[a.task_id].preferred_slot == a.slot_id
                            else 0.0
                        )
                    ),
                    obs.tasks[a.task_id].deadline,
                    a.task_id or "",
                    a.slot_id or "",
                )
            )
            return execs[0]
        # Urgent escalation.
        escs = [
            a
            for a in legal
            if a.kind == ActionKind.ESCALATE
            and obs.step
            >= obs.tasks[a.task_id].deadline
            - obs.tasks[a.task_id].escalation_lead_time
            - 1
        ]
        if escs:
            return escs[0]
        asks = [a for a in legal if a.kind == ActionKind.ASK]
        if asks:
            asks.sort(key=lambda a: (obs.queries[a.query_id].delay, a.query_id or ""))
            return asks[0]
        return Action(ActionKind.WAIT)


class SingleStepVoiBaseline:
    name = "single_step_voi_shield"

    def reset_state(self) -> None:
        pass

    def start_episode(self, obs: BeliefObs) -> None:
        pass

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        pass

    def end_episode(self) -> None:
        pass

    def select_action(self, obs: BeliefObs) -> Action:
        legal = obs.legal_actions()
        mask = safe_action_mask(obs, legal, mode="edf")
        safe = [a for a, ok in zip(legal, mask) if ok]
        if not safe:
            safe = legal
        best_a = safe[0]
        best_v = -1e18
        for a in safe:
            if a.kind == ActionKind.HOLD or a.kind == ActionKind.RELEASE:
                continue
            branches = simulate_action_belief(
                obs,
                a,
                contention_prob=0.5,
                reply_prob=0.5,
                factor_prior=0.5,
                invalidation_prob=0.0,
            )
            val = sum(
                p
                * (
                    r
                    + _heuristic_leaf_value(
                        no,
                        contention_prob=0.5,
                        reply_prob=0.5,
                        factor_prior=0.5,
                        invalidation_prob=0.0,
                    )
                )
                for p, no, r in branches
            )
            if val > best_v:
                best_v = val
                best_a = a
        return best_a


class _LookaheadCore:
    """Shared budgeted depth-2 lookahead engine for static and online-Bayes agents."""

    def __init__(self, *, depth: int = 2, top_k: int = 6, node_budget: int = 28) -> None:
        self.depth = depth
        self.top_k = top_k
        self.node_budget = node_budget
        self.last_nodes = 0

    def _plan(self, obs: BeliefObs, est: dict[str, float]) -> Action:
        self._nodes = 0
        cp = est["contention_prob"]
        rp = est["reply_prob"]
        fp = est["factor_prior"]
        ip = est["invalidation_prob"]

        legal = obs.legal_actions()
        mask = safe_action_mask(obs, legal, mode="edf")
        safe = [a for a, ok in zip(legal, mask) if ok]
        if not safe:
            safe = legal
        if len(safe) == 1:
            self.last_nodes = 1
            return safe[0]

        def score_action_1step(o: BeliefObs, a: Action) -> tuple[float, list]:
            branches = simulate_action_belief(
                o,
                a,
                contention_prob=cp,
                reply_prob=rp,
                factor_prior=fp,
                invalidation_prob=ip,
            )
            val = sum(
                p
                * (
                    r
                    + 0.98
                    * _heuristic_leaf_value(
                        no,
                        contention_prob=cp,
                        reply_prob=rp,
                        factor_prior=fp,
                        invalidation_prob=ip,
                    )
                )
                for p, no, r in branches
            )
            return val, branches

        def search(o: BeliefObs, d: int) -> float:
            self._nodes += 1
            if d <= 0 or o.step >= o.horizon or not o.active_tasks() or self._nodes >= self.node_budget:
                return _heuristic_leaf_value(
                    o, contention_prob=cp, reply_prob=rp, factor_prior=fp, invalidation_prob=ip
                )
            lg = o.legal_actions()
            mk = safe_action_mask(o, lg, mode="edf")
            sf = [a for a, ok in zip(lg, mk) if ok] or lg
            ranked = []
            for a in sf:
                v1, _ = score_action_1step(o, a)
                ranked.append((v1, a))
            ranked.sort(key=lambda x: -x[0])
            best = ranked[0][0]
            for _, a in ranked[: min(3, len(ranked))]:
                if self._nodes >= self.node_budget:
                    break
                branches = simulate_action_belief(
                    o, a, contention_prob=cp, reply_prob=rp, factor_prior=fp, invalidation_prob=ip
                )
                exp_v = sum(p * (r + 0.98 * search(no, d - 1)) for p, no, r in branches)
                if exp_v > best:
                    best = exp_v
            return best

        root_ranked = []
        for idx, a in enumerate(safe):
            v1, branches = score_action_1step(obs, a)
            root_ranked.append((v1, idx, a, branches))
        root_ranked.sort(key=lambda x: (-x[0], x[1]))

        best_a = root_ranked[0][2]
        best_v = -1e18
        for _, _, a, branches in root_ranked[: self.top_k]:
            if self._nodes >= self.node_budget and best_v > -1e17:
                break
            exp_v = sum(p * (r + 0.98 * search(no, self.depth - 1)) for p, no, r in branches)
            if exp_v > best_v:
                best_v = exp_v
                best_a = a
        self.last_nodes = self._nodes
        return best_a


class StaticLookaheadBaseline(_LookaheadCore):
    name = "static_lookahead"

    def __init__(self, *, depth: int = 2, top_k: int = 6, node_budget: int = 28) -> None:
        super().__init__(depth=depth, top_k=top_k, node_budget=node_budget)
        self._est = {
            "contention_prob": 0.5,
            "reply_prob": 0.5,
            "factor_prior": 0.5,
            "invalidation_prob": 0.0,
        }

    def reset_state(self) -> None:
        pass

    def start_episode(self, obs: BeliefObs) -> None:
        pass

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        pass

    def end_episode(self) -> None:
        pass

    def select_action(self, obs: BeliefObs) -> Action:
        return self._plan(obs, self._est)


class OnlineBayesLookaheadAgent(_LookaheadCore):
    name = "online_bayes_lookahead"

    def __init__(self, *, depth: int = 2, top_k: int = 6, node_budget: int = 28) -> None:
        super().__init__(depth=depth, top_k=top_k, node_budget=node_budget)
        self.estimator = OnlineDynamicsEstimator()

    def reset_state(self) -> None:
        self.estimator.reset()

    def start_episode(self, obs: BeliefObs) -> None:
        self.estimator.start_episode(obs)

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        self.estimator.update_from_events(obs_before, action, events, obs_after)

    def end_episode(self) -> None:
        self.estimator.end_episode()

    def select_action(self, obs: BeliefObs) -> Action:
        return self._plan(obs, self.estimator.point_estimates())
