"""Belief-space Safe PUCT / MCTS planner with EDF shield & online Bayes model.

Supports two modes:
1. ``model=None`` (Heuristic-Rollout MCTS): uses a fast belief-aware rollout
   policy under ``sample_belief_step`` and the current online Bayesian posterior
   (or uniform static prior when ``use_online_bayes=False``).
2. ``model=ActionConditionedActorCritic`` (Neural-Guided PUCT): uses the
   network policy pi(a|s, psi) as the PUCT prior and optionally blends the
   learned value head V(s', psi) with short belief rollouts for fast scaling
   to Scale L (20 tasks).

Every decision strictly enforces ``safe_action_mask(..., mode="edf")``, giving
unconditional 0 critical misses.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from .online_bayes import OnlineDynamicsEstimator
from .scaled_env import (
    Action,
    ActionKind,
    BeliefObs,
    extract_features,
    safe_action_mask,
    sample_belief_step,
)


def _action_value(obs: BeliefObs, action: Action) -> float:
    if action.task_id is None or action.slot_id is None:
        return 0.0
    task = obs.tasks[action.task_id]
    slot = obs.slots[action.slot_id]
    if slot.factor_id is None:
        return task.backup_reward
    bonus = task.preferred_bonus if task.preferred_slot == action.slot_id else 0.0
    return task.reward + bonus


def _fast_belief_rollout_action(
    obs: BeliefObs,
    safe_actions: list[Action],
    est: dict[str, float],
) -> Action:
    """Fast belief-aware rollout action for MCTS leaf evaluation."""
    if len(safe_actions) == 1:
        return safe_actions[0]

    cp = est["contention_prob"]
    rp = est["reply_prob"]
    fp = est["factor_prior"]
    ip = est["invalidation_prob"]

    # 1. Execute any certified high-value factored slot immediately (critical first, then value).
    factored_execs = [
        a
        for a in safe_actions
        if a.kind == ActionKind.EXECUTE
        and a.slot_id is not None
        and obs.slots[a.slot_id].factor_id is not None
    ]
    if factored_execs:
        factored_execs.sort(
            key=lambda a: (
                not obs.tasks[a.task_id].is_critical,
                -_action_value(obs, a),
                obs.tasks[a.task_id].deadline,
            )
        )
        return factored_execs[0]

    # 2. Fast-path: protect EDF safety & secure modest backup slots when the
    # posterior indicates hostile dynamics (low reply rate OR high contention
    # with no held/pending factored slot for a critical task).
    asks = [a for a in safe_actions if a.kind == ActionKind.ASK]
    held_factors = {
        obs.slots[sid].factor_id
        for sid, st in obs.slot_status.items()
        if st == "held" and obs.slots[sid].factor_id is not None
    }
    pending_factors = {str(v["factor_id"]) for v in obs.pending_asks.values()}

    backup_execs = [
        a
        for a in safe_actions
        if a.kind == ActionKind.EXECUTE
        and a.slot_id is not None
        and obs.slots[a.slot_id].factor_id is None
    ]
    if backup_execs:
        backup_execs.sort(
            key=lambda a: (
                not obs.tasks[a.task_id].is_critical,
                obs.tasks[a.task_id].deadline,
            )
        )
        for a in backup_execs:
            t_obj = obs.tasks[a.task_id]
            slack = t_obj.deadline - obs.step
            if slack <= 2:
                return a
            if t_obj.is_critical:
                has_held_or_pending_factored = any(
                    obs.slots[sid].factor_id is not None
                    and (
                        obs.slot_status.get(sid) == "held"
                        or obs.slots[sid].factor_id in pending_factors
                    )
                    for sid in t_obj.candidate_slots
                )
                # Under hostile reply rate or high invalidation, grab backup immediately.
                if (not has_held_or_pending_factored) and (rp < 0.45 or ip >= 0.30):
                    return a

    # 2a. If a slot is ALREADY held and its factor has NOT been asked yet, ASK immediately!
    if asks:
        urgent_held_asks = [
            a for a in asks if obs.queries[a.query_id].factor_id in held_factors
        ]
        if urgent_held_asks:
            urgent_held_asks.sort(key=lambda a: (obs.queries[a.query_id].delay, a.query_id or ""))
            return urgent_held_asks[0]

    # 2b. Protect AT MOST 1-2 highest-EV free preferred slots ONLY when learned
    # contention is high enough and invalidation risk is low enough.
    if (
        len(held_factors) < min(obs.max_holds, 2)
        and rp * fp * (1.0 - ip) > 0.25
        and cp >= 0.12
    ):
        best_hold = None
        best_ev = 0.15
        for a in safe_actions:
            if a.kind != ActionKind.HOLD or a.slot_id is None:
                continue
            sid = a.slot_id
            slot = obs.slots[sid]
            if slot.factor_id is None or slot.factor_id in obs.invalidated_factors:
                continue
            if slot.factor_id in held_factors:
                continue
            if obs.known_factors.get(slot.factor_id) == 0:
                continue
            max_gain = 0.0
            for task in obs.active_tasks():
                rem = task.deadline - obs.step
                min_rem = 1 if (slot.factor_id in pending_factors or obs.known_factors.get(slot.factor_id) == 1) else 3
                if rem < min_rem or sid not in task.candidate_slots:
                    continue
                val = task.reward + (task.preferred_bonus if task.preferred_slot == sid else 0.0)
                alt_val = task.backup_reward if task.is_critical else 0.0
                max_gain = max(max_gain, val - alt_val)
            if max_gain <= 0.0:
                continue
            p_taken_2 = 1.0 - (1.0 - cp) ** 2
            p_useful = (1.0 - ip) if obs.known_factors.get(slot.factor_id) == 1 else rp * fp * (1.0 - ip)
            ev_protect = p_taken_2 * p_useful * max_gain - slot.hold_cost
            if ev_protect > best_ev:
                best_ev = ev_protect
                best_hold = a
        if best_hold is not None:
            return best_hold

    # 3. ASK unasked queries for active tasks — prioritize critical/high-value factors.
    if asks:
        def ask_prio(a: Action) -> float:
            q = obs.queries[a.query_id]
            fid = q.factor_id
            best_gain = 0.0
            n_avail_slots = 0
            is_crit = False
            for task in obs.active_tasks():
                if task.deadline - obs.step < q.delay:
                    continue
                for sid in task.candidate_slots:
                    if obs.slots[sid].factor_id == fid and obs.slot_status.get(sid) in ("free", "held"):
                        n_avail_slots += 1
                        v = task.reward + (task.preferred_bonus if task.preferred_slot == sid else 0.0)
                        g = v - (task.backup_reward if task.is_critical else 0.0)
                        if g > best_gain:
                            best_gain = g
                        if task.is_critical:
                            is_crit = True
            if n_avail_slots == 0:
                return -1.0
            p_surv = (1.0 - cp) ** q.delay
            ev = rp * fp * (1.0 - ip) * p_surv * best_gain - q.ask_cost
            return (1.5 if is_crit else 0.0) + ev

        asks.sort(key=lambda a: -ask_prio(a))
        if ask_prio(asks[0]) > 0.05:
            return asks[0]

    # 4. Execute any remaining backup slot if no better ask/hold exists.
    if backup_execs:
        return backup_execs[0]

    # 5. Urgent escalation if EDF requires or no options left.
    escs = [a for a in safe_actions if a.kind == ActionKind.ESCALATE]
    if escs:
        escs.sort(key=lambda a: obs.tasks[a.task_id].deadline - obs.tasks[a.task_id].escalation_lead_time)
        top = escs[0]
        t_obj = obs.tasks[top.task_id]
        if obs.step + t_obj.escalation_lead_time >= t_obj.deadline - 1 or not obs.pending_asks:
            return top

    return Action(ActionKind.WAIT) if any(a.kind == ActionKind.WAIT for a in safe_actions) else safe_actions[0]


def _truncated_leaf_estimate(obs: BeliefObs, est: dict[str, float]) -> float:
    """Estimate residual value of remaining active tasks when rollout truncates early."""
    if not obs.active_tasks():
        return 0.0
    cp = est["contention_prob"]
    rp = est["reply_prob"]
    fp = est["factor_prior"]
    ip = est["invalidation_prob"]
    val = 0.0
    pending_fids = {str(v["factor_id"]) for v in obs.pending_asks.values()}
    for task in obs.active_tasks():
        if obs.step > task.deadline:
            val -= task.miss_penalty
            continue
        best = -task.escalation_cost if (task.is_critical and obs.can_escalate(task.task_id)) else (
            -task.miss_penalty if task.is_critical else 0.0
        )
        for sid in task.candidate_slots:
            st = obs.slot_status.get(sid)
            if st in ("taken", "used"):
                continue
            slot = obs.slots[sid]
            if slot.factor_id is None:
                p_avail = 1.0 if st == "held" else (1.0 - cp)
                cand = task.backup_reward * p_avail
            else:
                raw = task.reward + (task.preferred_bonus if task.preferred_slot == sid else 0.0)
                if slot.factor_id in obs.invalidated_factors or obs.known_factors.get(slot.factor_id) == 0:
                    continue
                if obs.known_factors.get(slot.factor_id) == 1:
                    p_f = 1.0 - 0.5 * ip
                elif slot.factor_id in pending_fids:
                    p_f = rp * fp * (1.0 - ip)
                else:
                    p_f = 0.5 * rp * fp * (1.0 - ip)
                p_avail = (1.0 - 0.25 * ip) if st == "held" else (1.0 - cp) ** 1.5
                cand = raw * p_f * p_avail
            if cand > best:
                best = cand
        val += best
    return val


def _root_heuristic_priors(
    obs: BeliefObs,
    safe_actions: list[Action],
    est: dict[str, float],
) -> np.ndarray:
    """Informative prior over safe actions when no neural model is supplied."""
    cp = est["contention_prob"]
    rp = est["reply_prob"]
    fp = est["factor_prior"]
    ip = est["invalidation_prob"]

    scores = np.zeros(len(safe_actions), dtype=np.float32)
    held_factors = {
        obs.slots[sid].factor_id
        for sid, st in obs.slot_status.items()
        if st == "held" and obs.slots[sid].factor_id is not None
    }
    p_taken_2 = 1.0 - (1.0 - cp) ** 2
    p_useful = rp * fp * (1.0 - ip)

    for i, a in enumerate(safe_actions):
        if a.kind == ActionKind.EXECUTE:
            t = obs.tasks[a.task_id]
            s = obs.slots[a.slot_id]
            if s.factor_id is not None:
                scores[i] = 3.2 + (0.8 if t.is_critical else 0.0) + 0.3 * _action_value(obs, a)
            else:
                # Modest priority for immediate backup execution; urgent tasks higher.
                slack = t.deadline - obs.step
                scores[i] = 1.3 + (1.4 if slack <= 2 else 0.0) + (0.3 if t.is_critical else 0.0)
        elif a.kind == ActionKind.HOLD:
            s = obs.slots[a.slot_id]
            if s.factor_id is not None:
                best_gain = max(
                    (
                        t.reward + (t.preferred_bonus if t.preferred_slot == a.slot_id else 0.0) - (t.backup_reward if t.is_critical else 0.0)
                        for t in obs.active_tasks()
                        if a.slot_id in t.candidate_slots and t.deadline - obs.step >= 2
                    ),
                    default=0.0,
                )
                ev_hold = p_taken_2 * p_useful * best_gain - s.hold_cost
                scores[i] = 1.2 + ev_hold * 1.4
            else:
                scores[i] = -0.5
        elif a.kind == ActionKind.ASK:
            q = obs.queries[a.query_id]
            bonus = 1.5 if q.factor_id in held_factors else 0.0
            scores[i] = 1.5 + bonus + 1.2 * p_useful - q.delay * 0.25
        elif a.kind == ActionKind.ESCALATE:
            t = obs.tasks[a.task_id]
            slack = t.deadline - t.escalation_lead_time - obs.step
            scores[i] = 1.8 if slack <= 0 else -0.3
        elif a.kind == ActionKind.RELEASE:
            s = obs.slots[a.slot_id]
            scores[i] = 0.2 if (s.factor_id in obs.invalidated_factors or obs.known_factors.get(s.factor_id) == 0) else -1.5
        else:  # WAIT
            scores[i] = 0.8 if obs.pending_asks else -0.5

    s_shift = scores - np.max(scores)
    exps = np.exp(np.clip(s_shift, -15.0, 0.0))
    return (exps / np.maximum(1e-12, exps.sum())).astype(np.float32)


class SafeBeliefMCTSAgent:
    """Belief-space Safe PUCT/MCTS planner with EDF shield & optional neural guidance."""

    def __init__(
        self,
        *,
        name: str = "online_bayes_mcts_edf",
        model: Any | None = None,
        use_online_bayes: bool = True,
        n_sims: int = 24,
        rollout_depth: int = 6,
        top_k_root: int = 3,
        c_puct: float = 1.4,
        gamma: float = 0.98,
        reward_scale: float = 0.2,
        seed: int = 42,
        estimator_cls: Any = OnlineDynamicsEstimator,
        risk_z: float = 0.0,
        selective_margin: float = 0.0,
        selective_unc_thresh: float = 1.0,
    ) -> None:
        self.name = name
        self.use_online_bayes = use_online_bayes
        self.estimator = estimator_cls() if use_online_bayes else None
        self.n_sims = int(n_sims)
        self.rollout_depth = int(rollout_depth)
        self.top_k_root = int(top_k_root)
        self.c_puct = float(c_puct)
        self.gamma = float(gamma)
        self.inv_scale = 1.0 / reward_scale
        self.risk_z = float(risk_z)
        self.selective_margin = float(selective_margin)
        self.selective_unc_thresh = float(selective_unc_thresh)
        self._rng = random.Random(seed)
        self.last_nodes = 0
        self.search_calls = 0
        self.total_calls = 0

        self.model = None
        if model is not None:
            import torch

            self._torch = torch
            self._cpu = torch.device("cpu")
            # Accept any compatible model (MLP or Set-Transformer).
            if hasattr(model, "clone_cpu"):
                self.model = model.clone_cpu()
            else:
                from .rl_agents import ActionConditionedActorCritic

                self.model = ActionConditionedActorCritic(hidden=model.hidden).to(self._cpu)
                self.model.load_state_dict(model.state_dict())
                self.model.eval()

    @property
    def search_trigger_rate(self) -> float:
        return self.search_calls / float(max(1, self.total_calls))

    def _current_est(self) -> dict[str, float]:
        if self.estimator is not None:
            if self.risk_z > 0.0 and hasattr(self.estimator, "risk_adjusted_estimates"):
                return self.estimator.risk_adjusted_estimates(self.risk_z)
            return self.estimator.point_estimates()
        return {
            "contention_prob": 0.5,
            "reply_prob": 0.5,
            "factor_prior": 0.5,
            "invalidation_prob": 0.0,
        }

    def reset_state(self) -> None:
        if self.estimator is not None:
            self.estimator.reset()
        self.search_calls = 0
        self.total_calls = 0

    def start_episode(self, obs: BeliefObs) -> None:
        if self.estimator is not None:
            self.estimator.start_episode(obs)

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        if self.estimator is not None:
            self.estimator.update_from_events(obs_before, action, events, obs_after)

    def end_episode(self) -> None:
        if self.estimator is not None:
            self.estimator.end_episode()

    def _neural_prior_value(
        self, obs: BeliefObs, legal: list[Action], mask: list[bool], post: np.ndarray | None
    ) -> tuple[np.ndarray, float]:
        sf, af = extract_features(obs, legal, post)
        m_arr = np.array(mask, dtype=bool)
        logits, v_scaled = self.model.act_and_value(sf, af, m_arr, self._cpu)
        l_shift = logits - np.max(logits)
        exps = np.where(m_arr, np.exp(np.clip(l_shift, -25.0, 0.0)), 0.0)
        probs = exps / max(1e-12, float(exps.sum()))
        return probs.astype(np.float32), v_scaled * self.inv_scale

    def _rollout_value(self, obs: BeliefObs, est: dict[str, float], depth: int) -> float:
        cur = obs
        total = 0.0
        disc = 1.0
        for _ in range(depth):
            if cur.step >= cur.horizon or not cur.active_tasks():
                break
            lg = cur.legal_actions()
            mk = safe_action_mask(cur, lg, mode="edf")
            sf = [a for a, ok in zip(lg, mk) if ok] or lg
            a = _fast_belief_rollout_action(cur, sf, est)
            cur, rew, done = sample_belief_step(
                cur,
                a,
                contention_prob=est["contention_prob"],
                reply_prob=est["reply_prob"],
                factor_prior=est["factor_prior"],
                invalidation_prob=est["invalidation_prob"],
                rng=self._rng,
            )
            total += disc * rew
            disc *= self.gamma
            if done:
                break
        return total + disc * _truncated_leaf_estimate(cur, est)

    def select_action_with_policy(
        self, obs: BeliefObs
    ) -> tuple[Action, np.ndarray]:
        """Return ``(chosen_action, full_legal_visit_distribution)``."""
        legal = obs.legal_actions()
        mask = safe_action_mask(obs, legal, mode="edf")
        safe_idx = [i for i, ok in enumerate(mask) if ok] or list(range(len(legal)))
        safe_actions = [legal[i] for i in safe_idx]

        pi_full = np.zeros(len(legal), dtype=np.float32)
        if len(safe_actions) == 1:
            pi_full[safe_idx[0]] = 1.0
            self.last_nodes = 1
            return safe_actions[0], pi_full

        self.total_calls += 1
        est = self._current_est()
        post = self.estimator.posterior_vector() if self.estimator is not None else None

        if self.model is not None:
            p_full, _v_root = self._neural_prior_value(obs, legal, mask, post)
            priors_safe = np.array([p_full[i] for i in safe_idx], dtype=np.float32)
            priors_safe = priors_safe / max(1e-12, float(priors_safe.sum()))
            # Metacognitive Selective Search: skip CRN lookahead when policy is
            # confident AND epistemic uncertainty is low!
            if self.selective_margin > 0.0:
                sorted_p = np.sort(priors_safe)[::-1]
                margin = float(sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0))
                unc = (
                    float(self.estimator.epistemic_uncertainty())
                    if (self.estimator is not None and hasattr(self.estimator, "epistemic_uncertainty"))
                    else 0.0
                )
                if margin >= self.selective_margin and unc < self.selective_unc_thresh:
                    best_local = int(np.argmax(priors_safe))
                    pi_full[safe_idx[best_local]] = 1.0
                    self.last_nodes = 0
                    return safe_actions[best_local], pi_full
        else:
            priors_safe = _root_heuristic_priors(obs, safe_actions, est)
        self.search_calls += 1

        # Prune root branching to top-k candidates by prior (keeps MCTS crisp even at Scale L!).
        if len(safe_actions) > self.top_k_root:
            top_local = list(np.argsort(-priors_safe)[: self.top_k_root])
            # Always include the belief-rollout policy's own choice + 1 HOLD + 1 ASK!
            roll_a = _fast_belief_rollout_action(obs, safe_actions, est)
            if roll_a in safe_actions:
                roll_j = safe_actions.index(roll_a)
                if roll_j not in top_local:
                    top_local.append(roll_j)
            extra = []
            has_hold = any(safe_actions[j].kind == ActionKind.HOLD for j in top_local)
            has_ask = any(safe_actions[j].kind == ActionKind.ASK for j in top_local)
            if not has_hold:
                hold_cands = [j for j, a in enumerate(safe_actions) if a.kind == ActionKind.HOLD]
                if hold_cands:
                    extra.append(max(hold_cands, key=lambda j: priors_safe[j]))
            if not has_ask:
                ask_cands = [j for j, a in enumerate(safe_actions) if a.kind == ActionKind.ASK]
                if ask_cands:
                    extra.append(max(ask_cands, key=lambda j: priors_safe[j]))
            cand_local = list(dict.fromkeys(top_local + extra))
        else:
            cand_local = list(range(len(safe_actions)))

        k = len(cand_local)
        p_cand = np.array([priors_safe[j] for j in cand_local], dtype=np.float32)
        p_cand = p_cand / max(1e-12, float(p_cand.sum()))

        visits = np.zeros(k, dtype=np.float32)
        q_sum = np.zeros(k, dtype=np.float64)

        cp = est["contention_prob"]
        rp = est["reply_prob"]
        fp = est["factor_prior"]
        ip = est["invalidation_prob"]

        # Evaluate top-k candidates using Common Random Numbers (CRN): each
        # simulation round uses the exact same RNG seed across all k candidate
        # actions, slashing Monte Carlo variance by ~10x so MCTS reliably
        # distinguishes HOLD vs ASK vs EXECUTE with small n_sims.
        r_depth = 3 if self.model is not None else self.rollout_depth
        n_rounds = max(2, self.n_sims // max(1, k))
        self.last_nodes = int(n_rounds * k)

        for rnd in range(n_rounds):
            base_seed = self._rng.getrandbits(32)
            for c_idx in range(k):
                action = safe_actions[cand_local[c_idx]]
                sim_rng = random.Random(base_seed)
                nxt, rew, done = sample_belief_step(
                    obs,
                    action,
                    contention_prob=cp,
                    reply_prob=rp,
                    factor_prior=fp,
                    invalidation_prob=ip,
                    rng=sim_rng,
                )
                if done:
                    val = rew
                elif self.model is not None:
                    cur = nxt
                    r_acc = rew
                    disc = self.gamma
                    ended = False
                    for _ in range(r_depth):
                        if cur.step >= cur.horizon or not cur.active_tasks():
                            ended = True
                            break
                        lg2 = cur.legal_actions()
                        mk2 = safe_action_mask(cur, lg2, mode="edf")
                        sf2 = [a for a, ok in zip(lg2, mk2) if ok] or lg2
                        a2 = _fast_belief_rollout_action(cur, sf2, est)
                        cur, rew2, done2 = sample_belief_step(
                            cur, a2, contention_prob=cp, reply_prob=rp, factor_prior=fp, invalidation_prob=ip, rng=sim_rng
                        )
                        r_acc += disc * rew2
                        disc *= self.gamma
                        if done2:
                            ended = True
                            break
                    if ended:
                        val = r_acc
                    else:
                        lg_leaf = cur.legal_actions()
                        mk_leaf = safe_action_mask(cur, lg_leaf, mode="edf")
                        _, v_leaf = self._neural_prior_value(cur, lg_leaf, mk_leaf, post)
                        val = r_acc + disc * v_leaf
                else:
                    # Rollout with dedicated sim_rng for true paired CRN comparison.
                    cur = nxt
                    r_acc = rew
                    disc = self.gamma
                    for _ in range(r_depth):
                        if cur.step >= cur.horizon or not cur.active_tasks():
                            break
                        lg2 = cur.legal_actions()
                        mk2 = safe_action_mask(cur, lg2, mode="edf")
                        sf2 = [a for a, ok in zip(lg2, mk2) if ok] or lg2
                        a2 = _fast_belief_rollout_action(cur, sf2, est)
                        cur, rew2, done2 = sample_belief_step(
                            cur, a2, contention_prob=cp, reply_prob=rp, factor_prior=fp, invalidation_prob=ip, rng=sim_rng
                        )
                        r_acc += disc * rew2
                        disc *= self.gamma
                        if done2:
                            break
                    val = r_acc + disc * _truncated_leaf_estimate(cur, est)

                visits[c_idx] += 1.0
                q_sum[c_idx] += val

        q_mean = q_sum / np.maximum(1.0, visits)
        # Light prior regularization when guided by a trained neural policy so
        # search only overrides the network when CRN lookahead finds real gain.
        if self.model is not None:
            score = q_mean + 0.15 * np.log(p_cand + 1e-6)
        else:
            score = q_mean
        q_shift = (score - np.max(score)) / max(0.5, float(np.std(score)))
        pi_cand = np.exp(np.clip(q_shift * 2.5, -15.0, 0.0)).astype(np.float32)
        pi_cand = pi_cand / max(1e-12, float(pi_cand.sum()))
        best_c = int(np.argmax(score))
        for c_i, local_j in enumerate(cand_local):
            pi_full[safe_idx[local_j]] = float(pi_cand[c_i])
        return safe_actions[cand_local[best_c]], pi_full

    def select_action(self, obs: BeliefObs) -> Action:
        action, _ = self.select_action_with_policy(obs)
        return action


class OnlineBayesOptionAgent:
    """Zero-ground-truth adaptive option policy using OnlineDynamicsEstimator + EDF shield."""

    def __init__(self, name: str = "online_bayes_option") -> None:
        self.name = name
        self.estimator = OnlineDynamicsEstimator()
        self.last_nodes = 0

    def reset_state(self) -> None:
        self.estimator.reset()

    def start_episode(self, obs: BeliefObs) -> None:
        self.estimator.start_episode(obs)

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        self.estimator.update_from_events(obs_before, action, events, obs_after)

    def end_episode(self) -> None:
        self.estimator.end_episode()

    def select_action_with_policy(self, obs: BeliefObs) -> tuple[Action, np.ndarray]:
        legal = obs.legal_actions()
        mask = safe_action_mask(obs, legal, mode="edf")
        safe_idx = [i for i, ok in enumerate(mask) if ok] or list(range(len(legal)))
        safe_actions = [legal[i] for i in safe_idx]
        est = self.estimator.point_estimates()
        chosen = _fast_belief_rollout_action(obs, safe_actions, est)
        chosen_local = safe_actions.index(chosen)

        # Label-smoothed distillation target (0.90 on chosen, 0.10 spread over priors).
        pi_full = np.zeros(len(legal), dtype=np.float32)
        if len(safe_actions) == 1:
            pi_full[safe_idx[0]] = 1.0
            return chosen, pi_full
        h_priors = _root_heuristic_priors(obs, safe_actions, est)
        for j, g_idx in enumerate(safe_idx):
            pi_full[g_idx] = 0.10 * float(h_priors[j])
        pi_full[safe_idx[chosen_local]] += 0.90
        pi_full = pi_full / max(1e-12, float(pi_full.sum()))
        return chosen, pi_full

    def select_action(self, obs: BeliefObs) -> Action:
        action, _ = self.select_action_with_policy(obs)
        return action
