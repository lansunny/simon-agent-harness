"""Exact conjugate Beta-Binomial Bayesian Online Changepoint Detection (BOCPD).

Implements Adams & MacKay (2007) with truncated run-length distributions
``r in {0..R_max}`` independently for each of the 4 hidden dynamics rates:
``contention_prob``, ``reply_prob``, ``factor_prior``, ``invalidation_prob``.

Key properties over heuristic Page-Hinkley forgetting:
- Exact Bayesian Model-Averaged (BMA) posterior mean across all run lengths.
- Exact mixture epistemic std (within-run variance + between-run disagreement),
  which spikes *immediately* upon observing a surprising batch.
- ``risk_adjusted_estimates(z_scale)`` shifts conservatively proportional to
  live epistemic uncertainty, automatically turning risk-averse during regime
  shifts and reverting smoothly to the exact BMA mean once locked in.
"""

from __future__ import annotations

import math

import numpy as np

from .scaled_env import Action, ActionKind, BeliefObs, StepEvent


def _logsumexp(xs: np.ndarray) -> float:
    m = float(np.max(xs))
    if not math.isfinite(m):
        return -1e30
    return m + math.log(float(np.sum(np.exp(xs - m))))


def _betabinom_logpdf(s: float, f: float, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Exact log P(s successes, f failures | Beta(alpha, beta))."""
    n = s + f
    log_comb = math.lgamma(n + 1.0) - math.lgamma(s + 1.0) - math.lgamma(f + 1.0)
    log_num = (
        np.array([math.lgamma(float(a) + s) for a in alpha], dtype=np.float64)
        + np.array([math.lgamma(float(b) + f) for b in beta], dtype=np.float64)
        - np.array([math.lgamma(float(a + b) + n) for a, b in zip(alpha, beta)], dtype=np.float64)
    )
    log_den = (
        np.array([math.lgamma(float(a)) for a in alpha], dtype=np.float64)
        + np.array([math.lgamma(float(b)) for b in beta], dtype=np.float64)
        - np.array([math.lgamma(float(a + b)) for a, b in zip(alpha, beta)], dtype=np.float64)
    )
    return log_comb + log_num - log_den


class _ConjugateBetaBOCPD:
    """Exact truncated Beta-Binomial BOCPD for a single Bernoulli rate."""

    def __init__(
        self,
        alpha0: float,
        beta0: float,
        *,
        hazard: float = 1.0 / 35.0,
        r_max: int = 60,
    ) -> None:
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.hazard = float(hazard)
        self.r_max = int(r_max)
        self.reset()

    def reset(self) -> None:
        self._w = np.array([1.0], dtype=np.float64)
        self._alpha = np.array([self.alpha0], dtype=np.float64)
        self._beta = np.array([self.beta0], dtype=np.float64)
        self._prev_map_r = 0
        self._n_updates = 0

    @property
    def mean(self) -> float:
        means = self._alpha / (self._alpha + self._beta)
        return float(np.dot(self._w, means))

    @property
    def std(self) -> float:
        s = self._alpha + self._beta
        means = self._alpha / s
        mu = float(np.dot(self._w, means))
        within = (self._alpha * self._beta) / (s * s * (s + 1.0))
        between = (means - mu) ** 2
        total_var = float(np.dot(self._w, within + between))
        return math.sqrt(max(1e-8, total_var))

    @property
    def map_run_length(self) -> int:
        return int(np.argmax(self._w))

    @property
    def changepoint_prob(self) -> float:
        return float(self._w[0])

    def update(self, successes: float, failures: float) -> bool:
        total = successes + failures
        if total <= 0.0:
            return False

        # 1. Exact predictive log-likelihood for each active run length.
        log_pred = _betabinom_logpdf(successes, failures, self._alpha, self._beta)
        log_w_prev = np.log(np.maximum(1e-300, self._w))
        log_joint = log_w_prev + log_pred

        # 2. Propagate with constant hazard rate h = P(r_t = 0 | r_{t-1}).
        h = self.hazard
        log_growth = log_joint + math.log(1.0 - h)
        log_cp = _logsumexp(log_joint) + math.log(h)

        # Build next run-length log weights (shifted by +1; index 0 is changepoint).
        new_log_w = np.empty(len(self._w) + 1, dtype=np.float64)
        new_log_w[0] = log_cp
        new_log_w[1:] = log_growth

        # Update conjugate Beta hyperparameters.
        new_alpha = np.empty(len(self._alpha) + 1, dtype=np.float64)
        new_beta = np.empty(len(self._beta) + 1, dtype=np.float64)
        new_alpha[0] = self.alpha0 + successes
        new_beta[0] = self.beta0 + failures
        new_alpha[1:] = self._alpha + successes
        new_beta[1:] = self._beta + failures

        # Truncate to r_max while preserving total mass cleanly.
        if len(new_log_w) > self.r_max + 1:
            new_log_w = new_log_w[: self.r_max + 1]
            new_alpha = new_alpha[: self.r_max + 1]
            new_beta = new_beta[: self.r_max + 1]

        log_norm = _logsumexp(new_log_w)
        self._w = np.exp(new_log_w - log_norm)
        self._alpha = new_alpha
        self._beta = new_beta

        # Detect a changepoint event when MAP run-length collapses to near 0 after running >= 5.
        cur_map = self.map_run_length
        collapsed = (self._prev_map_r >= 5 and cur_map <= 2)
        self._prev_map_r = cur_map
        self._n_updates += 1
        return collapsed


class BOCPDDynamicsEstimator:
    """Exact conjugate BOCPD estimator over the 4 hidden environment rates.

    Drop-in replacement for :class:`research.online_bayes.OnlineDynamicsEstimator`
    plus ``epistemic_uncertainty()`` and ``risk_adjusted_estimates(z_scale)``.
    """

    def __init__(self, *, hazard_step: float = 1.0 / 60.0, hazard_ep: float = 1.0 / 25.0) -> None:
        self.contention = _ConjugateBetaBOCPD(1.0, 3.0, hazard=hazard_step, r_max=60)
        self.reply = _ConjugateBetaBOCPD(1.2, 1.2, hazard=hazard_ep, r_max=50)
        self.factor = _ConjugateBetaBOCPD(1.2, 1.2, hazard=hazard_ep, r_max=50)
        self.invalidation = _ConjugateBetaBOCPD(1.0, 4.0, hazard=hazard_ep, r_max=50)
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

    def epistemic_uncertainty(self) -> float:
        return 0.25 * (
            self.contention.std + self.reply.std + self.factor.std + self.invalidation.std
        )

    def risk_adjusted_estimates(self, z_scale: float = 0.75) -> dict[str, float]:
        """Conservative estimates gated by live BOCPD epistemic uncertainty."""
        return {
            "contention_prob": min(0.95, self.contention.mean + z_scale * self.contention.std),
            "reply_prob": max(0.05, self.reply.mean - z_scale * self.reply.std),
            "factor_prior": max(0.05, self.factor.mean - z_scale * self.factor.std),
            "invalidation_prob": min(0.95, self.invalidation.mean + z_scale * self.invalidation.std),
        }

    def shift_gated_estimates(
        self,
        *,
        unc_thresh: float = 0.115,
        z_scale: float = 0.6,
    ) -> dict[str, float]:
        """Asymmetric shift-only risk gating.

        When epistemic uncertainty is low (< unc_thresh), returns the exact
        unbiased BMA mean. Only during active shift onset (>= unc_thresh) does
        it hedge fragile-hold hazards (reply/factor down, invalidation up),
        keeping contention_prob unbiased so it never triggers spurious holds.
        """
        if self.epistemic_uncertainty() < unc_thresh:
            return self.point_estimates()
        return {
            "contention_prob": self.contention.mean,
            "reply_prob": max(0.05, self.reply.mean - z_scale * self.reply.std),
            "factor_prior": max(0.05, self.factor.mean - z_scale * self.factor.std),
            "invalidation_prob": min(0.95, self.invalidation.mean + z_scale * self.invalidation.std),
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
