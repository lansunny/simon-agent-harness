"""Exact conjugate Beta-Binomial BOCPD dynamics estimator.

Implements Adams & MacKay (2007) with truncated run-length distributions
``r in {0..R_max}`` independently for the four hidden environment rates:
``contention_prob``, ``reply_prob``, ``factor_prior``, ``invalidation_prob``.

Matches the exact mathematics and defaults of ``research/bocpd.py`` so
that online regime-shift tracking runs natively inside ``simon_harness``.
"""

from __future__ import annotations

import math
from typing import Any


def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    if not math.isfinite(m):
        return -1e30
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _betabinom_logpdf(
    s: float,
    f: float,
    alpha: list[float],
    beta: list[float],
) -> list[float]:
    """Exact log P(s successes, f failures | Beta(alpha, beta))."""
    n = s + f
    log_comb = math.lgamma(n + 1.0) - math.lgamma(s + 1.0) - math.lgamma(f + 1.0)
    out: list[float] = []
    for a, b in zip(alpha, beta):
        ab = a + b
        log_num = math.lgamma(a + s) + math.lgamma(b + f) - math.lgamma(ab + n)
        log_den = math.lgamma(a) + math.lgamma(b) - math.lgamma(ab)
        out.append(log_comb + log_num - log_den)
    return out


class ConjugateBetaBOCPD:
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
        self._w: list[float] = [1.0]
        self._alpha: list[float] = [self.alpha0]
        self._beta: list[float] = [self.beta0]
        self._prev_map_r: int = 0
        self._n_updates: int = 0

    def reset(self) -> None:
        self._w = [1.0]
        self._alpha = [self.alpha0]
        self._beta = [self.beta0]
        self._prev_map_r = 0
        self._n_updates = 0

    @property
    def mean(self) -> float:
        return sum(
            w * (a / (a + b))
            for w, a, b in zip(self._w, self._alpha, self._beta)
        )

    @property
    def std(self) -> float:
        means = [a / (a + b) for a, b in zip(self._alpha, self._beta)]
        mu = sum(w * m for w, m in zip(self._w, means))
        total_var = 0.0
        for w, a, b, m in zip(self._w, self._alpha, self._beta, means):
            s = a + b
            within = (a * b) / (s * s * (s + 1.0))
            between = (m - mu) ** 2
            total_var += w * (within + between)
        return math.sqrt(max(1e-8, total_var))

    @property
    def map_run_length(self) -> int:
        best_idx = 0
        best_val = self._w[0]
        for idx in range(1, len(self._w)):
            if self._w[idx] > best_val:
                best_val = self._w[idx]
                best_idx = idx
        return best_idx

    @property
    def changepoint_prob(self) -> float:
        return float(self._w[0])

    @property
    def num_updates(self) -> int:
        return int(self._n_updates)

    def update(self, successes: float, failures: float) -> bool:
        s = float(successes)
        f = float(failures)
        if s + f <= 0.0:
            return False

        log_pred = _betabinom_logpdf(s, f, self._alpha, self._beta)
        log_joint = [
            math.log(max(1e-300, w)) + lp
            for w, lp in zip(self._w, log_pred)
        ]

        h = self.hazard
        log_1mh = math.log(1.0 - h)
        log_growth = [lj + log_1mh for lj in log_joint]
        log_cp = _logsumexp(log_joint) + math.log(h)

        new_log_w = [log_cp] + log_growth
        new_alpha = [self.alpha0 + s] + [a + s for a in self._alpha]
        new_beta = [self.beta0 + f] + [b + f for b in self._beta]

        limit = self.r_max + 1
        if len(new_log_w) > limit:
            new_log_w = new_log_w[:limit]
            new_alpha = new_alpha[:limit]
            new_beta = new_beta[:limit]

        log_norm = _logsumexp(new_log_w)
        self._w = [math.exp(lw - log_norm) for lw in new_log_w]
        self._alpha = new_alpha
        self._beta = new_beta

        cur_map = self.map_run_length
        collapsed = self._prev_map_r >= 5 and cur_map <= 2
        self._prev_map_r = cur_map
        self._n_updates += 1
        return collapsed

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha0": self.alpha0,
            "beta0": self.beta0,
            "hazard": self.hazard,
            "r_max": self.r_max,
            "w": [float(x) for x in self._w],
            "alpha": [float(x) for x in self._alpha],
            "beta": [float(x) for x in self._beta],
            "prev_map_r": int(self._prev_map_r),
            "n_updates": int(self._n_updates),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConjugateBetaBOCPD":
        obj = cls(
            alpha0=float(data.get("alpha0", 1.0)),
            beta0=float(data.get("beta0", 1.0)),
            hazard=float(data.get("hazard", 1.0 / 35.0)),
            r_max=int(data.get("r_max", 60)),
        )
        w = [float(x) for x in (data.get("w") or [1.0])]
        alpha = [float(x) for x in (data.get("alpha") or [obj.alpha0])]
        beta = [float(x) for x in (data.get("beta") or [obj.beta0])]
        if w and len(w) == len(alpha) == len(beta):
            total = sum(w)
            if total > 0.0:
                obj._w = [x / total for x in w]
            else:
                obj._w = [1.0] + [0.0] * (len(w) - 1)
            obj._alpha = alpha
            obj._beta = beta
        obj._prev_map_r = int(data.get("prev_map_r", 0))
        obj._n_updates = int(data.get("n_updates", 0))
        return obj


class BOCPDDynamicsEstimator:
    """Exact conjugate BOCPD estimator over the 4 hidden environment rates."""

    def __init__(
        self,
        *,
        hazard_step: float = 1.0 / 60.0,
        hazard_ep: float = 1.0 / 25.0,
    ) -> None:
        self.hazard_step = float(hazard_step)
        self.hazard_ep = float(hazard_ep)
        self.contention = ConjugateBetaBOCPD(
            1.0, 3.0, hazard=self.hazard_step, r_max=60
        )
        self.reply = ConjugateBetaBOCPD(
            1.2, 1.2, hazard=self.hazard_ep, r_max=50
        )
        self.factor = ConjugateBetaBOCPD(
            1.2, 1.2, hazard=self.hazard_ep, r_max=50
        )
        self.invalidation = ConjugateBetaBOCPD(
            1.0, 4.0, hazard=self.hazard_ep, r_max=50
        )
        self.drift_events: int = 0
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

    # ------------------------------------------------------------------
    # Direct runtime observation helpers (used by SessionManager)
    # ------------------------------------------------------------------
    def observe_contention(self, taken: float, survived: float) -> bool:
        shifted = self.contention.update(taken, survived)
        if shifted:
            self.drift_events += 1
        return shifted

    def observe_reply(self, replied: float, missed: float) -> bool:
        shifted = self.reply.update(replied, missed)
        if shifted:
            self.drift_events += 1
        return shifted

    def observe_factor(self, positive: float, negative: float) -> bool:
        shifted = self.factor.update(positive, negative)
        if shifted:
            self.drift_events += 1
        return shifted

    def observe_invalidation(self, invalidated: float, preserved: float) -> bool:
        shifted = self.invalidation.update(invalidated, preserved)
        if shifted:
            self.drift_events += 1
        return shifted

    # ------------------------------------------------------------------
    # Episode-event helpers (compatible with DynamicWorld & DecisionState)
    # ------------------------------------------------------------------
    def start_episode(self, obs: Any) -> None:
        slots = getattr(obs, "slots", {}) or {}
        self._ep_factor_ids = {
            str(s.factor_id)
            for s in slots.values()
            if getattr(s, "factor_id", None) is not None
        }
        self._ep_invalidated.clear()

    def update_from_events(
        self,
        obs_before: Any,
        action: Any,
        events: list[Any] | tuple[Any, ...],
        obs_after: Any = None,
    ) -> None:
        del obs_after  # unused; kept for API parity with research/bocpd.py
        kind_raw = getattr(action, "kind", None)
        kind_val = str(getattr(kind_raw, "value", kind_raw) or "")
        slot_id = getattr(action, "slot_id", None)

        held_or_used_by_agent: set[str] = set()
        if kind_val in ("HOLD", "EXECUTE") and slot_id is not None:
            held_or_used_by_agent.add(str(slot_id))
        released_by_agent: set[str] = set()
        if kind_val == "RELEASE" and slot_id is not None:
            released_by_agent.add(str(slot_id))

        slot_status = getattr(obs_before, "slot_status", {}) or {}
        free_exposed: set[str] = {
            str(sid)
            for sid, st in slot_status.items()
            if st == "free" and str(sid) not in held_or_used_by_agent
        }
        free_exposed.update(released_by_agent)

        taken_slots: set[str] = set()
        replies_yes = 0
        replies_no = 0
        fact_yes = 0
        fact_no = 0

        for ev in events:
            ev_kind = str(getattr(ev, "kind", "") or "")
            detail = getattr(ev, "detail", {}) or {}
            if ev_kind in ("hold_expired", "hold_released"):
                sid = detail.get("slot_id")
                if sid:
                    free_exposed.add(str(sid))
            elif ev_kind in ("external_slot_taken", "slot_taken", "contention"):
                sid = detail.get("slot_id")
                if sid:
                    taken_slots.add(str(sid))
            elif ev_kind == "reply_received":
                replies_yes += 1
                if int(detail.get("value", 0)) == 1:
                    fact_yes += 1
                else:
                    fact_no += 1
            elif ev_kind == "reply_timeout":
                replies_no += 1
            elif ev_kind == "fact_invalidated":
                fid = str(detail.get("factor_id", ""))
                if fid:
                    self._ep_invalidated.add(fid)

        if free_exposed:
            succ = float(len(free_exposed & taken_slots))
            fail = float(len(free_exposed) - len(free_exposed & taken_slots))
            self.observe_contention(succ, fail)
        if replies_yes + replies_no > 0:
            self.observe_reply(float(replies_yes), float(replies_no))
        if fact_yes + fact_no > 0:
            self.observe_factor(float(fact_yes), float(fact_no))

    def end_episode(self) -> None:
        if not self._ep_factor_ids:
            return
        n_inv = float(len(self._ep_invalidated & self._ep_factor_ids))
        n_ok = float(len(self._ep_factor_ids)) - n_inv
        self.observe_invalidation(n_inv, n_ok)
        self._ep_invalidated.clear()

    # ------------------------------------------------------------------
    # Posterior queries
    # ------------------------------------------------------------------
    def point_estimates(self) -> dict[str, float]:
        return {
            "contention_prob": self.contention.mean,
            "reply_prob": self.reply.mean,
            "factor_prior": self.factor.mean,
            "invalidation_prob": self.invalidation.mean,
        }

    def epistemic_uncertainty(self) -> float:
        return 0.25 * (
            self.contention.std
            + self.reply.std
            + self.factor.std
            + self.invalidation.std
        )

    def risk_adjusted_estimates(self, z_scale: float = 0.75) -> dict[str, float]:
        z = float(z_scale)
        return {
            "contention_prob": min(
                0.95, self.contention.mean + z * self.contention.std
            ),
            "reply_prob": max(
                0.05, self.reply.mean - z * self.reply.std
            ),
            "factor_prior": max(
                0.05, self.factor.mean - z * self.factor.std
            ),
            "invalidation_prob": min(
                0.95, self.invalidation.mean + z * self.invalidation.std
            ),
        }

    def shift_gated_estimates(
        self,
        *,
        unc_thresh: float = 0.115,
        z_scale: float = 0.6,
    ) -> dict[str, float]:
        if self.epistemic_uncertainty() < unc_thresh:
            return self.point_estimates()
        z = float(z_scale)
        return {
            "contention_prob": self.contention.mean,
            "reply_prob": max(
                0.05, self.reply.mean - z * self.reply.std
            ),
            "factor_prior": max(
                0.05, self.factor.mean - z * self.factor.std
            ),
            "invalidation_prob": min(
                0.95, self.invalidation.mean + z * self.invalidation.std
            ),
        }

    def posterior_vector(self) -> list[float]:
        return [
            self.contention.mean,
            self.contention.std,
            self.reply.mean,
            self.reply.std,
            self.factor.mean,
            self.factor.std,
            self.invalidation.mean,
            self.invalidation.std,
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "estimates": {
                k: round(v, 4) for k, v in self.point_estimates().items()
            },
            "epistemic_uncertainty": round(self.epistemic_uncertainty(), 4),
            "drift_events": int(self.drift_events),
            "map_run_lengths": {
                "contention": self.contention.map_run_length,
                "reply": self.reply.map_run_length,
                "factor": self.factor.map_run_length,
                "invalidation": self.invalidation.map_run_length,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "hazard_step": self.hazard_step,
            "hazard_ep": self.hazard_ep,
            "drift_events": int(self.drift_events),
            "contention": self.contention.to_dict(),
            "reply": self.reply.to_dict(),
            "factor": self.factor.to_dict(),
            "invalidation": self.invalidation.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BOCPDDynamicsEstimator":
        if not isinstance(data, dict):
            return cls()
        obj = cls(
            hazard_step=float(data.get("hazard_step", 1.0 / 60.0)),
            hazard_ep=float(data.get("hazard_ep", 1.0 / 25.0)),
        )
        obj.drift_events = int(data.get("drift_events", 0))
        if isinstance(data.get("contention"), dict):
            obj.contention = ConjugateBetaBOCPD.from_dict(data["contention"])
        if isinstance(data.get("reply"), dict):
            obj.reply = ConjugateBetaBOCPD.from_dict(data["reply"])
        if isinstance(data.get("factor"), dict):
            obj.factor = ConjugateBetaBOCPD.from_dict(data["factor"])
        if isinstance(data.get("invalidation"), dict):
            obj.invalidation = ConjugateBetaBOCPD.from_dict(
                data["invalidation"]
            )
        return obj


__all__ = ["ConjugateBetaBOCPD", "BOCPDDynamicsEstimator"]
