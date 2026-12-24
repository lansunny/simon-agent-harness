"""Risk-Guarded Time-Aware VOI (Safe-VOI) scheduling benchmark.

Synthetic partial-observability decision problem.  Decision belief
(``priors`` / ``replies`` estimates) is cleanly separated from the case's
true dynamics through :func:`select_safe_voi` and
:func:`evaluate_policy_action`.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

REGIMES = ("tight_critical", "moderate_critical", "prehold_enabled")
BASE_SEEDS = {
    "tight_critical": 4100,
    "moderate_critical": 5100,
    "prehold_enabled": 6100,
}
N_PER_REGIME = 128

PARTS = ((0, 1), (2, 3), (4, 5))
PRIOR_CHOICES = (0.2, 0.35, 0.5, 0.65, 0.8)
DELAY_CHOICES = (0, 1, 2)
REPLY_CHOICES = (0.35, 0.6, 0.9)
DEADLINE_CHOICES = (0, 1, 2, 2, 2, 3)

POLICIES = (
    "skip",
    "entropy_reply",
    "max_single_voi",
    "instant_voi",
    "timed_voi_unconstrained",
    "voi_plus_risk_filter",
    "safe_voi_pruned",
)
BASELINES = POLICIES[:-1]
PLAN_COUNTERS = (
    "full_scored",
    "global_skip_scored",
    "component_cached_scored",
    "safe_voi_pruned_scored",
)

UB_TOL = 1e-9
PRUNE_TOL = 1e-9
SCORE_TOL = 1e-9
DECOMP_TOL = 1e-9
TIE_TOL = 1e-12


class SafeVoiCase:
    """One deterministic synthetic Safe-VOI scheduling instance."""

    def __init__(self, seed: int, regime: str):
        if regime not in REGIMES:
            raise ValueError(f"unknown regime: {regime!r}")
        self.seed = int(seed)
        self.regime = regime
        r = random.Random(self.seed)

        # Six independent hidden binary factors and their priors.
        self.priors = tuple(r.choice(PRIOR_CHOICES) for _ in range(6))
        # Six binary queries q=0..5 revealing factor q.
        self.delays = tuple(r.choice(DELAY_CHOICES) for _ in range(6))
        self.replies = tuple(r.choice(REPLY_CHOICES) for _ in range(6))

        if regime == "tight_critical":
            self.crit_deadline = r.choice((0, 1))
            self.prehold = False
        elif regime == "moderate_critical":
            self.crit_deadline = r.choice((1, 2))
            self.prehold = False
        else:
            self.crit_deadline = r.choice((0, 1))
            self.prehold = True

        self.parts = PARTS
        self.crit_slot = 7  # in component (0, 1), disjoint from slots {0, 1, 2}
        self.is_critical = tuple(j == 0 for j in range(6))

        # Task 0 is the critical irreversible task; its option is fixed and
        # handled separately from ordinary hidden-factor options.
        self.options = {0: ()}
        for j in range(1, 6):
            g = j // 2
            av = r.sample(range(3), 2)
            opts = []
            for a in (0, 1):
                slot = g * 8 + av[a]
                factor = r.choice((g, (g + 1) % 6, j))
                match_sign = a
                deadline = r.choice(DEADLINE_CHOICES)
                opts.append((slot, factor, match_sign, deadline))
            self.options[j] = tuple(opts)
        self.options = {j: self.options[j] for j in range(6)}

        # Ordinary (non-critical) tasks belonging to each resource component.
        self.ordinary_by_part = tuple(
            tuple(j for j in PARTS[g] if j != 0) for g in range(3)
        )

    # ------------------------------------------------------------------
    # Case semantics
    # ------------------------------------------------------------------
    def critical_available(self, t: int) -> bool:
        return bool(self.prehold or t <= self.crit_deadline)

    def critical_reward(self, t: int) -> float:
        return 1.0 if self.critical_available(t) else 0.0

    def worst_case_critical(self, q: int, est_reply=None) -> int:
        replies = self.replies if est_reply is None else est_reply
        t_reply = self.delays[q]
        t_miss = t_reply + 1
        r = replies[q]
        ok = (
            self.prehold
            or t_miss <= self.crit_deadline
            or (t_reply <= self.crit_deadline and r == 1.0)
        )
        return 1 if ok else 0

    def option_reward(self, opt, q: int, ans: int, priors=None) -> float:
        _slot, f, sign, _dl = opt
        if q == f:
            return 1.0 if sign == ans else 0.0
        prior_vector = self.priors if priors is None else priors
        return prior_vector[f] if sign == 1 else 1.0 - prior_vector[f]

    def part_affected_at(self, part: int, t: int, q: int) -> bool:
        if q < 0:
            return False
        for j in self.ordinary_by_part[part]:
            for _slot, f, _sign, dl in self.options[j]:
                if f == q and dl >= t:
                    return True
        return False

    def query_active(self, q: int) -> bool:
        """True iff any ordinary option references factor q."""
        for j in range(1, 6):
            for _slot, f, _sign, _dl in self.options[j]:
                if f == q:
                    return True
        return False

    def component_value(
        self, part: int, t: int, q: int, ans: int, priors=None
    ) -> float:
        """Exact ordinary-task value for one resource component."""
        tasks = self.ordinary_by_part[part]

        def rec(idx: int, used_mask: int, total: float) -> float:
            if idx == len(tasks):
                return total
            j = tasks[idx]
            best = rec(idx + 1, used_mask, total)  # leave task unbooked
            for opt in self.options[j]:
                slot, _f, _sign, dl = opt
                if dl < t:
                    continue
                bit = 1 << slot
                if used_mask & bit:
                    continue
                cand = rec(
                    idx + 1,
                    used_mask | bit,
                    total + self.option_reward(opt, q, ans, priors),
                )
                if cand > best:
                    best = cand
            return best

        return float(rec(0, 0, 0.0))


def worst_case_critical(case: SafeVoiCase, q: int, est_reply=None) -> int:
    """Deterministic critical-safety gate; nonresponse is possible unless r == 1."""
    if isinstance(case, int) and not isinstance(case, bool) and isinstance(q, SafeVoiCase):
        case, q = q, case
    return case.worst_case_critical(q, est_reply=est_reply)


def entropy_binary(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


binary_entropy = entropy_binary


# ----------------------------------------------------------------------
# Cached component-plan evaluation primitives
# ----------------------------------------------------------------------
def _bump(stats, counter) -> None:
    if stats is not None and counter is not None:
        stats[counter] = stats.get(counter, 0) + 1


def component_plan(
    case: SafeVoiCase,
    part: int,
    t: int,
    q: int,
    ans: int,
    cache=None,
    stats=None,
    counter=None,
    priors=None,
) -> float:
    """Return val(part, t, q, ans) with component-level caching.

    Components untouched by factor q at time t reuse val(part, t, -1, -1).
    """
    if q != -1 and not case.part_affected_at(part, t, q):
        q, ans = -1, -1
    key = (
        (part, t, q, ans)
        if priors is None
        else (part, t, q, ans, tuple(priors))
    )
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached
    value = case.component_value(part, t, q, ans, priors)
    _bump(stats, counter)
    if cache is not None:
        cache[key] = value
    return value


def info_value(
    case: SafeVoiCase,
    t: int,
    q: int,
    ans: int,
    cache=None,
    stats=None,
    counter=None,
    priors=None,
) -> float:
    total = case.critical_reward(t)
    for part in range(3):
        total += component_plan(
            case, part, t, q, ans, cache, stats, counter, priors
        )
    return total


def noinfo_value(
    case: SafeVoiCase,
    t: int,
    cache=None,
    stats=None,
    counter=None,
    priors=None,
) -> float:
    return info_value(case, t, -1, -1, cache, stats, counter, priors)


def skip_score(
    case: SafeVoiCase,
    cache=None,
    stats=None,
    counter=None,
    priors=None,
) -> float:
    return noinfo_value(case, 0, cache, stats, counter, priors)


def query_score(
    case: SafeVoiCase,
    q: int,
    cache=None,
    stats=None,
    counter=None,
    t_reply=None,
    t_miss=None,
    priors=None,
    replies=None,
) -> float:
    """Exact expected total tasks for asking query q."""
    if t_reply is None:
        t_reply = case.delays[q]
    if t_miss is None:
        t_miss = case.delays[q] + 1
    r = case.replies[q] if replies is None else replies[q]
    p = case.priors[q] if priors is None else priors[q]
    v_miss = noinfo_value(case, t_miss, cache, stats, counter, priors)
    v0 = info_value(case, t_reply, q, 0, cache, stats, counter, priors)
    v1 = info_value(case, t_reply, q, 1, cache, stats, counter, priors)
    return (1.0 - r) * v_miss + r * ((1.0 - p) * v0 + p * v1)


def breadth(case: SafeVoiCase, q: int, t_reply: int) -> int:
    jobs = {0: set(), 1: set()}
    slots = {0: set(), 1: set()}
    for j in range(1, 6):
        for slot, f, sign, dl in case.options[j]:
            if f == q and dl >= t_reply:
                jobs[sign].add(j)
                slots[sign].add(slot)
    return sum(min(len(jobs[s]), len(slots[s])) for s in (0, 1))


def upper_bound(
    case: SafeVoiCase,
    q: int,
    cache=None,
    stats=None,
    counter=None,
    priors=None,
    replies=None,
) -> float:
    t_reply = case.delays[q]
    t_miss = t_reply + 1
    r = case.replies[q] if replies is None else replies[q]
    p = case.priors[q] if priors is None else priors[q]
    v_miss = noinfo_value(case, t_miss, cache, stats, counter, priors)
    v_rep = noinfo_value(case, t_reply, cache, stats, counter, priors)
    b = breadth(case, q, t_reply)
    return (1.0 - r) * v_miss + r * (v_rep + p * (1.0 - p) * b)


# ----------------------------------------------------------------------
# Action selection helpers
# ----------------------------------------------------------------------
def _is_better(score: float, action: int, best_score: float, best_action: int) -> bool:
    if score > best_score + TIE_TOL:
        return True
    if score < best_score - TIE_TOL:
        return False
    return action < best_action


def expected_critical(case: SafeVoiCase, action: int, replies=None) -> float:
    """Expected critical-task reward for a chosen action (0=skip, q+1=query)."""
    if action == 0:
        return case.critical_reward(0)
    q = action - 1
    reply_vector = case.replies if replies is None else replies
    r = reply_vector[q]
    t_reply = case.delays[q]
    t_miss = t_reply + 1
    avail_reply = 1.0 if case.critical_available(t_reply) else 0.0
    avail_miss = 1.0 if case.critical_available(t_miss) else 0.0
    return (1.0 - r) * avail_miss + r * avail_reply


def worst_case_critical_action(
    case: SafeVoiCase, action: int, est_reply=None
) -> int:
    if action == 0:
        return 1
    return worst_case_critical(case, action - 1, est_reply)


def _resolve_belief(case: SafeVoiCase, est_p=None, est_reply=None):
    if est_p is None:
        priors = tuple(case.priors)
    else:
        priors = tuple(float(x) for x in est_p)
        if len(priors) != 6 or any(not (0.0 <= x <= 1.0) for x in priors):
            raise ValueError("est_p must contain six probabilities in [0, 1]")
    if est_reply is None:
        replies = tuple(case.replies)
    else:
        replies = tuple(float(x) for x in est_reply)
        if len(replies) != 6 or any(not (0.0 <= x <= 1.0) for x in replies):
            raise ValueError("est_reply must contain six probabilities in [0, 1]")
    return priors, replies


def _select_safe_voi_core(
    case: SafeVoiCase,
    priors_override=None,
    replies_override=None,
    cache=None,
    stats=None,
    counter=None,
) -> dict:
    if counter is None:
        counter = "safe_voi_pruned_scored"
    if cache is None:
        cache = {}
    priors_arg = (
        None if priors_override is None else tuple(priors_override)
    )
    replies_arg = (
        None if replies_override is None else tuple(replies_override)
    )
    effective_replies = (
        tuple(case.replies) if replies_arg is None else replies_arg
    )

    best_action = 0
    best_score = skip_score(case, cache, stats, counter, priors=priors_arg)

    # Stage 1: worst-case critical safety gate (skip is always kept).
    # The gate uses belief replies in the conservative deadline rule.
    safe_queries = [
        q
        for q in range(6)
        if worst_case_critical(case, q, effective_replies) == 1
    ]

    # Stage 2: certified upper bounds and sorted exact evaluation.
    bounds = {}
    for q in safe_queries:
        bounds[q] = upper_bound(
            case,
            q,
            cache,
            stats,
            counter,
            priors=priors_arg,
            replies=replies_arg,
        )
    order = sorted(safe_queries, key=lambda q: (-bounds[q], q))

    evaluated = []
    pruned = []
    for q in order:
        if bounds[q] + PRUNE_TOL < best_score:
            pruned.append(q)
            continue
        evaluated.append(q)
        q_score = query_score(
            case,
            q,
            cache,
            stats,
            counter,
            priors=priors_arg,
            replies=replies_arg,
        )
        if _is_better(q_score, q + 1, best_score, best_action):
            best_action = q + 1
            best_score = q_score

    return {
        "action": best_action,
        "predicted_score": best_score,
        "bounds": bounds,
        "safe_queries": safe_queries,
        "evaluated": evaluated,
        "pruned": pruned,
    }


def select_safe_voi(case: SafeVoiCase, est_p=None, est_reply=None) -> dict:
    """Select a safety-gated action under an optional belief prior override."""
    priors, replies = _resolve_belief(case, est_p, est_reply)
    core = _select_safe_voi_core(
        case,
        priors_override=None if est_p is None else priors,
        replies_override=None if est_reply is None else replies,
    )
    safe_actions = [0] + [q + 1 for q in core["safe_queries"]]
    return {
        "action": core["action"],
        "predicted_score": core["predicted_score"],
        "pruned": core["pruned"],
        "scored": core["evaluated"],
        "bounds": core["bounds"],
        "safe_actions": safe_actions,
    }


def safe_voi_pruned(
    case: SafeVoiCase,
    cache=None,
    stats=None,
    counter=None,
    est_p=None,
    est_reply=None,
) -> dict:
    """Stage 1 safety gate + Stage 2 cached UB-pruned time-aware VOI."""
    priors, replies = _resolve_belief(case, est_p, est_reply)
    core = _select_safe_voi_core(
        case,
        priors_override=None if est_p is None else priors,
        replies_override=None if est_reply is None else replies,
        cache=cache,
        stats=stats,
        counter=counter,
    )
    return {
        "action": core["action"],
        "score": core["predicted_score"],
        "bounds": core["bounds"],
        "safe_queries": core["safe_queries"],
        "evaluated": core["evaluated"],
        "pruned": core["pruned"],
    }


def safe_voi_exact(case: SafeVoiCase, est_p=None, est_reply=None) -> dict:
    """Brute-force exact search over the safety-certified action set."""
    priors, replies = _resolve_belief(case, est_p, est_reply)
    priors_arg = None if est_p is None else priors
    replies_arg = None if est_reply is None else replies
    cache = {}
    best_action = 0
    best_score = skip_score(case, cache, priors=priors_arg)
    for q in range(6):
        if worst_case_critical(case, q, replies) == 1:
            q_score = query_score(
                case,
                q,
                cache,
                priors=priors_arg,
                replies=replies_arg,
            )
            if _is_better(q_score, q + 1, best_score, best_action):
                best_action = q + 1
                best_score = q_score
    return {"action": best_action, "score": best_score}


def evaluate_policy_action(case: SafeVoiCase, action: int) -> tuple[float, int, int]:
    """Evaluate an action under the case's TRUE dynamics ``(p, reply)``."""
    if action == 0:
        return (
            float(skip_score(case, {})),
            1,
            float(expected_critical(case, 0)),
        )
    if not isinstance(action, int) or isinstance(action, bool) or not (1 <= action <= 6):
        raise ValueError("action must be 0 (skip) or 1..6 (query q+1)")
    q = action - 1
    return (
        float(query_score(case, q, {})),
        int(worst_case_critical_action(case, action)),
        float(expected_critical(case, action)),
    )


def choose_best(
    case: SafeVoiCase,
    actions=None,
    est_p=None,
    est_reply=None,
) -> tuple[int, float]:
    """Pick the best action under belief from a set of actions or score map."""
    if isinstance(actions, dict):
        best_action = None
        best_score = -1e300
        for action in sorted(actions):
            score = float(actions[action])
            if best_action is None or _is_better(score, action, best_score, best_action):
                best_action = action
                best_score = score
        if best_action is None:
            return 0, skip_score(case, {})
        return best_action, best_score
    priors, replies = _resolve_belief(case, est_p, est_reply)
    priors_arg = None if est_p is None else priors
    replies_arg = None if est_reply is None else replies
    action_list = [0, 1, 2, 3, 4, 5, 6] if actions is None else list(actions)
    cache = {}
    if 0 not in action_list:
        action_list = [0] + action_list
    best_action = 0
    best_score = skip_score(case, cache, priors=priors_arg)
    for action in action_list:
        if action == 0:
            continue
        if not isinstance(action, int) or isinstance(action, bool) or not (1 <= action <= 6):
            raise ValueError("actions must be 0 or 1..6")
        q = action - 1
        q_score = query_score(
            case,
            q,
            cache,
            priors=priors_arg,
            replies=replies_arg,
        )
        if _is_better(q_score, action, best_score, best_action):
            best_action = action
            best_score = q_score
    return best_action, best_score


def timed_voi_unconstrained(case: SafeVoiCase) -> tuple[int, float]:
    """Exact time-aware cross-task VOI maximizing expected total tasks.

    Ignores the critical safety floor (may gamble the critical task).
    """
    cache = {}
    best_action = 0
    best_score = skip_score(case, cache)
    for q in range(6):
        q_score = query_score(case, q, cache)
        if _is_better(q_score, q + 1, best_score, best_action):
            best_action = q + 1
            best_score = q_score
    return best_action, best_score


def voi_plus_risk_filter(
    case: SafeVoiCase,
) -> tuple[int, float]:
    """Unconstrained VOI followed by the deterministic critical risk filter."""
    action, score = timed_voi_unconstrained(case)
    if worst_case_critical_action(case, action) == 0:
        return 0, skip_score(case)
    return action, score


def entropy_reply(case: SafeVoiCase, est_p=None, est_reply=None) -> tuple[int, float]:
    priors, replies = _resolve_belief(case, est_p, est_reply)
    priors_arg = None if est_p is None else priors
    replies_arg = None if est_reply is None else replies
    best_q = 0
    best_val = -1.0
    for q in range(6):
        val = replies[q] * entropy_binary(priors[q])
        if val > best_val:
            best_val = val
            best_q = q
    return (
        best_q + 1,
        query_score(
            case,
            best_q,
            priors=priors_arg,
            replies=replies_arg,
        ),
    )


def _task_baseline(case: SafeVoiCase, j: int) -> float:
    if j == 0:
        return case.critical_reward(0)
    best = 0.0
    for opt in case.options[j]:
        _slot, f, sign, _dl = opt
        w = case.priors[f] if sign == 1 else 1.0 - case.priors[f]
        if w > best:
            best = w
    return best


def _single_task_query_value(case: SafeVoiCase, j: int, q: int) -> float:
    r = case.replies[q]
    p = case.priors[q]
    t_reply = case.delays[q]
    t_miss = t_reply + 1

    if j == 0:
        avail_reply = 1.0 if case.critical_available(t_reply) else 0.0
        avail_miss = 1.0 if case.critical_available(t_miss) else 0.0
        return (1.0 - r) * avail_miss + r * avail_reply

    def best_noinfo(t: int) -> float:
        best = 0.0
        for opt in case.options[j]:
            _slot, f, sign, dl = opt
            if dl < t:
                continue
            w = case.priors[f] if sign == 1 else 1.0 - case.priors[f]
            if w > best:
                best = w
        return best

    def best_info(t: int, ans: int) -> float:
        best = 0.0
        for opt in case.options[j]:
            _slot, _f, _sign, dl = opt
            if dl < t:
                continue
            w = case.option_reward(opt, q, ans)
            if w > best:
                best = w
        return best

    v_miss = best_noinfo(t_miss)
    v0 = best_info(t_reply, 0)
    v1 = best_info(t_reply, 1)
    return (1.0 - r) * v_miss + r * ((1.0 - p) * v0 + p * v1)


def max_single_voi(case: SafeVoiCase) -> tuple[int, float]:
    """Pick query maximizing best single-task time-aware gain vs t=0 value."""
    best_gain = -1e300
    best_q = -1
    for q in range(6):
        q_best = -1e300
        for j in range(6):
            gain = _single_task_query_value(case, j, q) - _task_baseline(case, j)
            if gain > q_best:
                q_best = gain
        if q_best > best_gain:
            best_gain = q_best
            best_q = q
    if best_gain <= 0.0:
        return 0, skip_score(case)
    return best_q + 1, query_score(case, best_q)


def instant_voi(case: SafeVoiCase) -> tuple[int, float]:
    """Global cross-task VOI ignoring reply/nonresponse delay."""
    cache = {}
    best_action = 0
    best_instant = skip_score(case, cache)
    for q in range(6):
        q_score = query_score(case, q, cache=cache, t_reply=0, t_miss=0)
        if _is_better(q_score, q + 1, best_instant, best_action):
            best_action = q + 1
            best_instant = q_score
    if best_action == 0:
        return 0, skip_score(case, {})
    q = best_action - 1
    return best_action, query_score(case, q, {})


def decide_policy(case: SafeVoiCase, policy: str) -> tuple[int, float]:
    if policy == "skip":
        return 0, skip_score(case)
    if policy == "entropy_reply":
        return entropy_reply(case)
    if policy == "max_single_voi":
        return max_single_voi(case)
    if policy == "instant_voi":
        return instant_voi(case)
    if policy == "timed_voi_unconstrained":
        return timed_voi_unconstrained(case)
    if policy == "voi_plus_risk_filter":
        return voi_plus_risk_filter(case)
    if policy == "safe_voi_pruned":
        result = safe_voi_pruned(case)
        return result["action"], result["score"]
    raise ValueError(f"unknown policy: {policy!r}")


# ----------------------------------------------------------------------
# Plan-evaluation ablations
# ----------------------------------------------------------------------
def score_full(case: SafeVoiCase, stats=None, counter: str = "full_scored") -> None:
    """No caching, no query skipping, no pruning, over all 6 queries."""
    skip_score(case, cache=None, stats=stats, counter=counter)
    for q in range(6):
        query_score(case, q, cache=None, stats=stats, counter=counter)


def score_global_skip(
    case: SafeVoiCase, stats=None, counter: str = "global_skip_scored"
) -> None:
    """Skip queries referencing no active factor; no cache or UB pruning."""
    skip_score(case, cache=None, stats=stats, counter=counter)
    for q in range(6):
        if case.query_active(q):
            query_score(case, q, cache=None, stats=stats, counter=counter)


def score_component_cached(
    case: SafeVoiCase, stats=None, counter: str = "component_cached_scored"
) -> None:
    """Component cache, no UB pruning, all queries."""
    cache = {}
    skip_score(case, cache=cache, stats=stats, counter=counter)
    for q in range(6):
        query_score(case, q, cache=cache, stats=stats, counter=counter)


# ----------------------------------------------------------------------
# Independent full all-6-task global plan enumeration (verification only)
# ----------------------------------------------------------------------
def global_plan_value(case: SafeVoiCase, t: int, q: int, ans: int) -> float:
    """Brute-force global plan value over all 6 tasks without decomposition."""
    task_opts = []
    for j in range(6):
        opts = []
        if j == 0:
            if case.critical_available(t):
                opts.append((case.crit_slot, 1.0))
        else:
            for opt in case.options[j]:
                slot, _f, _sign, dl = opt
                if dl >= t:
                    opts.append((slot, case.option_reward(opt, q, ans)))
        task_opts.append(tuple(opts))

    def rec(i: int, used_mask: int, total: float) -> float:
        if i == 6:
            return total
        best = rec(i + 1, used_mask, total)
        for slot, reward in task_opts[i]:
            bit = 1 << slot
            if used_mask & bit:
                continue
            val = rec(i + 1, used_mask | bit, total + reward)
            if val > best:
                best = val
        return best

    return float(rec(0, 0, 0.0))


def crosscheck_decomposition(case: SafeVoiCase) -> tuple[int, float]:
    checks = 0
    max_diff = 0.0

    def chk(a: float, b: float) -> None:
        nonlocal checks, max_diff
        diff = abs(a - b)
        if diff > max_diff:
            max_diff = diff
        checks += 1

    for t in (0, 1, 2, 3):
        chk(noinfo_value(case, t), global_plan_value(case, t, -1, -1))
        for q in range(6):
            for ans in (0, 1):
                chk(
                    info_value(case, t, q, ans),
                    global_plan_value(case, t, q, ans),
                )

    chk(skip_score(case), global_plan_value(case, 0, -1, -1))
    for q in range(6):
        r = case.replies[q]
        p = case.priors[q]
        tr = case.delays[q]
        tm = tr + 1
        decomposed = query_score(case, q)
        global_score = (1.0 - r) * global_plan_value(
            case, tm, -1, -1
        ) + r * (
            (1.0 - p) * global_plan_value(case, tr, q, 0)
            + p * global_plan_value(case, tr, q, 1)
        )
        chk(decomposed, global_score)
    return checks, max_diff


# ----------------------------------------------------------------------
# Benchmark aggregation
# ----------------------------------------------------------------------
def _new_policy_acc():
    return {
        "sum_tasks": 0.0,
        "sum_crit": 0.0,
        "violations": 0,
        "asks": 0,
        "action_counts": [0] * 7,
        "scores": [],
    }


def _pct_reduction(new: int, base: int) -> float:
    if base <= 0:
        return 0.0
    return 100.0 * (1.0 - float(new) / float(base))


def run_benchmark(n_per_regime: int = N_PER_REGIME) -> dict:
    result = {"meta": {}, "regimes": {}, "totals": {}}

    ver = {
        "pruned_matches": 0,
        "pruned_total": 0,
        "pruned_max_abs_score_diff": 0.0,
        "upper_bound_checks": 0,
        "upper_bound_violations": 0,
        "upper_bound_min_slack": float("inf"),
        "upper_bound_max_excess": 0.0,
        "decomp_instances": 0,
        "decomp_comparisons": 0,
        "decomp_max_abs_diff": 0.0,
        "safe_violations_total": 0,
        "unconstrained_violations_by_regime": {},
        "prehold_total": 0,
        "prehold_agree": 0,
        "prehold_safe_violations": 0,
        "prehold_timed_violations": 0,
    }

    total_acc = {p: _new_policy_acc() for p in POLICIES}
    total_plan = {k: 0 for k in PLAN_COUNTERS}
    total_wtl = {
        b: {"win": 0, "tie": 0, "loss": 0} for b in BASELINES
    }
    total_n = 0

    for regime in REGIMES:
        acc = {p: _new_policy_acc() for p in POLICIES}
        plan_counts = {k: 0 for k in PLAN_COUNTERS}
        base_seed = BASE_SEEDS[regime]

        for i in range(n_per_regime):
            case = SafeVoiCase(base_seed + i, regime)

            # Our method, instrumented with its own plan-eval counter.
            safe_res = safe_voi_pruned(
                case,
                stats=plan_counts,
                counter="safe_voi_pruned_scored",
            )

            # Plan-evaluation ablations.
            score_full(case, stats=plan_counts, counter="full_scored")
            score_global_skip(
                case, stats=plan_counts, counter="global_skip_scored"
            )
            score_component_cached(
                case, stats=plan_counts, counter="component_cached_scored"
            )

            decisions = {"safe_voi_pruned": safe_res["action"]}
            scores = {"safe_voi_pruned": safe_res["score"]}
            for policy in BASELINES:
                action, score = decide_policy(case, policy)
                decisions[policy] = action
                scores[policy] = score

            for policy in POLICIES:
                action = decisions[policy]
                score = scores[policy]
                pa = acc[policy]
                pa["sum_tasks"] += score
                pa["sum_crit"] += expected_critical(case, action)
                pa["violations"] += (
                    1 if worst_case_critical_action(case, action) == 0 else 0
                )
                pa["asks"] += 1 if action != 0 else 0
                pa["action_counts"][action] += 1
                pa["scores"].append(score)

            # Verification 1: pruned equals brute-force exact for safe set.
            exact_res = safe_voi_exact(case)
            ver["pruned_total"] += 1
            score_diff = abs(
                scores["safe_voi_pruned"] - exact_res["score"]
            )
            if score_diff > ver["pruned_max_abs_score_diff"]:
                ver["pruned_max_abs_score_diff"] = score_diff
            if (
                decisions["safe_voi_pruned"] == exact_res["action"]
                and score_diff <= SCORE_TOL
            ):
                ver["pruned_matches"] += 1
            ver["safe_violations_total"] += (
                1
                if worst_case_critical_action(
                    case, decisions["safe_voi_pruned"]
                )
                == 0
                else 0
            )

            # Verification 2: exact query score <= certified upper bound.
            for q in range(6):
                exact_q = query_score(case, q, cache=None)
                ub = upper_bound(case, q, cache=None)
                slack = ub - exact_q
                excess = exact_q - ub
                ver["upper_bound_checks"] += 1
                if slack < ver["upper_bound_min_slack"]:
                    ver["upper_bound_min_slack"] = slack
                if excess > ver["upper_bound_max_excess"]:
                    ver["upper_bound_max_excess"] = excess
                if excess > 1e-8:
                    ver["upper_bound_violations"] += 1

            # Verification 3: decomposition vs global enumeration.
            if i % 16 == 0:
                checks, max_diff = crosscheck_decomposition(case)
                ver["decomp_instances"] += 1
                ver["decomp_comparisons"] += checks
                if max_diff > ver["decomp_max_abs_diff"]:
                    ver["decomp_max_abs_diff"] = max_diff

            # Verification 4: prehold agreement with unconstrained baseline.
            if regime == "prehold_enabled":
                ver["prehold_total"] += 1
                if (
                    decisions["safe_voi_pruned"]
                    == decisions["timed_voi_unconstrained"]
                ):
                    ver["prehold_agree"] += 1
                if (
                    worst_case_critical_action(
                        case, decisions["safe_voi_pruned"]
                    )
                    == 0
                ):
                    ver["prehold_safe_violations"] += 1
                if (
                    worst_case_critical_action(
                        case, decisions["timed_voi_unconstrained"]
                    )
                    == 0
                ):
                    ver["prehold_timed_violations"] += 1

        # Regime policy summaries.
        regime_policies = {}
        for policy in POLICIES:
            pa = acc[policy]
            regime_policies[policy] = {
                "mean_expected_total_tasks": pa["sum_tasks"] / n_per_regime,
                "mean_expected_critical_preservation": pa["sum_crit"]
                / n_per_regime,
                "worst_case_critical_violations": pa["violations"],
                "query_ask_count": pa["asks"],
                "action_counts": {
                    str(a): pa["action_counts"][a] for a in range(7)
                },
            }

        # Win/tie/loss vs baselines (higher expected total tasks is better).
        wtl = {}
        safe_scores = acc["safe_voi_pruned"]["scores"]
        for baseline in BASELINES:
            base_scores = acc[baseline]["scores"]
            win = tie = loss = 0
            for ss, bs in zip(safe_scores, base_scores):
                diff = ss - bs
                if diff > SCORE_TOL:
                    win += 1
                elif diff < -SCORE_TOL:
                    loss += 1
                else:
                    tie += 1
            wtl[baseline] = {"win": win, "tie": tie, "loss": loss}

        regime_plan = {
            "full_scored": plan_counts["full_scored"],
            "global_skip_scored": plan_counts["global_skip_scored"],
            "component_cached_scored": plan_counts[
                "component_cached_scored"
            ],
            "safe_voi_pruned_scored": plan_counts[
                "safe_voi_pruned_scored"
            ],
            "reduction_vs_full_pct": _pct_reduction(
                plan_counts["safe_voi_pruned_scored"],
                plan_counts["full_scored"],
            ),
            "reduction_vs_global_skip_pct": _pct_reduction(
                plan_counts["safe_voi_pruned_scored"],
                plan_counts["global_skip_scored"],
            ),
        }
        ver["unconstrained_violations_by_regime"][regime] = acc[
            "timed_voi_unconstrained"
        ]["violations"]

        result["regimes"][regime] = {
            "n": n_per_regime,
            "seeds": {
                "start": base_seed,
                "end": base_seed + n_per_regime - 1,
            },
            "policies": regime_policies,
            "plan_evaluations": regime_plan,
            "win_tie_loss_vs_baselines": wtl,
        }

        # Accumulate totals.
        total_n += n_per_regime
        for policy in POLICIES:
            tp = total_acc[policy]
            pa = acc[policy]
            tp["sum_tasks"] += pa["sum_tasks"]
            tp["sum_crit"] += pa["sum_crit"]
            tp["violations"] += pa["violations"]
            tp["asks"] += pa["asks"]
            for a in range(7):
                tp["action_counts"][a] += pa["action_counts"][a]
        for key in PLAN_COUNTERS:
            total_plan[key] += plan_counts[key]
        for baseline in BASELINES:
            for key in ("win", "tie", "loss"):
                total_wtl[baseline][key] += wtl[baseline][key]

    # Totals across all instances.
    totals_policies = {}
    for policy in POLICIES:
        tp = total_acc[policy]
        totals_policies[policy] = {
            "mean_expected_total_tasks": tp["sum_tasks"] / total_n,
            "mean_expected_critical_preservation": tp["sum_crit"] / total_n,
            "worst_case_critical_violations": tp["violations"],
            "query_ask_count": tp["asks"],
            "action_counts": {
                str(a): tp["action_counts"][a] for a in range(7)
            },
        }
    totals_plan = {
        "full_scored": total_plan["full_scored"],
        "global_skip_scored": total_plan["global_skip_scored"],
        "component_cached_scored": total_plan["component_cached_scored"],
        "safe_voi_pruned_scored": total_plan["safe_voi_pruned_scored"],
        "reduction_vs_full_pct": _pct_reduction(
            total_plan["safe_voi_pruned_scored"], total_plan["full_scored"]
        ),
        "reduction_vs_global_skip_pct": _pct_reduction(
            total_plan["safe_voi_pruned_scored"],
            total_plan["global_skip_scored"],
        ),
    }
    result["totals"] = {
        "n": total_n,
        "policies": totals_policies,
        "plan_evaluations": totals_plan,
        "win_tie_loss_vs_baselines": total_wtl,
    }

    safe_mean_crit = totals_policies["safe_voi_pruned"][
        "mean_expected_critical_preservation"
    ]

    result["meta"] = {
        "module": "voi_guard",
        "package": "Package 1: Risk-Guarded Time-Aware VOI (Safe-VOI)",
        "n_per_regime": n_per_regime,
        "n_total": total_n,
        "regimes": list(REGIMES),
        "seeds": {
            r: {
                "start": BASE_SEEDS[r],
                "end": BASE_SEEDS[r] + n_per_regime - 1,
                "rule": f"{BASE_SEEDS[r]}+i",
                "i": f"0..{n_per_regime - 1}",
            }
            for r in REGIMES
        },
        "policies": list(POLICIES),
        "baselines": list(BASELINES),
        "verification": {
            "pruned_matches_safe_exact": {
                "matched": ver["pruned_matches"],
                "total": ver["pruned_total"],
                "max_abs_score_diff": ver["pruned_max_abs_score_diff"],
                "tolerance": SCORE_TOL,
            },
            "upper_bound": {
                "checks": ver["upper_bound_checks"],
                "violations": ver["upper_bound_violations"],
                "min_slack": ver["upper_bound_min_slack"],
                "max_excess": ver["upper_bound_max_excess"],
                "tolerance": 1e-8,
            },
            "decomposition_crosscheck": {
                "instances": ver["decomp_instances"],
                "comparisons": ver["decomp_comparisons"],
                "max_abs_diff": ver["decomp_max_abs_diff"],
                "tolerance": DECOMP_TOL,
            },
            "critical_safety": {
                "safe_voi_pruned_violations": ver[
                    "safe_violations_total"
                ],
                "safe_voi_pruned_mean_critical_preservation": safe_mean_crit,
                "timed_voi_unconstrained_violations_by_regime": ver[
                    "unconstrained_violations_by_regime"
                ],
                "prehold_safe_vs_timed": {
                    "agree": ver["prehold_agree"],
                    "total": ver["prehold_total"],
                    "rate": (
                        ver["prehold_agree"] / ver["prehold_total"]
                        if ver["prehold_total"]
                        else None
                    ),
                    "safe_violations": ver["prehold_safe_violations"],
                    "timed_violations": ver["prehold_timed_violations"],
                },
            },
        },
        "notes": [
            "All numbers are measured on synthetic SafeVoiCase instances with deterministic seeds.",
            "Plan-evaluation counts are instrumentation counts of component-plan solves, not wall-clock speedups and not real user outcomes.",
            "Each policy count includes one skip/no-query baseline evaluation per instance (3 component solves without cache).",
            "Full scoring evaluates all 6 queries x 3 timing/info branches x 3 components without caching or pruning.",
            "Global-skip scoring skips a query only when no ordinary option references its factor; no component cache or UB pruning.",
            "Expected total tasks and expected critical preservation are model expectations under the synthetic case semantics, not empirical user outcomes.",
        ],
    }

    # Mandatory verification assertions.
    if not (
        ver["pruned_matches"] == total_n
        and ver["pruned_total"] == total_n
        and ver["pruned_max_abs_score_diff"] <= SCORE_TOL
    ):
        raise AssertionError(
            "safe_voi_pruned does not match safe_voi_exact on all instances"
        )
    if not (
        ver["upper_bound_violations"] == 0
        and ver["upper_bound_min_slack"] >= -1e-8
    ):
        raise AssertionError("upper bound violated")
    expected_decomp = 3 * len(range(0, n_per_regime, 16))
    if not (
        ver["decomp_instances"] == expected_decomp
        and ver["decomp_max_abs_diff"] <= DECOMP_TOL
    ):
        raise AssertionError("decomposition cross-check failed")
    if not (
        ver["safe_violations_total"] == 0
        and abs(safe_mean_crit - 1.0) <= 1e-12
    ):
        raise AssertionError("safe_voi_pruned critical safety failed")
    unconstrained = ver["unconstrained_violations_by_regime"]
    if not (
        unconstrained.get("tight_critical", 0) > 0
        and unconstrained.get("moderate_critical", 0) > 0
    ):
        raise AssertionError(
            "unconstrained baseline must incur critical violations"
        )
    if not (
        ver["prehold_total"] == n_per_regime
        and ver["prehold_agree"] == n_per_regime
        and ver["prehold_safe_violations"] == 0
        and ver["prehold_timed_violations"] == 0
    ):
        raise AssertionError("prehold agreement check failed")

    return result


def write_summary(path, summary: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    out.write_text(text, encoding="utf-8")


__all__ = [
    "REGIMES",
    "BASE_SEEDS",
    "N_PER_REGIME",
    "PARTS",
    "PRIOR_CHOICES",
    "DELAY_CHOICES",
    "REPLY_CHOICES",
    "DEADLINE_CHOICES",
    "POLICIES",
    "BASELINES",
    "PLAN_COUNTERS",
    "SafeVoiCase",
    "worst_case_critical",
    "entropy_binary",
    "binary_entropy",
    "component_plan",
    "info_value",
    "noinfo_value",
    "skip_score",
    "query_score",
    "breadth",
    "upper_bound",
    "expected_critical",
    "worst_case_critical_action",
    "select_safe_voi",
    "safe_voi_pruned",
    "safe_voi_exact",
    "evaluate_policy_action",
    "choose_best",
    "timed_voi_unconstrained",
    "voi_plus_risk_filter",
    "entropy_reply",
    "max_single_voi",
    "instant_voi",
    "decide_policy",
    "score_full",
    "score_global_skip",
    "score_component_cached",
    "global_plan_value",
    "crosscheck_decomposition",
    "run_benchmark",
    "write_summary",
]
