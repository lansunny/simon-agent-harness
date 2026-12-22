"""Finite, non-anticipating schedules; all times are virtual minutes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations, product
from math import fsum

STEP = 5


@dataclass(frozen=True)
class Goal:
    name: str
    deadline: int
    review: int    # contiguous user time, including explicit approval
    remote: int    # quick preparation via shared service
    local: int     # self-contained alternative
    miss: int      # irreversible loss on missing this deadline
    quality: int   # quality penalty on a successful local delivery


@dataclass(frozen=True)
class World:
    name: str
    delivery: int
    extra_review: int = 0
    remote_lag: int = 0
    local_lag: int = 0
    offline: bool = False
    corrupt: bool = False


@dataclass(frozen=True)
class Case:
    goals: tuple[Goal, ...]
    busy: tuple[tuple[int, int], ...] = ()
    device_free: int = 0


@dataclass(frozen=True)
class Plan:
    approvals: tuple[int, ...]
    executions: tuple[int, ...]
    local: frozenset[int]


WORLDS = (
    World("正常", 5),
    World("云端排队", 5, remote_lag=20),
    World("响应慢", 10, extra_review=10),
    World("设备降速", 10, local_lag=15),
    World("云端中断", 10, offline=True),
    World("中断且响应慢", 10, extra_review=5, local_lag=5, offline=True),
)
PRIOR = (0.70, 0.12, 0.08, 0.06, 0.03, 0.01)
SHIFT = (0.48, 0.12, 0.08, 0.06, 0.14, 0.12)
OUTSIDE = World("双通道故障", 15, offline=True, corrupt=True)
CORNER = World("全部时延上界且云端中断", 10, 10, 20, 15, offline=True)
VERIFY = 5
RESERVE = 5
METRICS = ("EDD", "均值", "Minimax", "最大遗憾最小", "CVaR90", "TV-DRO", "损失优先")
Loss = tuple[int, int]  # irreversible, total


@lru_cache(None)
def plans(n):
    """Include all nonempty subsets. Omissions here model forfeiture, never consent."""
    return tuple(
        Plan(
            u,
            v,
            frozenset(i for i, local in zip(ids, bits) if local),
        )
        for k in range(n, 0, -1)
        for ids in combinations(range(n), k)
        for u in permutations(ids)
        for v in permutations(ids)
        for bits in product((False, True), repeat=k)
    )


def simulate(case, plan, sent, world, trace=None) -> Loss:
    """Advance from a joint alert. Neither stage may use a future observation."""
    ready = {}
    person = sent + world.delivery
    for i in plan.approvals:
        duration = case.goals[i].review + world.extra_review
        for start, end in sorted(case.busy):
            if person < end and person + duration > start:
                person = end
        ready[i] = person + duration
        if trace is not None:
            trace.append((i, "确认", person, ready[i]))
        person = ready[i]
    device = case.device_free
    missed = sum(g.miss for i, g in enumerate(case.goals) if i not in ready)
    penalty = 0
    for i in plan.executions:
        g = case.goals[i]
        use_local = i in plan.local
        duration = (
            g.local + world.local_lag
            if use_local
            else g.remote + world.remote_lag
        )
        start = max(device, ready[i])
        device = start + duration + VERIFY
        broken = world.corrupt if use_local else world.offline
        ok = not broken and device + RESERVE <= g.deadline
        if not ok:
            missed += g.miss
        elif use_local:
            penalty += g.quality
        if trace is not None:
            trace.append((i, "验收通过" if ok else "未保住", start, device))
    return missed, missed + penalty


def mean(loss, p=PRIOR):
    return fsum(x * y for x, y in zip(loss, p, strict=True))


def cvar(loss, p=PRIOR, alpha=0.90):
    """Discrete upper tail, including fractional mass at VaR."""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    left = 1 - alpha
    total = 0.0
    for x, mass in sorted(zip(loss, p, strict=True), reverse=True):
        used = min(mass, left)
        total += used * x
        left -= used
        if left <= 0:
            break
    return total / (1 - alpha)


def dro(loss, p=PRIOR, radius=0.10):
    """Worst mean over distributions on the SAME support with TV <= radius."""
    if not 0 <= radius <= 1:
        raise ValueError("radius must be in [0,1]")
    high = max(loss)
    total = mean(loss, p)
    for x, mass in sorted(zip(loss, p, strict=True)):
        moved = min(radius, mass)
        total += moved * (high - x)
        radius -= moved
        if radius <= 0:
            break
    return total


@dataclass(frozen=True)
class Row:
    plan: Plan
    hard: tuple
    loss: tuple


def evaluate(case, sent, worlds=WORLDS):
    rows = []
    for plan in plans(len(case.goals)):
        outcomes = [simulate(case, plan, sent, w) for w in worlds]
        hard, total = zip(*outcomes)
        rows.append(Row(plan, hard, total))
    return rows


def select(case, rows, radius=0.10):
    """All policies share the same decision set except the deadline-only heuristic."""
    oracle = tuple(map(min, zip(*(r.loss for r in rows))))
    edd = tuple(sorted(range(len(case.goals)), key=lambda i: case.goals[i].deadline))
    choices = {"EDD": next(r for r in rows if r.plan == Plan(edd, edd, frozenset()))}
    ranks = {}
    for r in rows:
        avg = mean(r.loss)
        tv = dro(r.loss, radius=radius)
        regret = max(x - y for x, y in zip(r.loss, oracle))
        scores = (
            (avg,),
            (max(r.loss),),
            (regret,),
            (cvar(r.loss),),
            (tv,),
            (max(r.hard), tv),
        )
        for name, score in zip(METRICS[1:], scores):
            key = tuple(round(v, 8) for v in (*score, avg, max(r.hard)))
            if name not in ranks or key < ranks[name]:
                ranks[name] = key
                choices[name] = r
    return choices, oracle


def bound(case, sent, worlds=WORLDS):
    """Smallest worst irreversible loss. max AFTER fixing the plan."""
    best = sum(g.miss for g in case.goals)
    for plan in plans(len(case.goals)):
        worst = 0
        for w in reversed(worlds):
            worst = max(worst, simulate(case, plan, sent, w)[0])
            if worst >= best:
                break
        best = min(best, worst)
        if best == 0:
            break
    return best


@dataclass(frozen=True)
class Window:
    minimum_loss: int
    last_safe: int | None
    alert_at: int
    last_best: int | None


def window(case, now=0, worlds=WORLDS):
    """A later alert cannot free resources. Binary search the last safe grid point."""
    base = bound(case, now, worlds)
    if base == sum(g.miss for g in case.goals):
        return Window(base, None, now, None)
    lo = now
    hi = max(g.deadline for g in case.goals) // STEP * STEP + STEP
    # The next grid point after now is absolute, even for off-grid events.
    while hi // STEP - lo // STEP > 1:
        mid = (hi // STEP + lo // STEP) // 2 * STEP
        if bound(case, mid, worlds) <= base:
            lo = mid
        else:
            hi = mid
    return Window(
        base,
        None if base else lo,
        now if base else lo,
        lo,
    )


def independent(case):
    return min(
        window(Case((g,), case.busy, case.device_free)).alert_at
        for g in case.goals
    )


def advise(case, now=0):
    """Advisory only. Filter by worst-case hard loss BEFORE probability scoring."""
    timing = window(case, now, worlds=(CORNER,))
    if timing.last_best is None:
        return timing, None
    survivors = [
        p
        for p in plans(len(case.goals))
        if simulate(case, p, timing.alert_at, CORNER)[0] == timing.minimum_loss
    ]

    def score(p):
        losses = tuple(
            simulate(case, p, timing.alert_at, w)[1] for w in WORLDS
        )
        return round(dro(losses), 8), mean(losses)

    return timing, min(survivors, key=score)


def describe(case, plan):
    def name(i):
        return case.goals[i].name

    people = "→".join(map(name, plan.approvals))
    machine = "→".join(
        name(i) + ("本地" if i in plan.local else "云端")
        for i in plan.executions
    )
    skip = "、".join(
        name(i)
        for i in range(len(case.goals))
        if i not in plan.approvals
    )
    return f"确认 {people}，设备 {machine}" + (
        f"，未覆盖 {skip}" if skip else ""
    )


def _exact_score(case, plan, sent, worlds):
    hard = simulate(case, plan, sent, worlds[-1] if worlds else CORNER)[0]
    losses = tuple(simulate(case, plan, sent, w)[1] for w in WORLDS)
    return (
        hard,
        round(100 * dro(losses)),
        round(100 * mean(losses)),
    )


def exact_schedule(case, sent=0, worlds=WORLDS):
    """Return the exact optimal nonempty plan for the finite simulator.

    Small instances (up to four goals) are enumerated exhaustively.  Larger
    instances use the exact branch-and-bound engine without a beam cut-off.
    The objective order matches the scheduler benchmark:
    ``(corner hard loss, TV-DRO x100, nominal mean x100)``.
    """
    n = len(case.goals)
    if n == 0:
        raise ValueError("case must contain at least one goal")
    if n <= 4:
        best_plan = None
        best_score = None
        for plan in plans(n):
            hard = simulate(case, plan, sent, CORNER)[0]
            losses = tuple(simulate(case, plan, sent, w)[1] for w in WORLDS)
            score = (
                hard,
                round(100 * dro(losses)),
                round(100 * mean(losses)),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_plan = plan
        return best_plan
    from .search import Config, Engine

    engine = Engine(case, sent, Config(width=0, memo="pareto"))
    budget = 0
    result = engine.advance(0)
    while not result.proven and result.expanded < 200_000:
        budget = max(result.expanded + 1, budget * 2, 64)
        budget = min(budget, 200_000)
        before = result.expanded
        result = engine.advance(budget)
        if result.expanded == before:
            break
    return result.plan


def exact_schedule_score(case, sent=0, worlds=WORLDS):
    """Return the exact score tuple for :func:`exact_schedule`."""
    plan = exact_schedule(case, sent, worlds=worlds)
    hard = simulate(case, plan, sent, CORNER)[0]
    losses = tuple(simulate(case, plan, sent, w)[1] for w in WORLDS)
    return (hard, round(100 * dro(losses)), round(100 * mean(losses)))


__all__ = [
    "STEP",
    "CORNER",
    "Goal",
    "World",
    "Case",
    "Plan",
    "WORLDS",
    "PRIOR",
    "SHIFT",
    "OUTSIDE",
    "VERIFY",
    "RESERVE",
    "METRICS",
    "Loss",
    "plans",
    "simulate",
    "mean",
    "cvar",
    "dro",
    "Row",
    "evaluate",
    "select",
    "bound",
    "Window",
    "window",
    "independent",
    "advise",
    "describe",
    "exact_schedule",
    "exact_schedule_score",
]
