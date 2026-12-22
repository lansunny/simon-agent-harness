"""Budgeted search on the fixed two-resource scheduling model."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count

from .portfolio import (
    CORNER,
    PRIOR,
    RESERVE,
    VERIFY,
    WORLDS,
    Plan,
    simulate,
)

# Only the model's 6 distributions and radius .10. Exact integer cents.
WEIGHTS = tuple(round(p * 100) for p in PRIOR)
STRESS = WORLDS + (CORNER,)
Score = tuple[int, int, int]  # corner hard loss, TV-DRO x100, nominal mean x100


def score(hard, losses, future=0) -> Score:
    avg = sum(p * x for p, x in zip(WEIGHTS, losses, strict=True))
    tv = avg
    left = 10
    maximum = max(losses)
    for x, p in sorted(zip(losses, WEIGHTS)):
        moved = min(p, left)
        tv += moved * (maximum - x)
        left -= moved
        if not left:
            break
    return hard, tv + 100 * future, avg + 100 * future


def replay(case, sent, plan):
    return score(
        simulate(case, plan, sent, CORNER)[0],
        tuple(simulate(case, plan, sent, w)[1] for w in WORLDS),
    )


@dataclass(frozen=True, slots=True)
class Node:
    # done = complement of todo; ready only stores approved but unexecuted jobs.
    todo: int
    ready: tuple
    user: tuple
    device: tuple
    approvals: tuple
    executions: tuple
    local: frozenset
    hard: int
    losses: tuple


@dataclass(frozen=True)
class Config:
    width: int = 0  # 0: unlimited best-first frontier, otherwise level beam
    dp: bool = True
    memo: str = "pareto"  # none, exact or pareto
    dive: bool = False  # First follow one path. Keep siblings for later proof.
    defer: bool = False  # Keep beam overflow and later resume exact search.


@dataclass(frozen=True)
class Result:
    plan: Plan
    upper: Score
    lower: Score
    expanded: int
    generated: int
    cut: int
    repeated: int
    dominated: int
    discarded: int
    completions: int

    @property
    def proven(self):
        return self.upper == self.lower

    @property
    def status(self):
        if self.upper[0] == 0:
            return "protected"
        if self.lower[0] > 0:
            return "conflict_proved"
        return "unresolved"


def before(a, b):
    return all(x <= y for x, y in zip(a, b, strict=True))


class Engine:
    """Single case, fixed send time and dependency version. Never caches across events."""

    def __init__(self, case, sent, config=Config()):
        gs = case.goals
        if not gs or any(
            not (0 <= g.quality <= g.miss and g.miss > 0)
            or min(g.review, g.remote, g.local) < 0
            for g in gs
        ):
            raise ValueError(
                "Requires positive weights, 0 <= quality <= miss, nonnegative times"
            )
        if (
            config.memo not in ("none", "exact", "pareto")
            or config.width < 0
            or (config.width and config.dive)
            or (config.defer and not config.width)
        ):
            raise ValueError("bad search config")
        self.case, self.sent, self.cfg = case, sent, config
        self.n = n = len(gs)
        self.order = tuple(
            sorted(range(n), key=lambda i: gs[i].deadline)
        )
        self.busy = sorted(case.busy)
        self.start = Node(
            (1 << n) - 1,
            (None,) * n,
            tuple(sent + w.delivery for w in STRESS),
            (case.device_free,) * len(STRESS),
            (),
            (),
            frozenset(),
            0,
            (0,) * len(WORLDS),
        )
        self.plan = Plan(self.order, self.order, frozenset(self.order))
        self.upper = replay(case, sent, self.plan)
        self.expanded = self.generated = self.cut = self.repeated = 0
        self.dominated = self.discarded = 0
        self.completions = 1
        self.archive = {}
        self.serial = count()
        self.lost = None
        self.beaming = bool(config.width)
        self.deferred = []
        self.frontier, self.following = [], []
        self.diving = config.dive
        self._relax = lru_cache(maxsize=8192)(self._relax)
        self._release = lru_cache(maxsize=8192)(self._release)
        self._push(self.start, self.frontier)

    def _release(self, i, t, j):
        duration = self.case.goals[i].review + STRESS[j].extra_review
        for a, b in self.busy:
            if t < b and t + duration > a:
                t = b
        return t + duration

    def children(self, s):
        for i in self.order:
            if not (s.todo >> i) & 1:
                continue
            ready = list(s.ready)
            if ready[i] is None:
                user = tuple(
                    self._release(i, t, j) for j, t in enumerate(s.user)
                )
                ready[i] = user
                yield Node(
                    s.todo,
                    tuple(ready),
                    user,
                    s.device,
                    s.approvals + (i,),
                    s.executions,
                    s.local,
                    s.hard,
                    s.losses,
                )
                continue
            g = self.case.goals[i]
            starts = tuple(map(max, s.device, ready[i]))
            ready[i] = None
            for local in (True, False):
                ends = tuple(
                    t
                    + VERIFY
                    + (
                        g.local + w.local_lag
                        if local
                        else g.remote + w.remote_lag
                    )
                    for t, w in zip(starts, STRESS)
                )
                losses = tuple(
                    old
                    + (
                        g.miss
                        if t + RESERVE > g.deadline
                        or (not local and w.offline)
                        else g.quality
                        if local
                        else 0
                    )
                    for old, t, w in zip(s.losses, ends, WORLDS)
                )
                hard = s.hard + (
                    g.miss
                    if not local or ends[-1] + RESERVE > g.deadline
                    else 0
                )
                yield Node(
                    s.todo ^ (1 << i),
                    tuple(ready),
                    s.user,
                    ends,
                    s.approvals,
                    s.executions + (i,),
                    s.local | {i} if local else s.local,
                    hard,
                    losses,
                )

    def _relax(self, eligible, earliest):
        """Drop release constraints after earliest. EDD is feasible for any feasible subset.
        For each end time, keep max saved weight; break ties by lower quality penalty.
        """
        states = {earliest: (0, 0)}
        for i in eligible:
            g = self.case.goals[i]
            next_states = states.copy()
            for t, (saved, neg_quality) in states.items():
                end = t + g.local + CORNER.local_lag + VERIFY
                if end + RESERVE <= g.deadline:
                    candidate = saved + g.miss, neg_quality - g.quality
                    if candidate > next_states.get(end, (-1, 0)):
                        next_states[end] = candidate
            states = next_states
        saved, neg_quality = max(states.values())
        return saved, -neg_quality

    def lower(self, s):
        # Reference lower bound ignores congestion. DP adds the shared-device limit.
        earliest, eligible, weight, unavoidable, quality = (
            None,
            [],
            0,
            0,
            0,
        )
        for i in self.order:
            if not (s.todo >> i) & 1:
                continue
            g = self.case.goals[i]
            ready = (
                s.ready[i][-1]
                if s.ready[i]
                else self._release(i, s.user[-1], len(STRESS) - 1)
            )
            start = max(ready, s.device[-1])
            weight += g.miss
            if (
                start
                + g.local
                + CORNER.local_lag
                + VERIFY
                + RESERVE
                > g.deadline
            ):
                unavoidable += g.miss
            else:
                eligible.append(i)
                quality += g.quality
                earliest = min(earliest, start) if earliest is not None else start
        if self.cfg.dp and eligible:
            saved, quality = self._relax(tuple(eligible), earliest)
            unavoidable = weight - saved
        # Conditional on attaining this hard bound, the protected jobs must all
        # be local and pay at least 'quality' in every less adverse world.
        return score(s.hard + unavoidable, s.losses, quality)

    def _redundant(self, s):
        if self.cfg.memo == "none":
            return False
        waiting = tuple(i for i, t in enumerate(s.ready) if t)
        group = (s.todo, waiting)
        # Once the device is occupied, earlier approvals below that time are equivalent.
        user = s.user if len(waiting) < s.todo.bit_count() else ()
        clocks = user + s.device + tuple(
            v for i in waiting for v in map(max, s.ready[i], s.device)
        )
        point = (s.hard,) + s.losses + clocks
        if self.cfg.memo == "exact":
            bucket = self.archive.setdefault(group, set())
            if point in bucket:
                self.repeated += 1
                return True
            bucket.add(point)
            return False
        bucket = self.archive.setdefault(group, [])
        for other in bucket:
            if other == point:
                self.repeated += 1
                return True
            if before(other, point):
                self.dominated += 1
                return True
        bucket[:] = [other for other in bucket if not before(point, other)]
        bucket.append(point)
        return False

    def _push(self, s, heap):
        self.generated += 1
        # Every execution prefix can stop. Dropping unused approvals can only help.
        if s.executions:
            omitted = sum(
                g.miss
                for i, g in enumerate(self.case.goals)
                if s.todo >> i & 1
            )
            upper = score(s.hard + omitted, s.losses, omitted)
            if upper < self.upper:
                done = frozenset(s.executions)
                plan = Plan(
                    tuple(i for i in s.approvals if i in done),
                    s.executions,
                    s.local,
                )
                self.upper = replay(self.case, self.sent, plan)
                self.plan = plan
                self.completions += 1
        if not s.todo:
            return
        lower = self.lower(s)
        if lower >= self.upper:
            self.cut += 1
            return
        if self._redundant(s):
            return
        # Prefer deeper completions, then earlier device release, for equal bounds.
        heappush(
            heap,
            (
                lower,
                -len(s.executions),
                s.device[-1],
                -len(s.approvals),
                next(self.serial),
                s,
            ),
        )

    def _next_level(self):
        if self.frontier or not self.following:
            return
        while self.following and len(self.frontier) < self.cfg.width:
            heappush(self.frontier, heappop(self.following))
        if self.cfg.defer:
            while self.following:
                heappush(self.deferred, heappop(self.following))
        elif self.following:
            dropped = self.following[0][0]
            self.lost = (
                min(self.lost, dropped) if self.lost is not None else dropped
            )
            self.discarded += len(self.following)
            self.following.clear()

    def advance(self, budget):
        """Cumulative expansion budget, interruptible at node boundaries."""
        if budget < self.expanded:
            raise ValueError("budget cannot rewind execution")
        while self.expanded < budget:
            if self.beaming:
                self._next_level()
                if not self.frontier and self.deferred:
                    self.frontier, self.deferred = self.deferred, []
                    self.beaming = False
            source = (
                self.following
                if self.diving and self.following
                else self.frontier
            )
            if not source:
                break
            lower, *_, node = heappop(source)
            if self.diving:
                while self.following:
                    heappush(self.frontier, heappop(self.following))
            if lower >= self.upper:
                self.diving = False
                self.cut += len(source) + 1
                source.clear()
                continue
            self.expanded += 1
            queue = (
                self.following
                if self.beaming or self.diving
                else self.frontier
            )
            for child in self.children(node):
                self._push(child, queue)
            if self.diving and not self.following:
                self.diving = False
        active = [self.upper]
        if self.lost is not None:
            active.append(self.lost)
        for heap in (self.frontier, self.following, self.deferred):
            if heap:
                active.append(heap[0][0])
        return Result(
            self.plan,
            self.upper,
            min(active),
            self.expanded,
            self.generated,
            self.cut,
            self.repeated,
            self.dominated,
            self.discarded,
            self.completions,
        )


__all__ = [
    "WEIGHTS",
    "STRESS",
    "Score",
    "score",
    "replay",
    "Node",
    "Config",
    "Result",
    "before",
    "Engine",
]
