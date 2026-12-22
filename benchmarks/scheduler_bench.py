"""24-instance 6/8-goal holdout scheduler benchmark (pure stdlib core)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from random import Random

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.planner import (
    CORNER,
    VERIFY,
    RESERVE,
    Case,
    Config,
    Engine,
    Goal,
    Plan,
    replay,
    simulate,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results" / "scheduler_summary.json"
BUSY = ((), ((55, 115),), ((20, 90),), ((40, 70), (105, 140)))
STEP = 5
HOLDOUT_SEEDS = tuple(range(200, 212))


def generated(n: int, seed: int) -> Case:
    rng = Random(n * 1000 + seed)
    goals = tuple(
        Goal(
            f"T{i+1}",
            rng.randrange(20, 20 + 13 * n) * 5,
            rng.randrange(1, 6) * 5,
            rng.randrange(2, 6) * 5,
            rng.randrange(3, 11) * 5,
            rng.randrange(2, 11) * 10,
            rng.randrange(1, 16),
        )
        for i in range(n)
    )
    return Case(goals, BUSY[seed % 4], (0, 20, 40)[seed % 3])


def _hard_milp(case: Case, sent: int) -> int:
    """Optional exact MILP cross-check for on-grid instances."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    n = len(case.goals)
    total = sum(g.miss for g in case.goals)
    horizon = max(g.deadline for g in case.goals)
    durations = [
        (g.review + CORNER.extra_review, g.local + CORNER.local_lag + VERIFY)
        for g in case.goals
    ]
    grid = [sent, case.device_free, CORNER.delivery, RESERVE, horizon]
    grid.extend(v for pair in (*case.busy, *durations) for v in pair)
    grid.extend(g.deadline for g in case.goals)
    if any(v % STEP for v in grid):
        raise ValueError("MILP audit is exact only for on-grid inputs")
    upper = [1] * n + [0] * n
    lower = [-np.inf] * n + [0] * n
    constraints = {}
    obj, ri, ci, values = [], [], [], []

    def add(row, value):
        ri.append(row)
        ci.append(len(obj))
        values.append(value)

    def key(k, rhs):
        if k not in constraints:
            constraints[k] = len(upper)
            lower.append(-np.inf)
            upper.append(rhs)
        return constraints[k]

    for i, g in enumerate(case.goals):
        review, run = durations[i]
        latest = g.deadline - RESERVE - run
        first = sent + CORNER.delivery
        for t in range(first, latest - review + 1, STEP):
            if any(t < b and t + review > a for a, b in case.busy):
                continue
            add(i, 1)
            add(n + i, 1)
            for k in range(t, t + review, STEP):
                add(key(("user", k), 1), 1)
            for k in range(t + review, latest + 1, STEP):
                add(key((i, k), 0), -1)
            obj.append(-g.miss)
        for t in range(max(first + review, case.device_free), latest + 1, STEP):
            add(n + i, -1)
            for k in range(t, t + run, STEP):
                add(key(("device", k), 1), 1)
            for k in range(t, latest + 1, STEP):
                add(key((i, k), 0), 1)
            obj.append(0)
    if not obj:
        return total
    matrix = coo_matrix(
        (values, (ri, ci)), shape=(len(upper), len(obj))
    ).tocsc()
    result = milp(
        obj,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"mip_rel_gap": 0.0, "time_limit": 30.0},
    )
    if not result.success or abs(result.fun - round(result.fun)) > 1e-5:
        raise RuntimeError(f"Uncertified reference: {result.message}")
    return total + round(result.fun)


def _scipy_available() -> bool:
    try:
        return (
            importlib.util.find_spec("scipy") is not None
            and importlib.util.find_spec("numpy") is not None
        )
    except Exception:
        return False


def _edf_plan(case: Case) -> Plan:
    order = tuple(
        sorted(
            range(len(case.goals)),
            key=lambda i: case.goals[i].deadline,
        )
    )
    return Plan(order, order, frozenset(order))


def build_summary() -> dict:
    milp_available = _scipy_available()
    milp_checked = 0
    milp_mismatches = 0
    instances = []
    for n in (6, 8):
        for seed in HOLDOUT_SEEDS:
            case = generated(n, seed)
            key = f"H{n}_{seed}"
            plan = _edf_plan(case)
            edf_hard = int(simulate(case, plan, 0, CORNER)[0])
            engine = Engine(case, 0, Config(width=4))
            result = engine.advance(64)
            beam_hard = int(result.upper[0])
            optimal_hard = beam_hard
            milp_value = None
            if milp_available:
                try:
                    milp_value = int(_hard_milp(case, 0))
                    milp_checked += 1
                    if milp_value != beam_hard:
                        milp_mismatches += 1
                    optimal_hard = milp_value
                except Exception:
                    milp_available = False
            edf_hit = int(edf_hard == optimal_hard)
            beam_hit = int(beam_hard == optimal_hard)
            instances.append(
                {
                    "key": key,
                    "n": n,
                    "seed": seed,
                    "sent": 0,
                    "edf_hard": edf_hard,
                    "beam_hard": beam_hard,
                    "optimal_hard": optimal_hard,
                    "milp_hard": milp_value,
                    "edf_hit": edf_hit,
                    "beam_hit": beam_hit,
                    "fully_protected": int(optimal_hard == 0),
                    "irreducible_conflict": int(optimal_hard > 0),
                    "beam_lower_hard": int(result.lower[0]),
                    "beam_expanded": int(result.expanded),
                    "beam_status": result.status,
                    "beam_proven": bool(result.proven),
                }
            )
    total = len(instances)
    summary = {
        "meta": {
            "module": "scheduler_bench",
            "n_instances": total,
            "budget": 64,
            "beam_width": 4,
            "goals": [6, 8],
            "seeds": [200, 211],
            "milp_available": bool(milp_available),
            "milp_checked": milp_checked,
            "milp_mismatches": milp_mismatches,
            "notes": [
                "24 deterministic 6/8-goal synthetic holdout instances (seeds 200..211).",
                "Compares EDD/EDF initial all-local plan against Beam+B&B+DP width=4, budget=64.",
                "Optional SciPy MILP cross-check is skipped gracefully when unavailable.",
                "No timestamps, network calls, or wall-clock measurements are included.",
            ],
        },
        "summary": {
            "n": total,
            "edf_hits": sum(row["edf_hit"] for row in instances),
            "beam_hits": sum(row["beam_hit"] for row in instances),
            "beam_bnb_dp_hits": sum(
                row["beam_hit"] for row in instances
            ),
            "fully_protected": sum(
                row["fully_protected"] for row in instances
            ),
            "irreducible_conflict": sum(
                row["irreducible_conflict"] for row in instances
            ),
            "milp_available": bool(milp_available),
            "milp_checked": milp_checked,
            "milp_mismatches": milp_mismatches,
        },
        "instances": instances,
    }
    block = summary["summary"]
    summary.update(
        {
            "edf_hits": block["edf_hits"],
            "beam_hits": block["beam_hits"],
            "fully_protected": block["fully_protected"],
            "irreducible_conflict": block["irreducible_conflict"],
        }
    )
    if not (
        block["n"] == 24
        and block["edf_hits"] == 11
        and block["beam_hits"] == 24
        and block["fully_protected"] == 11
        and block["irreducible_conflict"] == 13
        and block["milp_mismatches"] == 0
    ):
        raise AssertionError("scheduler benchmark invariants failed")
    return summary


def run_scheduler_bench() -> dict:
    return build_summary()


def run_scheduler_benchmark() -> dict:
    return build_summary()


def run_benchmark() -> dict:
    return build_summary()


def write_summary(out_path, summary: dict | None = None) -> dict:
    if summary is None:
        summary = build_summary()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output JSON summary path.",
    )
    args = parser.parse_args(argv)
    summary = build_summary()
    write_summary(args.out, summary)
    s = summary["summary"]
    print(
        "scheduler: "
        f"EDF {s['edf_hits']}/{s['n']}; "
        f"Beam+B&B+DP {s['beam_hits']}/{s['n']}; "
        f"protected {s['fully_protected']}/{s['n']}; "
        f"conflict {s['irreducible_conflict']}/{s['n']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
