"""Thin offline runner for the Safe-VOI benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.planner import safe_voi

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results" / "voi_guard_summary.json"


def run(out_path=None, n_per_regime: int = 128) -> dict:
    summary = safe_voi.run_benchmark(n_per_regime=n_per_regime)
    if out_path is not None:
        safe_voi.write_summary(out_path, summary)
    return summary


def run_voi_guard_bench(out_path=None, n_per_regime: int = 128) -> dict:
    return run(out_path=out_path, n_per_regime=n_per_regime)


def run_benchmark(out_path=None, n_per_regime: int = 128) -> dict:
    return run(out_path=out_path, n_per_regime=n_per_regime)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--n-per-regime",
        type=int,
        default=128,
        help="Cases per regime (default 128).",
    )
    args = parser.parse_args(argv)
    summary = run(args.out, n_per_regime=args.n_per_regime)
    totals = summary["totals"]
    verification = summary["meta"]["verification"]
    print(
        "voi_guard: "
        f"critical violations "
        f"{verification['critical_safety']['safe_voi_pruned_violations']}"
        f"/{totals['n']}; "
        f"pruned==exact "
        f"{verification['pruned_matches_safe_exact']['matched']}"
        f"/{verification['pruned_matches_safe_exact']['total']}; "
        f"plan_eval_reduction="
        f"{totals['plan_evaluations']['reduction_vs_full_pct']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
