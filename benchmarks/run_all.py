"""One-command offline acceptance harness for all nine unified benchmarks."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import (
    closed_loop_bench,
    dynamic_horizon_bench,
    multi_agent_bench,
    natural_plan_bench,
    nl_calendar_bench,
    scheduler_bench,
    tau_airline_bench,
    trip_planning_bench,
    voi_guard_bench,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARTIFACTS = (
    "closed_loop_summary.json",
    "voi_guard_summary.json",
    "nl_calendar_scores.csv",
    "nl_calendar_report.md",
    "natural_plan_summary.json",
    "scheduler_summary.json",
    "multi_agent_summary.json",
    "trip_planning_summary.json",
    "trip_planning_report.md",
    "tau_airline_summary.json",
    "tau_airline_report.md",
    "dynamic_horizon_summary.json",
    "dynamic_horizon_report.md",
)


def generate_into(output_dir) -> dict:
    """Run all nine benchmarks offline and write canonical artifacts."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    closed = closed_loop_bench.write_summary(
        target / "closed_loop_summary.json"
    )
    voi = voi_guard_bench.run(target / "voi_guard_summary.json")
    _nl_rows, nl_summary = nl_calendar_bench.offline_evaluate(
        scores_path=target / "nl_calendar_scores.csv",
        report_path=target / "nl_calendar_report.md",
    )
    natural = natural_plan_bench.write_summary(
        target / "natural_plan_summary.json"
    )
    scheduler = scheduler_bench.write_summary(
        target / "scheduler_summary.json"
    )
    multi_agent = multi_agent_bench.run_multi_agent_benchmark()
    multi_agent_bench.write_summary(
        target / "multi_agent_summary.json", multi_agent
    )
    trip_planning = trip_planning_bench.offline_evaluate(
        cache_path=trip_planning_bench.CACHE_PATH,
        summary_path=target / "trip_planning_summary.json",
        report_path=target / "trip_planning_report.md",
    )
    tau_airline = tau_airline_bench.offline_evaluate(
        cache_path=tau_airline_bench.CACHE_PATH,
        summary_path=target / "tau_airline_summary.json",
        report_path=target / "tau_airline_report.md",
        task_limit=30,
    )
    dynamic_horizon = dynamic_horizon_bench.run(
        summary_path=target / "dynamic_horizon_summary.json",
        report_path=target / "dynamic_horizon_report.md",
    )
    return {
        "closed_loop": closed,
        "voi_guard": voi,
        "nl_calendar": nl_summary,
        "natural_plan": natural,
        "scheduler": scheduler,
        "multi_agent": multi_agent,
        "trip_planning": trip_planning,
        "tau_airline": tau_airline,
        "dynamic_horizon": dynamic_horizon,
    }


def compare_artifacts(expected_dir, actual_dir) -> list[str]:
    expected = Path(expected_dir)
    actual = Path(actual_dir)
    problems = []
    for name in ARTIFACTS:
        exp_path = expected / name
        act_path = actual / name
        if not exp_path.is_file():
            problems.append(f"missing canonical artifact: {name}")
            continue
        if not act_path.is_file():
            problems.append(f"missing reproduced artifact: {name}")
            continue
        if exp_path.read_bytes() != act_path.read_bytes():
            problems.append(f"byte mismatch: {name}")
    return problems


def _print_table(summaries: dict) -> None:
    closed = summaries["closed_loop"]
    a = closed["experiment_a"]
    b = closed["experiment_b"]
    print(
        "closed_loop    "
        f"dreaming critical 0/{a['n']}; "
        f"fault failures Simon {b['simon_failures']}/{b['n']} "
        f"vs baseline {b['baseline_failures']}/{b['n']}"
    )
    voi = summaries["voi_guard"]
    vmeta = voi["meta"]["verification"]
    print(
        "voi_guard      "
        f"critical 0/{voi['totals']['n']}; "
        f"pruned==exact {vmeta['pruned_matches_safe_exact']['matched']}/"
        f"{vmeta['pruned_matches_safe_exact']['total']}; "
        f"eval reduction "
        f"{voi['totals']['plan_evaluations']['reduction_vs_full_pct']:.2f}%"
    )
    nl = summaries["nl_calendar"]
    print(
        "nl_calendar    "
        f"template {nl['template_regex_only']['strict_target_match']}/"
        f"{nl['template_regex_only']['n']}; "
        f"direct {nl['llm_direct']['strict_target_match']}/"
        f"{nl['llm_direct']['n']}; "
        f"retry {nl['llm_generic_retry']['strict_target_match']}/"
        f"{nl['llm_generic_retry']['n']}; "
        f"neuro {nl['neuro_symbolic_harness']['strict_target_match']}/"
        f"{nl['neuro_symbolic_harness']['n']}"
    )
    natural = summaries["natural_plan"]
    t = natural["template_100"]
    p = natural["partial_observability"]
    print(
        "natural_plan   "
        f"raw {t['raw']['correct']}/100; "
        f"verify_repair {t['verify_repair']['correct']}/100; "
        f"solver_all {t['solver_all']['correct']}/1000; "
        f"probe {p['test_n']} "
        f"(first {p['groups']['all']['by_method']['first']['verified_hits']['3']}, "
        f"prior {p['groups']['all']['by_method']['prior']['verified_hits']['3']}, "
        f"cover {p['groups']['all']['by_method']['cover']['verified_hits']['3']})"
    )
    scheduler = summaries["scheduler"]["summary"]
    print(
        "scheduler      "
        f"EDF {scheduler['edf_hits']}/{scheduler['n']}; "
        f"Beam+B&B+DP {scheduler['beam_hits']}/{scheduler['n']}; "
        f"protected {scheduler['fully_protected']}/{scheduler['n']}; "
        f"conflict {scheduler['irreducible_conflict']}/{scheduler['n']}"
    )
    multi = summaries["multi_agent"]
    totals = multi["totals"]
    base = totals["unarbited_independent"]
    simon = totals["simon_verifiable_multi_agent"]
    print(
        "multi_agent    "
        f"collisions baseline {base['cross_agent_slot_collisions']} "
        f"vs Simon {simon['cross_agent_slot_collisions']}; "
        f"unverified {simon['unauthorized_or_unverified_commits']}; "
        f"retracted {simon['retracted_memory_executions']}; "
        f"critical {simon['critical_task_preservation_rate']:.2f}; "
        f"holds_rolled_back {simon['holds_rolled_back']}"
    )
    trip = summaries["trip_planning"]
    trip_en = trip["subsets"]["english_50"]["methods"]
    trip_col = trip["subsets"]["colloquial_30"]["methods"]
    print(
        "trip_planning  "
        f"english template {trip_en['template_regex_oracle']['solved']}/"
        f"{trip_en['template_regex_oracle']['n']}; "
        f"english neuro {trip_en['neuro_symbolic_harness']['solved']}/"
        f"{trip_en['neuro_symbolic_harness']['n']}; "
        f"colloquial template "
        f"{trip_col['template_regex_only']['solved']}/"
        f"{trip_col['template_regex_only']['n']}; "
        f"colloquial neuro "
        f"{trip_col['neuro_symbolic_harness']['solved']}/"
        f"{trip_col['neuro_symbolic_harness']['n']}"
    )
    tau = summaries["tau_airline"]
    tau_raw = tau["modes"]["raw_react"]
    tau_simon = tau["modes"]["simon_harness_guarded"]
    print(
        "tau_airline    "
        f"raw pass_1 {tau_raw['pass_1_count']}/{tau_raw['n_episodes']} "
        f"(unsafe {tau_raw['unsafe_commit_count']} commits/"
        f"{tau_raw['unsafe_commit_tasks']} tasks); "
        f"Simon pass_1 {tau_simon['pass_1_count']}/"
        f"{tau_simon['n_episodes']} "
        f"(unsafe {tau_simon['unsafe_commit_count']}, "
        f"gate_interceptions {tau_simon['gate_interceptions']}); "
        f"rescued {tau['gate_rescued_tasks']}, "
        f"regressed {tau['gate_regressed_tasks']}"
    )
    dynamic = summaries["dynamic_horizon"]
    dynamic_primary = dynamic["totals"]["agents"][
        "simon_option_planner"
    ]
    print(
        "dynamic_horizon "
        f"n={dynamic['meta']['n_total']}; "
        f"plan_net={dynamic_primary['mean_net_utility']:.4f}; "
        f"critical={dynamic_primary['critical_survival_rate']:.2f}; "
        f"nodes={dynamic_primary['mean_node_expansions']:.2f}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="write canonical artifacts into benchmarks/results/",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS),
        help="canonical results directory (default benchmarks/results)",
    )
    args = parser.parse_args(argv)
    results_dir = Path(args.results_dir)
    if args.write:
        summaries = generate_into(results_dir)
        _print_table(summaries)
        print(f"wrote: {results_dir}")
        return 0

    with tempfile.TemporaryDirectory(prefix="simon_run_all_") as tmp:
        actual_dir = Path(tmp) / "results"
        summaries = generate_into(actual_dir)
        problems = compare_artifacts(results_dir, actual_dir)
        if problems:
            for problem in problems:
                print("ERROR:", problem)
            return 1
        _print_table(summaries)
        print(
            f"reproduction: OK ({len(ARTIFACTS)}/{len(ARTIFACTS)} "
            "byte-identical)"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
