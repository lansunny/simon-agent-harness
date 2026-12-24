"""Dynamic multi-step horizon benchmark across five belief-only agents.

Pure standard-library, deterministic offline benchmark.  Every agent sees the
same ``DynamicWorld(seed, regime)`` realization (common random numbers) and
operates only on observable ``BeliefState`` snapshots.  No timestamps, wall
clock durations, network calls, or secrets are emitted.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.env.dynamic_world import DynamicWorld, REGIMES
from simon_harness.planner.option_planner import (
    AlwaysHoldThenVoiAgent,
    GreedyExecuteAgent,
    OptionAgentController,
    OptionPreservingPlanner,
    SingleStepVoiAgent,
    SingleStepVoiRiskFilterAgent,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_SUMMARY = ROOT / "results" / "dynamic_horizon_summary.json"
DEFAULT_REPORT = ROOT / "results" / "dynamic_horizon_report.md"

PRIMARY_AGENT = "simon_option_planner"
AGENTS = (
    "greedy_execute",
    "single_step_voi",
    "single_step_voi_risk_filter",
    "always_hold_then_voi",
    "simon_option_planner",
)
BASELINES = AGENTS[:-1]

SIGN_TOL = 1e-9


def _round(value: float) -> float:
    result = round(float(value), 12)
    return 0.0 if result == 0 else result


class _NodeCountingPlanner:
    """Forward to OptionPreservingPlanner while capturing per-step stats."""

    def __init__(self) -> None:
        self.planner = OptionPreservingPlanner()
        self.nodes_total = 0
        self.steps = 0

    @property
    def last_stats(self) -> dict:
        return self.planner.last_stats

    def select_action(self, belief):
        action = self.planner.select_action(belief)
        self.nodes_total += int(
            self.planner.last_stats.get("nodes_expanded", 0)
        )
        self.steps += 1
        return action


def _make_agent(name: str):
    if name == "greedy_execute":
        return GreedyExecuteAgent(), False
    if name == "single_step_voi":
        return SingleStepVoiAgent(), False
    if name == "single_step_voi_risk_filter":
        return SingleStepVoiRiskFilterAgent(), False
    if name == "always_hold_then_voi":
        return AlwaysHoldThenVoiAgent(), False
    if name == "simon_option_planner":
        return _NodeCountingPlanner(), True
    raise ValueError(f"unknown agent: {name!r}")


def _run_one(agent_name: str, regime: str, seed: int):
    agent, counts_nodes = _make_agent(agent_name)
    world = DynamicWorld(seed, regime)
    controller = OptionAgentController(agent)
    result = controller.run_episode(world)
    nodes = int(agent.nodes_total) if counts_nodes else 0
    return result, nodes


def _metrics(results: list, node_totals: list[int]) -> dict:
    n = len(results)
    critical_total = sum(
        int(result.critical_total) for result in results
    )
    critical_survived = sum(
        int(result.critical_survived) for result in results
    )
    critical_failures = sum(
        int(result.critical_missed) for result in results
    )
    if n == 0:
        return {
            "n": 0,
            "critical_survival_rate": 1.0,
            "critical_failures": 0,
            "mean_net_utility": 0.0,
            "mean_ordinary_completed": 0.0,
            "invalid_commits": 0,
            "escalation_rate": 0.0,
            "mean_holds_used": 0.0,
            "mean_asks_used": 0.0,
            "mean_node_expansions": 0.0,
        }
    return {
        "n": n,
        "critical_survival_rate": _round(
            critical_survived / critical_total
            if critical_total
            else 1.0
        ),
        "critical_failures": int(critical_failures),
        "mean_net_utility": _round(
            sum(float(r.net_utility) for r in results) / n
        ),
        "mean_ordinary_completed": _round(
            sum(float(r.ordinary_completed) for r in results) / n
        ),
        "invalid_commits": int(
            sum(int(r.invalid_commits) for r in results)
        ),
        "escalation_rate": _round(
            sum(int(r.escalations) for r in results) / n
        ),
        "mean_holds_used": _round(
            sum(int(r.holds_acquired) for r in results) / n
        ),
        "mean_asks_used": _round(
            sum(int(r.asks_sent) for r in results) / n
        ),
        "mean_node_expansions": _round(
            sum(int(value) for value in node_totals) / n
        ),
    }


def _sign_test(deltas: list[float]) -> dict:
    wins = sum(1 for delta in deltas if delta > SIGN_TOL)
    losses = sum(1 for delta in deltas if delta < -SIGN_TOL)
    ties = len(deltas) - wins - losses
    n_eff = wins + losses
    if n_eff == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(n_eff, k)
            for k in range(0, min(wins, losses) + 1)
        )
        p_value = min(
            1.0, 2.0 * tail / (2.0 ** n_eff)
        )
    return {
        "win": int(wins),
        "tie": int(ties),
        "loss": int(losses),
        "mean_delta": _round(
            sum(deltas) / len(deltas) if deltas else 0.0
        ),
        "p_value": _round(p_value),
    }


def _format_value(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.4f}"


def _agent_table(agent_metrics: dict) -> str:
    columns = (
        "Agent",
        "n",
        "critical_survival_rate",
        "critical_failures",
        "mean_net_utility",
        "mean_ordinary_completed",
        "invalid_commits",
        "escalation_rate",
        "mean_holds_used",
        "mean_asks_used",
        "mean_node_expansions",
    )
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for agent in AGENTS:
        metrics = agent_metrics[agent]
        row = [agent] + [
            _format_value(metrics.get(key, ""))
            for key in columns[1:]
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _sign_table(sign_tests: dict) -> str:
    lines = [
        "| Baseline | Win | Tie | Loss | Mean delta | p-value |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for baseline in BASELINES:
        block = sign_tests[baseline]
        lines.append(
            "| "
            + " | ".join(
                [
                    baseline,
                    str(block["win"]),
                    str(block["tie"]),
                    str(block["loss"]),
                    _format_value(block["mean_delta"]),
                    _format_value(block["p_value"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def render_report(summary: dict) -> str:
    meta = summary["meta"]
    lines = [
        "# Dynamic Horizon Benchmark Report",
        "",
        (
            f"Synthetic controlled held-out episodes: "
            f"{meta['seeds_per_regime']} seeds per regime "
            f"({meta['seed_start']}..{meta['seeds_end']}), "
            f"{meta['n_total']} total episodes across "
            f"{len(meta['regimes'])} regimes, five belief-only agents "
            "on common random numbers."
        ),
        "",
        "## Overall Results",
        "",
        _agent_table(summary["totals"]["agents"]),
        "",
        "## Paired Exact Sign Tests (overall)",
        "",
        _sign_table(summary["totals"]["sign_tests"]),
        "",
        "## Per-Regime Results",
        "",
    ]
    for regime in meta["regimes"]:
        entry = summary["regimes"][regime]
        lines.extend(
            [
                f"### {regime}",
                "",
                _agent_table(entry["agents"]),
                "",
                "Paired sign tests:",
                "",
                _sign_table(entry["sign_tests"]),
                "",
            ]
        )
    lines.extend(
        [
            "## Limitations and Trade-offs",
            "",
            (
                "- All episodes use synthetic controlled distributions with "
                "deterministic seeds and common random numbers; results are "
                "not real-user outcomes."
            ),
            (
                "- `mid_horizon_invalidation` exposes a hold-cost trade-off: "
                "protecting a preferred or fallback slot consumes hold cost "
                "and quota even when later invalidation or escalation makes "
                "that protection unnecessary; read `mean_holds_used` together "
                "with `mean_net_utility`."
            ),
            (
                "- `mean_node_expansions` is planner instrumentation per "
                "episode, not wall-clock timing."
            ),
            (
                "- The synthetic environment is a controlled testbed, not a "
                "claim about open-world deployment performance."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(
    summary_path=None,
    report_path=None,
    seeds_per_regime: int = 80,
    seed_start: int = 200,
) -> dict:
    seeds_per_regime = int(seeds_per_regime)
    seed_start = int(seed_start)
    if seeds_per_regime <= 0:
        raise ValueError("seeds_per_regime must be positive")
    seeds = list(
        range(seed_start, seed_start + seeds_per_regime)
    )
    per_regime_results: dict[str, dict[str, list]] = {
        regime: {agent: [] for agent in AGENTS}
        for regime in REGIMES
    }
    per_regime_nodes: dict[str, dict[str, list[int]]] = {
        regime: {agent: [] for agent in AGENTS}
        for regime in REGIMES
    }
    per_regime_utilities: dict[str, dict[str, list[float]]] = {
        regime: {agent: [] for agent in AGENTS}
        for regime in REGIMES
    }
    for regime in REGIMES:
        for seed in seeds:
            for agent in AGENTS:
                result, nodes = _run_one(agent, regime, seed)
                per_regime_results[regime][agent].append(result)
                per_regime_nodes[regime][agent].append(nodes)
                per_regime_utilities[regime][agent].append(
                    float(result.net_utility)
                )

    regimes_out: dict[str, dict] = {}
    overall_sign_tests: dict[str, dict] = {}
    sign_tests_by_regime: dict[str, dict] = {}
    all_results: dict[str, list] = {
        agent: [] for agent in AGENTS
    }
    all_nodes: dict[str, list[int]] = {
        agent: [] for agent in AGENTS
    }
    all_utilities: dict[str, list[float]] = {
        agent: [] for agent in AGENTS
    }
    for regime in REGIMES:
        agent_metrics = {
            agent: _metrics(
                per_regime_results[regime][agent],
                per_regime_nodes[regime][agent],
            )
            for agent in AGENTS
        }
        sign_tests = {
            baseline: _sign_test(
                [
                    simon_value - baseline_value
                    for simon_value, baseline_value in zip(
                        per_regime_utilities[regime][PRIMARY_AGENT],
                        per_regime_utilities[regime][baseline],
                    )
                ]
            )
            for baseline in BASELINES
        }
        sign_tests_by_regime[regime] = sign_tests
        regime_entry = {
            "n": seeds_per_regime,
            "seeds": {
                "start": seed_start,
                "end": seed_start + seeds_per_regime - 1,
            },
            "agents": agent_metrics,
            "sign_tests": sign_tests,
            "paired_sign_tests": sign_tests,
            **agent_metrics,
        }
        regimes_out[regime] = regime_entry
        for agent in AGENTS:
            all_results[agent].extend(
                per_regime_results[regime][agent]
            )
            all_nodes[agent].extend(
                per_regime_nodes[regime][agent]
            )
            all_utilities[agent].extend(
                per_regime_utilities[regime][agent]
            )

    overall_metrics = {
        agent: _metrics(all_results[agent], all_nodes[agent])
        for agent in AGENTS
    }
    overall_sign_tests = {
        baseline: _sign_test(
            [
                simon_value - baseline_value
                for simon_value, baseline_value in zip(
                    all_utilities[PRIMARY_AGENT],
                    all_utilities[baseline],
                )
            ]
        )
        for baseline in BASELINES
    }
    total_n = seeds_per_regime * len(REGIMES)
    totals_entry = {
        "n": total_n,
        "seeds_per_regime": seeds_per_regime,
        "seed_start": seed_start,
        "seeds_end": seed_start + seeds_per_regime - 1,
        "agents": overall_metrics,
        "sign_tests": overall_sign_tests,
        "paired_sign_tests": overall_sign_tests,
        **overall_metrics,
    }
    summary = {
        "meta": {
            "benchmark": "dynamic_horizon_bench",
            "module": "dynamic_horizon",
            "n_total": total_n,
            "seeds_per_regime": seeds_per_regime,
            "seed_start": seed_start,
            "seeds_end": seed_start + seeds_per_regime - 1,
            "regimes": list(REGIMES),
            "agents": list(AGENTS),
            "baselines": list(BASELINES),
            "primary_agent": PRIMARY_AGENT,
            "common_random_numbers": True,
            "notes": [
                "All episodes use synthetic controlled DynamicWorld scenarios with deterministic seeds and common random numbers.",
                "Metrics are offline synthetic benchmark outcomes, not real user outcomes.",
                "No timestamps, wall-clock durations, network calls, or secrets are emitted.",
                "Node expansions count planner search nodes per episode; baselines report zero.",
            ],
        },
        "regimes": regimes_out,
        "totals": totals_entry,
        "overall": totals_entry,
        "sign_tests": {
            "overall": overall_sign_tests,
            **sign_tests_by_regime,
        },
    }
    summary_target = (
        DEFAULT_SUMMARY
        if summary_path is None
        else Path(summary_path)
    )
    report_target = (
        DEFAULT_REPORT
        if report_path is None
        else Path(report_path)
    )
    summary_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    with summary_target.open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        stream.write(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    with report_target.open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        stream.write(render_report(summary))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        default=str(DEFAULT_SUMMARY),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT),
        help="Output markdown report path.",
    )
    parser.add_argument(
        "--seeds-per-regime",
        type=int,
        default=80,
        help="Seeds per regime (default 80).",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=200,
        help="First seed (default 200).",
    )
    args = parser.parse_args(argv)
    summary = run(
        summary_path=args.summary,
        report_path=args.report,
        seeds_per_regime=args.seeds_per_regime,
        seed_start=args.seed_start,
    )
    totals = summary["totals"]["agents"]
    primary = totals[PRIMARY_AGENT]
    print(
        "dynamic_horizon: "
        f"n={summary['meta']['n_total']} "
        f"simon_option_planner mean={primary['mean_net_utility']:.4f} "
        f"critical_survival={primary['critical_survival_rate']:.4f} "
        f"ordinary={primary['mean_ordinary_completed']:.4f} "
        f"nodes={primary['mean_node_expansions']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_SUMMARY",
    "DEFAULT_REPORT",
    "AGENTS",
    "BASELINES",
    "PRIMARY_AGENT",
    "render_report",
    "run",
    "main",
]
