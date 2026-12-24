"""Tests for the dynamic-horizon belief-only agent benchmark."""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import dynamic_horizon_bench
from simon_harness.env.dynamic_world import REGIMES


REQUIRED_AGENTS = {
    "greedy_execute",
    "single_step_voi",
    "single_step_voi_risk_filter",
    "always_hold_then_voi",
    "simon_option_planner",
}
AGENT_METRICS = {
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
}
SIGN_KEYS = {"win", "tie", "loss", "mean_delta", "p_value"}


def _assert_no_forbidden_keys(testcase, value):
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            testcase.assertNotIn(
                lowered,
                {
                    "timestamp",
                    "ts",
                    "generated_at",
                    "created_at",
                    "time_utc",
                    "api_key",
                    "secret",
                    "password",
                },
            )
            _assert_no_forbidden_keys(testcase, item)
    elif isinstance(value, list):
        for item in value:
            _assert_no_forbidden_keys(testcase, item)


def _assert_schema(testcase, summary, expected_n, seeds_per_regime):
    testcase.assertEqual(summary["meta"]["n_total"], expected_n)
    testcase.assertEqual(
        summary["meta"]["seeds_per_regime"], seeds_per_regime
    )
    testcase.assertEqual(
        set(summary["meta"]["regimes"]), set(REGIMES)
    )
    testcase.assertEqual(
        set(summary["meta"]["agents"]), REQUIRED_AGENTS
    )
    testcase.assertEqual(
        set(summary["meta"]["baselines"]),
        REQUIRED_AGENTS - {"simon_option_planner"},
    )
    testcase.assertEqual(
        summary["totals"]["n"], expected_n
    )
    testcase.assertEqual(
        set(summary["totals"]["agents"]), REQUIRED_AGENTS
    )
    testcase.assertEqual(
        set(summary["regimes"]), set(REGIMES)
    )
    for agent in REQUIRED_AGENTS:
        metrics = summary["totals"]["agents"][agent]
        testcase.assertTrue(
            AGENT_METRICS <= set(metrics), agent
        )
        testcase.assertEqual(metrics["n"], expected_n)
        if agent != "simon_option_planner":
            testcase.assertEqual(
                metrics["mean_node_expansions"], 0.0
            )
        for baseline in REQUIRED_AGENTS - {
            "simon_option_planner"
        }:
            block = summary["totals"]["sign_tests"][baseline]
            testcase.assertEqual(set(block), SIGN_KEYS)
            testcase.assertGreaterEqual(block["p_value"], 0.0)
            testcase.assertLessEqual(block["p_value"], 1.0)
    for regime in REGIMES:
        entry = summary["regimes"][regime]
        testcase.assertEqual(entry["n"], seeds_per_regime)
        testcase.assertEqual(
            set(entry["agents"]), REQUIRED_AGENTS
        )
        testcase.assertEqual(
            set(entry["sign_tests"]),
            REQUIRED_AGENTS - {"simon_option_planner"},
        )
        for agent in REQUIRED_AGENTS:
            metrics = entry["agents"][agent]
            testcase.assertTrue(
                AGENT_METRICS <= set(metrics), (regime, agent)
            )
            testcase.assertEqual(metrics["n"], seeds_per_regime)
            if agent != "simon_option_planner":
                testcase.assertEqual(
                    metrics["mean_node_expansions"], 0.0
                )
    _assert_no_forbidden_keys(testcase, summary)


class DynamicHorizonBenchTests(unittest.TestCase):
    def test_small_run_schema_determinism_and_default_workload(self):
        signature = inspect.signature(
            dynamic_horizon_bench.run
        )
        self.assertEqual(
            signature.parameters["seeds_per_regime"].default,
            80,
        )
        self.assertEqual(
            signature.parameters["seed_start"].default,
            200,
        )
        self.assertEqual(len(REGIMES), 4)
        self.assertEqual(80 * 4, 320)
        self.assertEqual(
            Path(dynamic_horizon_bench.DEFAULT_SUMMARY).name,
            "dynamic_horizon_summary.json",
        )
        self.assertEqual(
            Path(dynamic_horizon_bench.DEFAULT_REPORT).name,
            "dynamic_horizon_report.md",
        )
        with tempfile.TemporaryDirectory(
            prefix="simon_dynamic_bench_test_"
        ) as tmp:
            root = Path(tmp)
            s1 = root / "a" / "summary.json"
            r1 = root / "a" / "report.md"
            s2 = root / "b" / "summary.json"
            r2 = root / "b" / "report.md"
            first = dynamic_horizon_bench.run(
                summary_path=s1,
                report_path=r1,
                seeds_per_regime=8,
                seed_start=200,
            )
            second = dynamic_horizon_bench.run(
                summary_path=s2,
                report_path=r2,
                seeds_per_regime=8,
                seed_start=200,
            )
            self.assertEqual(first, second)
            self.assertEqual(
                s1.read_bytes(), s2.read_bytes()
            )
            self.assertEqual(
                r1.read_bytes(), r2.read_bytes()
            )
            loaded = json.loads(
                s1.read_text(encoding="utf-8")
            )
            _assert_schema(self, loaded, 32, 8)
            report = r1.read_text(encoding="utf-8")
            self.assertIn("Overall Results", report)
            self.assertIn("Per-Regime Results", report)
            self.assertIn("Limitations and Trade-offs", report)
            self.assertIn(
                "mid_horizon_invalidation", report
            )
            self.assertIn("synthetic controlled", report.lower())
            self.assertTrue(s1.read_bytes().endswith(b"\n"))
            self.assertTrue(r1.read_bytes().endswith(b"\n"))

        if Path(dynamic_horizon_bench.DEFAULT_SUMMARY).is_file():
            default_summary = json.loads(
                Path(
                    dynamic_horizon_bench.DEFAULT_SUMMARY
                ).read_text(encoding="utf-8")
            )
            _assert_schema(self, default_summary, 320, 80)

    def test_core_empirical_invariants_on_twenty_seeds(self):
        with tempfile.TemporaryDirectory(
            prefix="simon_dynamic_empirical_"
        ) as tmp:
            summary = dynamic_horizon_bench.run(
                summary_path=Path(tmp) / "summary.json",
                report_path=Path(tmp) / "report.md",
                seeds_per_regime=20,
                seed_start=200,
            )
            _assert_schema(self, summary, 80, 20)
            simon_total = summary["totals"]["agents"][
                "simon_option_planner"
            ]
            self.assertEqual(
                simon_total["critical_survival_rate"], 1.0
            )
            for regime in REGIMES:
                simon = summary["regimes"][regime][
                    "agents"
                ]["simon_option_planner"]
                self.assertEqual(
                    simon["critical_survival_rate"], 1.0,
                    regime,
                )

            hold = summary["regimes"]["hold_enables_ask"][
                "agents"
            ]
            self.assertGreater(
                hold["simon_option_planner"][
                    "mean_net_utility"
                ],
                hold["single_step_voi_risk_filter"][
                    "mean_net_utility"
                ],
            )
            delayed = summary["regimes"]["delayed_silence"][
                "agents"
            ]
            self.assertGreater(
                delayed["simon_option_planner"][
                    "mean_net_utility"
                ],
                delayed["single_step_voi_risk_filter"][
                    "mean_net_utility"
                ],
            )
            shared = summary["regimes"]["shared_contention"][
                "agents"
            ]
            self.assertGreater(
                shared["simon_option_planner"][
                    "mean_net_utility"
                ],
                shared["always_hold_then_voi"][
                    "mean_net_utility"
                ],
            )


if __name__ == "__main__":
    unittest.main()
