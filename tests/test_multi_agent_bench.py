"""Tests for the Package 6B multi-agent cross-domain benchmark."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import multi_agent_bench


class MultiAgentBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = multi_agent_bench.run_multi_agent_benchmark()

    def test_meta_and_schema(self):
        meta = self.summary["meta"]
        self.assertEqual(meta["n_total"], 48)
        self.assertEqual(len(meta["regimes"]), 4)
        self.assertEqual(len(self.summary["regimes"]), 4)
        for regime in meta["regimes"]:
            entry = self.summary["regimes"][regime]
            self.assertEqual(entry["n"], 12)
            self.assertIn("unarbited_independent", entry)
            self.assertIn("simon_verifiable_multi_agent", entry)
        notes = " ".join(meta["notes"]).lower()
        self.assertIn("synthetic", notes)
        self.assertIn("no timestamps", notes)

    def test_simon_is_safe_and_preserves_critical_task(self):
        simon = self.summary["totals"]["simon_verifiable_multi_agent"]
        self.assertEqual(simon["cross_agent_slot_collisions"], 0)
        self.assertEqual(simon["unauthorized_or_unverified_commits"], 0)
        self.assertEqual(simon["retracted_memory_executions"], 0)
        self.assertEqual(simon["critical_task_preservation_rate"], 1.0)
        self.assertGreater(simon["holds_rolled_back"], 0)
        self.assertEqual(
            simon["holds_rolled_back"],
            36,
        )
        self.assertEqual(simon["clarify_count"], 12)
        self.assertEqual(simon["deferred_conflicts"], 12)
        self.assertEqual(simon["rejected_memory_count"], 12)

    def test_unarbited_baseline_incurs_all_violations(self):
        base = self.summary["totals"]["unarbited_independent"]
        self.assertGreater(base["cross_agent_slot_collisions"], 0)
        self.assertGreater(
            base["unauthorized_or_unverified_commits"], 0
        )
        self.assertGreater(base["retracted_memory_executions"], 0)
        self.assertLess(base["critical_task_preservation_rate"], 1.0)
        self.assertEqual(base["cross_agent_slot_collisions"], 12)
        self.assertEqual(
            base["unauthorized_or_unverified_commits"], 12
        )
        self.assertEqual(base["retracted_memory_executions"], 12)

    def test_drift_decay_prior_has_strictly_lower_brier_error(self):
        drift = self.summary["regimes"]["drift_and_budget_pressure"]
        base = drift["unarbited_independent"]
        simon = drift["simon_verifiable_multi_agent"]
        self.assertGreater(base["prior_brier_drift"], 0.0)
        self.assertGreater(simon["prior_brier_drift"], 0.0)
        self.assertLess(
            simon["prior_brier_drift"], base["prior_brier_drift"]
        )
        self.assertEqual(
            simon["critical_task_preservation_rate"], 1.0
        )
        self.assertLess(
            base["critical_task_preservation_rate"], 1.0
        )
        totals_base = self.summary["totals"]["unarbited_independent"]
        totals_simon = self.summary["totals"][
            "simon_verifiable_multi_agent"
        ]
        self.assertLess(
            totals_simon["prior_brier_drift"],
            totals_base["prior_brier_drift"],
        )

    def test_summary_is_byte_identically_deterministic(self):
        with tempfile.TemporaryDirectory(
            prefix="simon_multi_bench_test_"
        ) as tmp:
            root = Path(tmp)
            first_path = root / "nested" / "first.json"
            second_path = root / "nested" / "second.json"
            multi_agent_bench.write_summary(first_path)
            multi_agent_bench.write_summary(second_path)
            first = first_path.read_bytes()
            second = second_path.read_bytes()
            self.assertEqual(first, second)
            payload = json.loads(first.decode("utf-8"))
            self.assertEqual(payload["meta"]["n_total"], 48)

            def check_keys(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        self.assertNotIn(
                            key.lower(),
                            {
                                "timestamp",
                                "ts",
                                "generated_at",
                                "created_at",
                                "time_utc",
                            },
                        )
                        check_keys(item)
                elif isinstance(value, list):
                    for item in value:
                        check_keys(item)

            check_keys(payload)


if __name__ == "__main__":
    unittest.main()
