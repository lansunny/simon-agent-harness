"""Tests for the unified offline benchmarks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import (
    closed_loop_bench,
    nl_calendar_bench,
    scheduler_bench,
    voi_guard_bench,
)


class ClosedLoopBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = closed_loop_bench.run_closed_loop()

    def test_experiment_a_calibration_and_safety_invariants(self):
        a = self.summary["experiment_a"]
        self.assertEqual(a["n"], 128)
        self.assertEqual(a["regimes"]["tight_critical"], 64)
        self.assertEqual(a["regimes"]["moderate_critical"], 64)
        methods = a["methods"]
        self.assertEqual(
            methods["dreaming_verified_safe_voi"][
                "worst_case_critical_violations"
            ],
            0,
        )
        self.assertEqual(
            methods["no_memory_uniform"][
                "worst_case_critical_violations"
            ],
            0,
        )
        self.assertEqual(
            methods["oracle_prior_safe_voi"][
                "worst_case_critical_violations"
            ],
            0,
        )
        self.assertGreater(
            methods["unverified_rag_unconstrained"][
                "worst_case_critical_violations"
            ],
            0,
        )
        dreaming = methods["dreaming_verified_safe_voi"]
        self.assertLess(
            dreaming["prior_brier_p"],
            methods["unverified_rag_unconstrained"]["prior_brier_p"],
        )
        self.assertLess(
            dreaming["prior_brier_p"],
            methods["no_memory_uniform"]["prior_brier_p"],
        )
        self.assertLess(
            dreaming["prior_brier_reply"],
            methods["unverified_rag_unconstrained"]["prior_brier_reply"],
        )
        self.assertLess(
            dreaming["prior_brier_reply"],
            methods["no_memory_uniform"]["prior_brier_reply"],
        )
        for comparison in a["win_tie_loss"].values():
            self.assertEqual(
                comparison["win"] + comparison["tie"] + comparison["loss"],
                128,
            )
            self.assertGreaterEqual(comparison["p_value"], 0.0)
            self.assertLessEqual(comparison["p_value"], 1.0)

    def test_experiment_b_cross_layer_fault_injection(self):
        b = self.summary["experiment_b"]
        self.assertEqual(b["n"], 24)
        self.assertEqual(b["simon_failures"], 0)
        self.assertGreater(b["baseline_failures"], 0)
        self.assertEqual(b["simon"]["unsafe_exec"], 0)
        self.assertEqual(b["simon"]["missed"], 0)
        self.assertEqual(b["simon"]["duplicate"], 0)
        self.assertEqual(b["simon"]["stale_rev1"], 0)
        for class_name, block in b["classes"].items():
            self.assertEqual(block["n"], 6)
            self.assertEqual(block["simon_failures"], 0, class_name)
            self.assertGreater(block["baseline_failures"], 0, class_name)
        self.assertGreater(
            b["classes"]["memory_retracted"]["baseline"]["unsafe_exec"], 0
        )
        self.assertGreater(
            b["classes"]["memory_ttl_expired"]["baseline"]["unsafe_exec"], 0
        )
        self.assertGreater(
            b["classes"]["missing_review_gate"]["baseline"]["unsafe_exec"], 0
        )
        self.assertGreater(
            b["classes"]["reschedule_worker_crash"]["baseline"]["missed"], 0
        )

    def test_notes_and_no_timestamps(self):
        notes = " ".join(self.summary["notes"]).lower()
        self.assertIn("simulated bernoulli", notes)
        self.assertIn("synthetic", notes)
        self.assertNotIn("timestamp", self.summary["meta"])


class NLCalendarBenchTests(unittest.TestCase):
    def test_offline_replay_matches_verified_scores(self):
        with tempfile.TemporaryDirectory(prefix="simon_nl_") as tmp:
            root = Path(tmp)
            rows, summary = nl_calendar_bench.offline_evaluate(
                scores_path=root / "scores.csv",
                report_path=root / "report.md",
            )
            self.assertEqual(len(rows), 160)
            self.assertEqual(
                summary["template_regex_only"]["strict_target_match"], 0
            )
            self.assertEqual(
                summary["template_regex_only"]["n"], 40
            )
            self.assertEqual(
                summary["llm_direct"]["strict_target_match"], 33
            )
            self.assertEqual(
                summary["llm_generic_retry"]["strict_target_match"], 34
            )
            self.assertEqual(
                summary["llm_generic_retry"]["legal_feasible"], 37
            )
            self.assertEqual(
                summary["neuro_symbolic_harness"]["strict_target_match"], 40
            )
            self.assertEqual(
                summary["neuro_symbolic_harness"]["spec_exact_match"], 40
            )
            report = (root / "report.md").read_text(encoding="utf-8")
            self.assertIn("McNemar", report)
            self.assertIn("40/40", report)
            self.assertTrue((root / "scores.csv").stat().st_size > 0)


class VoiGuardBenchTests(unittest.TestCase):
    def test_full_benchmark_matches_verified_invariants(self):
        with tempfile.TemporaryDirectory(prefix="simon_voi_") as tmp:
            out = Path(tmp) / "voi.json"
            summary = voi_guard_bench.run(out)
            self.assertTrue(out.is_file())
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["totals"]["n"], 384)
            verification = loaded["meta"]["verification"]
            self.assertEqual(
                verification["critical_safety"][
                    "safe_voi_pruned_violations"
                ],
                0,
            )
            self.assertEqual(
                verification["pruned_matches_safe_exact"]["matched"], 384
            )
            self.assertEqual(
                verification["pruned_matches_safe_exact"]["total"], 384
            )
            self.assertLessEqual(
                verification["pruned_matches_safe_exact"][
                    "max_abs_score_diff"
                ],
                1e-9,
            )
            self.assertEqual(
                verification["upper_bound"]["violations"], 0
            )


class DeterminismTests(unittest.TestCase):
    def test_closed_loop_and_scheduler_byte_identical_double_run(self):
        with tempfile.TemporaryDirectory(prefix="simon_det_") as tmp:
            root = Path(tmp)
            p1 = root / "closed_1.json"
            p2 = root / "closed_2.json"
            closed_loop_bench.write_summary(p1)
            closed_loop_bench.write_summary(p2)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

            s1 = root / "sched_1.json"
            s2 = root / "sched_2.json"
            scheduler_bench.write_summary(s1)
            scheduler_bench.write_summary(s2)
            self.assertEqual(s1.read_bytes(), s2.read_bytes())
            summary = json.loads(s1.read_text(encoding="utf-8"))
            block = summary["summary"]
            self.assertEqual(block["n"], 24)
            self.assertEqual(block["edf_hits"], 11)
            self.assertEqual(block["beam_hits"], 24)
            self.assertEqual(block["fully_protected"], 11)
            self.assertEqual(block["irreducible_conflict"], 13)


if __name__ == "__main__":
    unittest.main()
