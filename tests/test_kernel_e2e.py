"""End-to-end tests for the unified event-sourced HarnessKernel."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simon_harness.memory import ExperienceWiki
from simon_harness.planner import Case, Goal
from simon_harness.runtime import ConflictError, HarnessKernel
from simon_harness.runtime.resilience import (
    DependencyFailure,
    ExecutionScope,
    FailureKind,
)


NOW_TS = 1_700_000_000.0


def simple_case():
    return Case(
        (
            Goal("task", 200, 10, 20, 30, 100, 5),
            Goal("followup", 240, 10, 15, 25, 60, 4),
        ),
        (),
        0,
    )


class KernelEndToEndTests(unittest.TestCase):
    def test_review_gate_blocks_publication_and_retraction_fails_approval(self):
        with tempfile.TemporaryDirectory(prefix="simon_kernel_review_") as tmp:
            kernel = HarnessKernel(tmp)
            try:
                kernel.wiki.record_episode(
                    "ep_ctx",
                    "routine",
                    "general",
                    "拆分任务",
                    "completed",
                    feedback_text="顺利",
                    ts=NOW_TS - 10,
                )
                pending = kernel.submit_plan(
                    "job-review",
                    simple_case(),
                    0,
                    requires_review=True,
                    approved=False,
                    memory_deps={"episode_ids": ["ep_ctx"]},
                    now_ts=NOW_TS,
                )
                self.assertEqual(pending["status"], "awaiting_review")
                self.assertFalse(pending["published"])
                self.assertFalse(pending["approved"])
                self.assertGreaterEqual(pending["rev"], 1)

                # Authority gate: no executable alarm published to sink.
                self.assertEqual(kernel.effects("job-review"), [])
                self.assertEqual(
                    kernel.pair.workers["A"].due(pending["alert_at"]), []
                )

                # Cancelled execution scope aborts before any side effects.
                cancelled = ExecutionScope()
                cancelled.cancel("stop")
                with self.assertRaises(DependencyFailure) as caught:
                    kernel.submit_plan(
                        "job-scope",
                        simple_case(),
                        0,
                        scope=cancelled,
                        now_ts=NOW_TS,
                    )
                self.assertEqual(caught.exception.kind, FailureKind.CANCELLED)

                # Retracting the backing memory makes approval fail safely.
                retracted = kernel.retract_memory(
                    "ep_ctx", reason="invalid source", now_ts=NOW_TS
                )
                self.assertTrue(retracted["retracted"])
                approval = kernel.approve_plan(
                    "job-review", pending["rev"], now_ts=NOW_TS
                )
                self.assertEqual(approval["status"], "memory_invalid")
                self.assertFalse(approval["published"])
                self.assertFalse(approval["approved"])
                kernel.tick(pending["alert_at"], now_ts=NOW_TS)
                self.assertEqual(kernel.effects("job-review"), [])

                # A directly submitted plan with invalid memory aborts cleanly.
                invalid = kernel.submit_plan(
                    "job-invalid",
                    simple_case(),
                    0,
                    memory_deps={"episode_ids": ["ep_ctx"]},
                    now_ts=NOW_TS,
                )
                self.assertEqual(invalid["status"], "memory_invalid")
                self.assertFalse(invalid["published"])
                self.assertTrue(invalid["reasons"])
            finally:
                kernel.close()
        self.assertFalse(Path(tmp).exists())

    def test_approved_plan_publishes_and_fires(self):
        with tempfile.TemporaryDirectory(prefix="simon_kernel_approve_") as tmp:
            kernel = HarnessKernel(tmp)
            try:
                kernel.wiki.record_episode(
                    "ep_ok",
                    "routine",
                    "general",
                    "拆分任务",
                    "completed",
                    feedback_text="顺利",
                    ts=NOW_TS - 10,
                )
                pending = kernel.submit_plan(
                    "job-approved",
                    simple_case(),
                    0,
                    requires_review=True,
                    memory_deps={"episode_ids": ["ep_ok"]},
                    now_ts=NOW_TS,
                )
                self.assertEqual(pending["status"], "awaiting_review")
                approved = kernel.approve_plan(
                    "job-approved", pending["rev"], now_ts=NOW_TS
                )
                self.assertTrue(approved["published"])
                self.assertTrue(approved["approved"])
                self.assertEqual(approved["rev"], pending["rev"])
                self.assertEqual(approved["alert_at"], pending["alert_at"])

                kernel.tick(approved["alert_at"], fail_worker="A", now_ts=NOW_TS)
                rows = kernel.effects("job-approved")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][0], approved["rev"])
                self.assertEqual(rows[0][1], "B")

                # Approving again is idempotent and does not republish.
                again = kernel.approve_plan(
                    "job-approved", pending["rev"], now_ts=NOW_TS
                )
                self.assertTrue(again.get("duplicate"))
                self.assertEqual(len(kernel.effects("job-approved")), 1)
            finally:
                kernel.close()

    def test_retraction_cascade_blocks_published_alarm(self):
        with tempfile.TemporaryDirectory(prefix="simon_kernel_retract_") as tmp:
            kernel = HarnessKernel(tmp)
            try:
                kernel.wiki.record_episode(
                    "ep_ctx",
                    "routine",
                    "general",
                    "拆分任务",
                    "completed",
                    feedback_text="顺利",
                    ts=NOW_TS - 10,
                )
                published = kernel.submit_plan(
                    "job-cascade",
                    simple_case(),
                    0,
                    memory_deps={"episode_ids": ["ep_ctx"]},
                    now_ts=NOW_TS,
                )
                self.assertTrue(published["published"])
                result = kernel.retract_memory("ep_ctx", now_ts=NOW_TS)
                self.assertTrue(result["retracted"])
                self.assertGreaterEqual(result["invalidated_count"], 1)
                jobs = {item["job"] for item in result["invalidated"]}
                self.assertIn("job-cascade", jobs)

                kernel.tick(published["alert_at"], now_ts=NOW_TS)
                self.assertEqual(kernel.effects("job-cascade"), [])
            finally:
                kernel.close()

    def test_full_loop_restart_recovery_and_idempotency(self):
        with tempfile.TemporaryDirectory(prefix="simon_kernel_e2e_") as tmp:
            kernel = HarnessKernel(tmp)
            try:
                recorded = kernel.record_feedback(
                    "ep_seed",
                    "routine",
                    "general",
                    "先拆分任务。",
                    "completed",
                    feedback_text="很好",
                    observed_avail=1.0,
                    observed_reply=1.0,
                    ts=NOW_TS,
                    dream_now=True,
                )
                self.assertEqual(recorded["episode_id"], "ep_seed")
                self.assertIsNotNone(recorded["dream"])
                self.assertGreaterEqual(recorded["dream"]["wiki_version"], 1)

                submitted = kernel.submit_plan(
                    "job-e2e",
                    simple_case(),
                    0,
                    scene="routine",
                    domain="general",
                    budget=64,
                    memory_deps={"episode_ids": ["ep_seed"]},
                    now_ts=NOW_TS,
                )
                self.assertTrue(submitted["published"])
                self.assertGreaterEqual(submitted["rev"], 1)
                alert_at = submitted["alert_at"]
                self.assertGreaterEqual(alert_at, 0)

                kernel.tick(alert_at, fail_worker="A", now_ts=NOW_TS)
                rows = kernel.effects("job-e2e")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][0], submitted["rev"])
                self.assertEqual(rows[0][1], "B")
                # Duplicate tick cannot create a second receipt.
                kernel.tick(alert_at, now_ts=NOW_TS)
                self.assertEqual(len(kernel.effects("job-e2e")), 1)

                priors = kernel.estimate_priors(
                    "routine", domain="general", now_ts=NOW_TS
                )
                self.assertGreater(priors.avail_prior, 0.5)
                self.assertGreater(priors.reply_rate, 0.5)

                feedback = kernel.record_feedback(
                    "ep_second",
                    "routine",
                    "general",
                    "复盘并更新清单。",
                    "completed",
                    feedback_text="顺利完成",
                    observed_avail=1.0,
                    observed_reply=0.9,
                    ts=NOW_TS + 10,
                    dream_now=True,
                )
                self.assertFalse(feedback["duplicate"])
                self.assertEqual(feedback["dream"]["wiki_version"], 2)
                wiki_version = kernel.wiki.wiki_version
                seq_before = kernel.last_seq
                self.assertGreater(seq_before, 0)
            finally:
                kernel.close()

            # Fresh kernel over the same directory: persisted state and idempotency.
            reopened = HarnessKernel(tmp)
            try:
                self.assertIsNotNone(reopened.wiki.get_episode("ep_seed"))
                self.assertIsNotNone(reopened.wiki.get_episode("ep_second"))
                self.assertEqual(len(reopened.effects("job-e2e")), 1)
                self.assertEqual(reopened.last_seq, seq_before)

                duplicate_submit = reopened.submit_plan(
                    "job-e2e",
                    simple_case(),
                    0,
                    scene="routine",
                    domain="general",
                    budget=64,
                    memory_deps={"episode_ids": ["ep_seed"]},
                    now_ts=NOW_TS,
                )
                self.assertTrue(duplicate_submit["duplicate"])
                self.assertEqual(duplicate_submit["rev"], submitted["rev"])
                self.assertEqual(len(reopened.effects("job-e2e")), 1)

                duplicate_feedback = reopened.record_feedback(
                    "ep_second",
                    "routine",
                    "general",
                    "复盘并更新清单。",
                    "completed",
                    feedback_text="顺利完成",
                    observed_avail=1.0,
                    observed_reply=0.9,
                    ts=NOW_TS + 10,
                    dream_now=True,
                )
                self.assertTrue(duplicate_feedback["duplicate"])
                self.assertEqual(reopened.wiki.wiki_version, wiki_version)
                self.assertEqual(reopened.last_seq, seq_before)

                reopened.tick(alert_at, now_ts=NOW_TS)
                self.assertEqual(len(reopened.effects("job-e2e")), 1)
                self.assertTrue(reopened.consumed_event_ids())

                # A new revision on the same job continues the persisted revision.
                # Sink already has an active revision; replacement needs previous.
                with self.assertRaises(ConflictError):
                    reopened.submit_plan(
                        "job-e2e",
                        simple_case(),
                        5,
                        budget=64,
                        memory_deps={"episode_ids": ["ep_seed"]},
                        now_ts=NOW_TS + 20,
                    )
            finally:
                reopened.close()
        self.assertFalse(Path(tmp).exists())


if __name__ == "__main__":
    unittest.main()
