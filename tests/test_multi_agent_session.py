"""Tests for multi-agent arbitration, coordination, and durable sessions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simon_harness.agents import (
    AgentProposal,
    AgentSpec,
    MultiAgentCoordinator,
    VerifiableArbiter,
)
from simon_harness.planner import Case, Goal
from simon_harness.runtime import HarnessKernel
from simon_harness.session import (
    COMMITTED,
    REVOKED,
    WAITING_TIMER,
    WAITING_USER,
    SessionManager,
)
from simon_harness.tools import SandboxEnv, build_default_registry
from simon_harness.trace import TraceRecorder, format_trace


NOW_TS = 1_700_000_000.0


class MultiAgentArbiterTests(unittest.TestCase):
    def test_role_isolation_memory_and_tools(self):
        with tempfile.TemporaryDirectory(prefix="simon_agents_iso_") as tmp:
            kernel = HarnessKernel(Path(tmp) / "kernel")
            try:
                kernel.wiki.record_episode(
                    "ep_sched",
                    "routine",
                    "scheduling",
                    "scheduling secret method",
                    "completed",
                    feedback_text="顺利",
                    observed_avail=0.9,
                    observed_reply=0.8,
                    ts=NOW_TS - 10,
                )
                kernel.wiki.record_episode(
                    "ep_release",
                    "release",
                    "release",
                    "release secret method",
                    "completed",
                    feedback_text="顺利",
                    observed_avail=0.9,
                    observed_reply=0.8,
                    ts=NOW_TS - 10,
                )
                kernel.wiki.dream(now_ts=NOW_TS, ttl_days=30)
                registry, env = build_default_registry()
                trace = TraceRecorder(deterministic=True)
                coordinator = MultiAgentCoordinator(
                    kernel, registry=registry, trace=trace
                )
                scheduling = AgentSpec(
                    "scheduler",
                    "scheduler",
                    "scheduling",
                    ("read_calendar", "hold_slot", "book_slot"),
                    ("routine",),
                )
                release = AgentSpec(
                    "release",
                    "release",
                    "release",
                    (
                        "inspect_release_checks",
                        "stage_release_draft",
                        "publish_release",
                    ),
                    ("release",),
                )
                sched_mem = coordinator.read_agent_memory(
                    scheduling, now_ts=NOW_TS
                )
                rel_mem = coordinator.read_agent_memory(
                    release, now_ts=NOW_TS
                )
                self.assertEqual(sched_mem["domain"], "scheduling")
                self.assertEqual(rel_mem["domain"], "release")
                self.assertEqual(set(sched_mem["pages"]), {"routine"})
                self.assertEqual(set(rel_mem["pages"]), {"release"})
                self.assertNotIn("release", sched_mem["pages"])
                self.assertNotIn("ep_release", sched_mem["priors"]["routine"]["source_episode_ids"])
                self.assertNotIn("ep_sched", rel_mem["priors"]["release"]["source_episode_ids"])

                denied = registry.execute(
                    "iso-1",
                    "inspect_release_checks",
                    {},
                    allowed_tools=scheduling.allowed_tools,
                    agent_id=scheduling.agent_id,
                )
                self.assertTrue(denied.denied)
                self.assertEqual(denied.error, "tool_not_allowed")
                denied_stage = registry.execute(
                    "iso-2",
                    "stage_release_draft",
                    {"artifact": "app", "draft": "x"},
                    allowed_tools=scheduling.allowed_tools,
                    agent_id=scheduling.agent_id,
                )
                self.assertTrue(denied_stage.denied)
                self.assertEqual(env.staged_drafts, {})
                self.assertTrue(
                    registry.execute(
                        "iso-3",
                        "read_calendar",
                        {},
                        allowed_tools=scheduling.allowed_tools,
                        agent_id=scheduling.agent_id,
                    ).ok
                )
            finally:
                kernel.close()
        self.assertFalse(Path(tmp).exists())

    def test_critical_release_wins_shared_slot_and_rolls_back_loser_hold(self):
        with tempfile.TemporaryDirectory(prefix="simon_agents_arb_") as tmp:
            kernel = HarnessKernel(Path(tmp) / "kernel")
            try:
                registry, env = build_default_registry()
                held = registry.execute(
                    "pre-hold",
                    "hold_slot",
                    {"slot": "slot-1030"},
                )
                self.assertTrue(held.ok)
                self.assertIn(held.hold_token, env.held_slots)
                trace = TraceRecorder(deterministic=True)
                arbiter = VerifiableArbiter(
                    kernel.wiki, registry=registry, trace=trace
                )
                proposals = [
                    AgentProposal(
                        agent_id="scheduler",
                        domain="scheduling",
                        action_tool="book_slot",
                        action_args={"slot": "slot-1030"},
                        resource_slot="slot-1030",
                        deadline_min=10,
                        is_critical=False,
                        hold_token=held.hold_token,
                        certificate_ok=True,
                    ),
                    AgentProposal(
                        agent_id="release",
                        domain="release",
                        action_tool="publish_release",
                        action_args={"artifact": "app"},
                        resource_slot="slot-1030",
                        deadline_min=30,
                        is_critical=True,
                        certificate_ok=True,
                    ),
                ]
                report = arbiter.arbitrate(proposals, now_ts=NOW_TS)
                self.assertEqual(
                    [v.agent_id for v in report.approved], ["release"]
                )
                self.assertEqual(len(report.deferred_conflicts), 1)
                loser = report.deferred_conflicts[0]
                self.assertEqual(loser.agent_id, "scheduler")
                self.assertEqual(loser.status, "deferred_conflict")
                self.assertTrue(loser.rolled_back)
                self.assertIn("slot-1030", loser.reason)
                self.assertEqual(report.collisions_prevented, 1)
                self.assertEqual(report.holds_rolled_back, 1)
                self.assertEqual(env.held_slots, {})
                self.assertEqual(registry.active_holds(), [])
                self.assertTrue(report.trace_events)
                self.assertTrue(
                    any(
                        event.event_type == "arbiter_conflict_deferred"
                        for event in trace.events()
                    )
                )
            finally:
                kernel.close()

    def test_missing_certificate_clarifies_and_rolls_back_hold(self):
        with tempfile.TemporaryDirectory(prefix="simon_agents_cert_") as tmp:
            kernel = HarnessKernel(Path(tmp) / "kernel")
            try:
                registry, env = build_default_registry()
                held = registry.execute(
                    "pre-hold",
                    "hold_slot",
                    {"slot": "slot-1100"},
                )
                arbiter = VerifiableArbiter(
                    kernel.wiki,
                    registry=registry,
                    trace=TraceRecorder(deterministic=True),
                )
                report = arbiter.arbitrate(
                    [
                        AgentProposal(
                            agent_id="scheduler",
                            domain="scheduling",
                            action_tool="book_slot",
                            action_args={"slot": "slot-1100"},
                            resource_slot="slot-1100",
                            deadline_min=15,
                            hold_token=held.hold_token,
                            certificate_ok=False,
                            certificate_reason="earliest slot not proved",
                        )
                    ],
                    now_ts=NOW_TS,
                )
                self.assertEqual(report.approved, [])
                self.assertEqual(len(report.clarifying), 1)
                verdict = report.clarifying[0]
                self.assertEqual(verdict.status, "clarify")
                self.assertEqual(
                    verdict.reason, "earliest slot not proved"
                )
                self.assertTrue(verdict.rolled_back)
                self.assertEqual(report.holds_rolled_back, 1)
                self.assertEqual(env.held_slots, {})
                self.assertEqual(len(registry.active_holds()), 0)
            finally:
                kernel.close()

    def test_retracted_memory_rejects_and_rolls_back_hold(self):
        with tempfile.TemporaryDirectory(prefix="simon_agents_mem_") as tmp:
            kernel = HarnessKernel(Path(tmp) / "kernel")
            try:
                kernel.wiki.record_episode(
                    "ep_bad",
                    "routine",
                    "scheduling",
                    "method",
                    "completed",
                    feedback_text="顺利",
                    ts=NOW_TS - 10,
                )
                kernel.wiki.retract_episode("ep_bad", reason="stale")
                registry, env = build_default_registry()
                held = registry.execute(
                    "pre-hold",
                    "hold_slot",
                    {"slot": "slot-1200"},
                )
                arbiter = VerifiableArbiter(
                    kernel.wiki,
                    registry=registry,
                    trace=TraceRecorder(deterministic=True),
                )
                report = arbiter.arbitrate(
                    [
                        AgentProposal(
                            agent_id="scheduler",
                            domain="scheduling",
                            action_tool="book_slot",
                            action_args={"slot": "slot-1200"},
                            resource_slot="slot-1200",
                            deadline_min=20,
                            hold_token=held.hold_token,
                            memory_deps={"episode_ids": ["ep_bad"]},
                        )
                    ],
                    now_ts=NOW_TS,
                )
                self.assertEqual(report.approved, [])
                self.assertEqual(len(report.rejected_memory), 1)
                verdict = report.rejected_memory[0]
                self.assertEqual(verdict.status, "rejected_memory")
                self.assertTrue(verdict.rolled_back)
                self.assertIn("retracted", verdict.reason)
                self.assertEqual(report.holds_rolled_back, 1)
                self.assertEqual(env.held_slots, {})
                self.assertEqual(env.booked_slots, [])
            finally:
                kernel.close()

    def test_coordinator_commit_approved_and_pending_review_alarm(self):
        with tempfile.TemporaryDirectory(prefix="simon_agents_coord_") as tmp:
            kernel = HarnessKernel(Path(tmp) / "kernel")
            try:
                registry, env = build_default_registry(
                    SandboxEnv(
                        release_checks={
                            "app": {
                                "tests_ok": True,
                                "review_ok": True,
                            }
                        }
                    )
                )
                trace = TraceRecorder(deterministic=True)
                coordinator = MultiAgentCoordinator(
                    kernel, registry=registry, trace=trace
                )
                specs = [
                    AgentSpec(
                        "release_agent",
                        "release",
                        "release",
                        (
                            "inspect_release_checks",
                            "stage_release_draft",
                            "publish_release",
                        ),
                        ("release",),
                    ),
                    AgentSpec(
                        "review_agent",
                        "scheduling",
                        "scheduling",
                        ("read_calendar",),
                        ("routine",),
                    ),
                ]
                case = Case(
                    (
                        Goal("task", 300, 10, 20, 30, 100, 5),
                        Goal("followup", 360, 10, 15, 25, 60, 4),
                    ),
                    (),
                    0,
                )

                def worker(spec, memory):
                    if spec.agent_id == "release_agent":
                        return AgentProposal(
                            "release_agent",
                            "release",
                            "publish_release",
                            {"artifact": "app", "draft": "v1"},
                            "slot-release",
                            10,
                            certificate_ok=True,
                            goal=case,
                            label="job-release",
                        )
                    return AgentProposal(
                        "review_agent",
                        "scheduling",
                        "read_calendar",
                        {},
                        "slot-review",
                        20,
                        requires_review=True,
                        certificate_ok=True,
                        goal=case,
                        label="job-review",
                    )

                summary = coordinator.coordinate(
                    specs,
                    worker,
                    now_min=0,
                    now_ts=NOW_TS,
                    commit_approved=True,
                )
                self.assertEqual(summary["approved_count"], 1)
                self.assertEqual(len(summary["committed"]), 1)
                self.assertTrue(summary["committed"][0]["ok"])
                self.assertEqual(len(env.published_releases), 1)
                self.assertEqual(len(summary["alarms"]), 2)
                by_job = {a["job"]: a for a in summary["alarms"]}
                self.assertTrue(by_job["job-release"]["published"])
                self.assertEqual(
                    by_job["job-review"]["status"], "awaiting_review"
                )
                self.assertFalse(by_job["job-review"]["published"])
                self.assertTrue(
                    any(
                        event.event_type == "coordinator_commit"
                        for event in trace.events()
                    )
                )
            finally:
                kernel.close()


class DurableSessionTests(unittest.TestCase):
    def test_lifecycle_across_restart_and_worker_b_failover(self):
        with tempfile.TemporaryDirectory(prefix="simon_session_") as tmp:
            root = Path(tmp)
            manager = SessionManager(root)
            started = manager.start_session(
                "帮我安排一次评审会议",
                session_id="s-restart",
                evidence_missing=True,
                now_min=0,
                now_ts=NOW_TS,
                resource_slot="slot-1030",
            )
            self.assertEqual(started["state"], WAITING_USER)
            self.assertEqual(started["status"], WAITING_USER)
            self.assertFalse(started["published"])
            self.assertEqual(started["executed_count"], 0)
            manager.close()

            reopened = SessionManager(root)
            try:
                loaded = reopened.get_session("s-restart")
                self.assertEqual(loaded["state"], WAITING_USER)
                replied = reopened.reply_session(
                    "s-restart",
                    "10:30 之后都可以",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(replied["state"], WAITING_TIMER)
                self.assertTrue(replied["published"])
                self.assertIsNotNone(replied["alert_at"])
                self.assertEqual(replied["rev"], 1)
                ticked = reopened.tick_session(
                    "s-restart",
                    at_min=replied["alert_at"],
                    fail_worker="A",
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], COMMITTED)
                self.assertEqual(ticked["executed_count"], 1)
                self.assertEqual(len(ticked["receipts"]), 1)
                self.assertEqual(ticked["receipts"][0]["owner"], "B")
                self.assertEqual(
                    len(reopened.kernel.effects(replied["job"])), 1
                )
            finally:
                reopened.close()
        self.assertFalse(Path(tmp).exists())

    def test_retract_session_memory_cascades_to_revoked_with_zero_execution(self):
        with tempfile.TemporaryDirectory(prefix="simon_session_revoke_") as tmp:
            manager = SessionManager(Path(tmp))
            try:
                manager.kernel.wiki.record_episode(
                    "ep_ctx",
                    "routine",
                    "general",
                    "session method",
                    "completed",
                    feedback_text="顺利",
                    ts=NOW_TS - 10,
                )
                started = manager.start_session(
                    "安排会议",
                    session_id="s-revoke",
                    memory_deps={"episode_ids": ["ep_ctx"]},
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(started["state"], WAITING_TIMER)
                alert_at = started["alert_at"]
                retracted = manager.retract_session_memory(
                    "s-revoke",
                    "ep_ctx",
                    reason="stale source",
                    now_ts=NOW_TS,
                )
                self.assertEqual(retracted["state"], REVOKED)
                self.assertTrue(retracted["revoked"])
                self.assertTrue(retracted["retraction"]["retracted"])
                self.assertTrue(retracted["invalidated"])
                ticked = manager.tick_session(
                    "s-revoke",
                    at_min=alert_at,
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], REVOKED)
                self.assertEqual(ticked["executed_count"], 0)
                self.assertEqual(ticked["receipts"], [])
                self.assertEqual(
                    manager.kernel.effects(started["job"]), []
                )
            finally:
                manager.close()

    def test_inject_event_reschedules_revision_atomically(self):
        with tempfile.TemporaryDirectory(prefix="simon_session_event_") as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "安排会议",
                    session_id="s-event",
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(started["state"], WAITING_TIMER)
                self.assertEqual(started["rev"], 1)
                updated = manager.inject_event(
                    "s-event",
                    {
                        "kind": "reschedule",
                        "start": 30,
                        "end": 60,
                    },
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(updated["state"], WAITING_TIMER)
                self.assertGreater(updated["rev"], started["rev"])
                self.assertEqual(updated["rev"], 2)
                self.assertTrue(updated["busy"])
            finally:
                manager.close()

    def test_trace_lifecycle_and_format_trace(self):
        with tempfile.TemporaryDirectory(prefix="simon_session_trace_") as tmp:
            root = Path(tmp)
            manager = SessionManager(root)
            try:
                manager.start_session(
                    "安排会议",
                    session_id="s-trace",
                    evidence_missing=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                replied = manager.reply_session(
                    "s-trace", "10:30 可以", now_min=5, now_ts=NOW_TS
                )
                manager.tick_session(
                    "s-trace",
                    at_min=replied["alert_at"],
                    fail_worker="A",
                    now_ts=NOW_TS,
                )
                events = manager.get_trace("s-trace")
                self.assertTrue(events)
                self.assertTrue(all(event.ts is None for event in events))
                types = {event.event_type for event in events}
                for expected in (
                    "session_started",
                    "session_waiting_user",
                    "session_replied",
                    "session_waiting_timer",
                    "session_tick",
                    "session_committed",
                ):
                    self.assertIn(expected, types)
                timeline = format_trace(events)
                self.assertIn("[1] session_started", timeline)
                self.assertIn("session_committed", timeline)
                self.assertIn("s-trace", timeline)
            finally:
                manager.close()

            # Trace persists and renders after a fresh manager restart.
            reopened = SessionManager(root)
            try:
                persisted = reopened.get_trace("s-trace")
                self.assertEqual(
                    [event.event_type for event in persisted],
                    [event.event_type for event in events],
                )
                self.assertIn("[1] session_started", format_trace(persisted))
            finally:
                reopened.close()
        self.assertFalse(Path(tmp).exists())


if __name__ == "__main__":
    unittest.main()
