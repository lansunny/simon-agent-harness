"""Closed-loop session tests: parsing, evidence gates, holds, and review."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from simon_harness.session import (
    COMMITTED,
    REVOKED,
    WAITING_TIMER,
    WAITING_USER,
    ParsedReply,
    ParsedTask,
    SessionManager,
    parse_task_prompt,
    parse_user_reply,
)


NOW_TS = 1_700_000_000.0


class _FakeLiveClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=json.dumps(self.payload, ensure_ascii=False)
        )


class SessionClosedLoopTests(unittest.TestCase):
    def test_review_approval_publishes_and_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "安排评审会议",
                    session_id="s-approve",
                    requires_review=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(started["state"], WAITING_USER)
                self.assertFalse(started["approval_granted"])
                self.assertIsNotNone(started["hold_token"])
                self.assertFalse(started["published"])

                replied = manager.reply_session(
                    "s-approve",
                    "同意安排会议",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(replied["last_intent"], "approve")
                self.assertTrue(replied["approval_granted"])
                self.assertEqual(replied["state"], WAITING_TIMER)
                self.assertTrue(replied["published"])
                self.assertIsNotNone(replied["alert_at"])

                ticked = manager.tick_session(
                    "s-approve",
                    at_min=replied["alert_at"],
                    fail_worker="A",
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], COMMITTED)
                self.assertEqual(ticked["executed_count"], 1)
            finally:
                manager.close()

    def test_review_cancel_rolls_back_hold_and_never_executes(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "安排评审会议",
                    session_id="s-cancel",
                    requires_review=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                token = started["hold_token"]
                self.assertIsNotNone(token)
                self.assertIn(token, manager.env.held_slots)
                replied = manager.reply_session(
                    "s-cancel",
                    "取消，不要安排",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(replied["last_intent"], "cancel")
                self.assertEqual(replied["state"], REVOKED)
                self.assertFalse(replied["approval_granted"])
                self.assertIsNone(replied["hold_token"])
                self.assertTrue(replied["hold_rolled_back"])
                self.assertEqual(manager.env.held_slots, {})
                self.assertEqual(manager.registry.active_holds(), [])
                trace = manager.get_trace("s-cancel")
                revoked_events = [
                    event
                    for event in trace
                    if event.event_type == "session_revoked"
                ]
                self.assertTrue(revoked_events)
                self.assertTrue(
                    revoked_events[-1].payload.get(
                        "hold_rolled_back"
                    )
                )
                self.assertEqual(
                    revoked_events[-1].payload.get("reason"),
                    "user_cancelled",
                )

                ticked = manager.tick_session(
                    "s-cancel",
                    at_min=300,
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], REVOKED)
                self.assertEqual(ticked["executed_count"], 0)
                self.assertEqual(
                    manager.kernel.effects(started["job"]), []
                )
            finally:
                manager.close()

    def test_review_defer_stays_waiting_with_advisory_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "安排评审会议",
                    session_id="s-defer",
                    requires_review=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                replied = manager.reply_session(
                    "s-defer",
                    "我还没决定",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(replied["last_intent"], "defer")
                self.assertEqual(replied["state"], WAITING_USER)
                self.assertFalse(replied["published"])
                self.assertIsNone(replied["alarm"])
                self.assertIsNotNone(replied["plan"])
                alert_at = replied["plan"]["advisory_alert_at"]
                self.assertIsInstance(alert_at, int)
                self.assertIsNone(replied["alert_at"])
                trace = manager.get_trace("s-defer")
                deferred = [
                    event
                    for event in trace
                    if event.event_type == "session_deferred"
                ]
                self.assertTrue(deferred)
                self.assertEqual(
                    deferred[-1].payload.get("alert_at"),
                    alert_at,
                )

                ticked = manager.tick_session(
                    "s-defer",
                    at_min=alert_at,
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], WAITING_USER)
                self.assertEqual(ticked["executed_count"], 0)
                self.assertEqual(
                    manager.kernel.effects(started["job"]), []
                )
            finally:
                manager.close()

    def test_empty_and_whitespace_replies_do_not_change_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, text in enumerate(("", "   ")):
                manager = SessionManager(
                    Path(tmp) / f"empty-{index}"
                )
                try:
                    session_id = f"s-empty-{index}"
                    started = manager.start_session(
                        "安排评审会议",
                        session_id=session_id,
                        requires_review=True,
                        now_min=0,
                        now_ts=NOW_TS,
                    )
                    replied = manager.reply_session(
                        session_id,
                        text,
                        now_min=5,
                        now_ts=NOW_TS,
                    )
                    self.assertEqual(
                        replied["last_intent"], "empty"
                    )
                    self.assertEqual(
                        replied["state"], WAITING_USER
                    )
                    self.assertFalse(replied["published"])
                    self.assertEqual(
                        replied["last_reason"],
                        "empty_reply_no_change",
                    )
                    self.assertEqual(replied["last_reply"], text)
                    ticked = manager.tick_session(
                        session_id,
                        at_min=300,
                        now_ts=NOW_TS,
                    )
                    self.assertEqual(
                        ticked["state"], WAITING_USER
                    )
                    self.assertEqual(ticked["executed_count"], 0)
                    self.assertEqual(
                        manager.kernel.effects(started["job"]),
                        [],
                    )
                finally:
                    manager.close()

    def test_unknown_reply_requires_clarification_not_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "安排评审会议",
                    session_id="s-unknown",
                    requires_review=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                replied = manager.reply_session(
                    "s-unknown",
                    "随便说一句无关的话",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(replied["last_intent"], "unknown")
                self.assertEqual(replied["state"], WAITING_USER)
                self.assertFalse(replied["published"])
                self.assertFalse(replied["approval_granted"])
                self.assertEqual(
                    replied["last_reason"],
                    "unrecognized_reply_requires_clarification",
                )
                ticked = manager.tick_session(
                    "s-unknown",
                    at_min=300,
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], WAITING_USER)
                self.assertEqual(ticked["executed_count"], 0)
                self.assertEqual(
                    manager.kernel.effects(started["job"]), []
                )
            finally:
                manager.close()

    def test_earliest_certificate_gate_requires_all_earlier_slots_ruled_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "帮我约最早 30 分钟会议",
                    session_id="s-cert",
                    evidence_missing=True,
                    now_min=0,
                    now_ts=NOW_TS,
                    resource_slot="slot-1030",
                )
                self.assertEqual(started["state"], WAITING_USER)
                self.assertTrue(
                    started["parsed_task"]["earliest_required"]
                )
                self.assertTrue(started["evidence_missing"])
                first = manager.reply_session(
                    "s-cert",
                    "10:30 可以",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(
                    first["last_intent"], "provide_evidence"
                )
                self.assertEqual(first["state"], WAITING_USER)
                self.assertFalse(first["published"])
                self.assertTrue(first["evidence_missing"])
                self.assertFalse(first["evidence"]["ok"])
                self.assertIn(
                    "earlier legal slot",
                    first["last_reason"],
                )
                second = manager.reply_session(
                    "s-cert",
                    "09:00 不行，09:30 不行，10:00 不行",
                    now_min=6,
                    now_ts=NOW_TS,
                )
                self.assertEqual(
                    second["last_intent"], "provide_evidence"
                )
                self.assertFalse(second["evidence_missing"])
                self.assertTrue(second["evidence"]["ok"])
                self.assertEqual(
                    second["evidence"]["cert_slot"],
                    "10:30 - 11:00",
                )
                self.assertEqual(second["state"], WAITING_TIMER)
                self.assertTrue(second["published"])
                ticked = manager.tick_session(
                    "s-cert",
                    at_min=second["alert_at"],
                    fail_worker="A",
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], COMMITTED)
                self.assertEqual(ticked["executed_count"], 1)
            finally:
                manager.close()

    def test_review_and_evidence_both_required_sequentially(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "需要确认 帮我约最早 30 分钟会议",
                    session_id="s-both",
                    requires_review=True,
                    evidence_missing=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(started["state"], WAITING_USER)
                self.assertFalse(started["approval_granted"])
                self.assertTrue(started["evidence_missing"])

                approved = manager.reply_session(
                    "s-both",
                    "同意安排",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(
                    approved["last_intent"], "approve"
                )
                self.assertEqual(
                    approved["state"], WAITING_USER
                )
                self.assertEqual(
                    approved["last_reason"],
                    "approved_but_evidence_missing",
                )
                self.assertFalse(approved["published"])
                self.assertTrue(approved["approval_granted"])

                evidenced = manager.reply_session(
                    "s-both",
                    "09:00 不行，09:30 不行，10:00 不行，"
                    "10:30 可以",
                    now_min=6,
                    now_ts=NOW_TS,
                )
                self.assertEqual(
                    evidenced["last_intent"],
                    "provide_evidence",
                )
                self.assertFalse(evidenced["evidence_missing"])
                self.assertTrue(evidenced["evidence"]["ok"])
                self.assertEqual(
                    evidenced["state"], WAITING_TIMER
                )
                self.assertTrue(evidenced["published"])
                ticked = manager.tick_session(
                    "s-both",
                    at_min=evidenced["alert_at"],
                    fail_worker="A",
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], COMMITTED)
                self.assertEqual(ticked["executed_count"], 1)
            finally:
                manager.close()

    def test_dynamic_prompt_parsing_changes_goals_and_alert(self):
        prompt_a = (
            "安排30分钟评审会议，截止300，需要确认"
        )
        prompt_b = "安排60分钟发布准备，截止180"
        parsed_a = parse_task_prompt(prompt_a)
        parsed_b = parse_task_prompt(prompt_b)
        self.assertIsInstance(parsed_a, ParsedTask)
        self.assertNotEqual(parsed_a.title, parsed_b.title)
        self.assertEqual(parsed_a.duration_min, 30)
        self.assertEqual(parsed_b.duration_min, 60)
        self.assertEqual(parsed_a.deadline_min, 300)
        self.assertEqual(parsed_b.deadline_min, 180)
        self.assertTrue(parsed_a.requires_review)
        self.assertFalse(parsed_b.requires_review)
        self.assertNotEqual(parsed_a.goals, parsed_b.goals)
        self.assertEqual(parsed_a.goals[0]["deadline"], 300)
        self.assertEqual(parsed_b.goals[0]["deadline"], 180)
        self.assertNotIn(
            "primary",
            {goal["goal_id"] for goal in parsed_a.goals},
        )
        self.assertNotIn(
            "followup",
            {goal["goal_id"] for goal in parsed_a.goals},
        )

        constraint_task = parse_task_prompt(
            "安排45min会议，工作 09:00-17:00，busy 14:00-15:00"
        )
        self.assertEqual(constraint_task.duration_min, 45)
        self.assertEqual(constraint_task.work_start, "09:00")
        self.assertEqual(constraint_task.work_end, "17:00")
        self.assertEqual(
            constraint_task.busy_intervals, ((840, 900),)
        )
        self.assertEqual(
            parse_task_prompt(
                "安排45min会议 10:30 开始"
            ).requested_slot,
            "10:30",
        )

        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                first = manager.start_session(
                    prompt_a,
                    session_id="dyn-a",
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(first["state"], WAITING_USER)
                first_reply = manager.reply_session(
                    "dyn-a",
                    "同意安排",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(
                    first_reply["state"], WAITING_TIMER
                )
                second = manager.start_session(
                    prompt_b,
                    session_id="dyn-b",
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(
                    second["state"], WAITING_TIMER
                )
                self.assertNotEqual(
                    first["parsed_task"]["goals"],
                    second["parsed_task"]["goals"],
                )
                self.assertNotEqual(
                    first_reply["alert_at"],
                    second["alert_at"],
                )
            finally:
                manager.close()

    def test_persistence_reopen_cancel_stays_revoked_zero_executions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = SessionManager(root)
            started = manager.start_session(
                "需要确认 安排会议",
                session_id="s-persist",
                requires_review=True,
                now_min=0,
                now_ts=NOW_TS,
            )
            self.assertEqual(started["state"], WAITING_USER)
            self.assertIsNotNone(started["hold_token"])
            manager.close()

            reopened = SessionManager(root)
            try:
                loaded = reopened.get_session("s-persist")
                self.assertEqual(loaded["state"], WAITING_USER)
                cancelled = reopened.reply_session(
                    "s-persist",
                    "取消，不要安排",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(
                    cancelled["last_intent"], "cancel"
                )
                self.assertEqual(cancelled["state"], REVOKED)
                self.assertIsNone(cancelled["hold_token"])
                ticked = reopened.tick_session(
                    "s-persist",
                    at_min=300,
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], REVOKED)
                self.assertEqual(ticked["executed_count"], 0)
                self.assertEqual(
                    reopened.kernel.effects(started["job"]), []
                )
            finally:
                reopened.close()

    def test_retract_rolls_back_active_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp))
            try:
                started = manager.start_session(
                    "安排评审会议",
                    session_id="s-retract-hold",
                    requires_review=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                token = started["hold_token"]
                self.assertIn(token, manager.env.held_slots)
                episode_id = started["memory_deps"][
                    "episode_ids"
                ][0]
                retracted = manager.retract_session_memory(
                    "s-retract-hold",
                    episode_id,
                    reason="stale",
                    now_ts=NOW_TS,
                )
                self.assertEqual(retracted["state"], REVOKED)
                self.assertIsNone(retracted["hold_token"])
                self.assertTrue(retracted["hold_rolled_back"])
                self.assertEqual(manager.env.held_slots, {})
                ticked = manager.tick_session(
                    "s-retract-hold",
                    at_min=300,
                    now_ts=NOW_TS,
                )
                self.assertEqual(ticked["state"], REVOKED)
                self.assertEqual(ticked["executed_count"], 0)
            finally:
                manager.close()

    def test_parser_cancel_defer_unknown_and_constraints_bilingual(self):
        self.assertEqual(
            parse_user_reply("").intent, "empty"
        )
        for text in (
            "取消，不要安排",
            "不同意",
            "do not schedule",
            "never mind",
        ):
            parsed = parse_user_reply(text)
            self.assertEqual(parsed.intent, "cancel", text)
            self.assertFalse(parsed.approved)
        for text in ("我还没决定", "not sure", "let me think"):
            parsed = parse_user_reply(text)
            self.assertEqual(parsed.intent, "defer", text)
            self.assertFalse(parsed.approved)
        for text in ("同意安排会议", "approve", "sounds good"):
            parsed = parse_user_reply(text)
            self.assertEqual(parsed.intent, "approve", text)
            self.assertTrue(parsed.approved)
        self.assertEqual(
            parse_user_reply("随便说一句无关的话").intent,
            "unknown",
        )
        evidence = parse_user_reply(
            "09:00 不行，10:30 可以，按最早时间安排"
        )
        self.assertEqual(evidence.intent, "provide_evidence")
        self.assertEqual(evidence.yes_slots, ("10:30",))
        self.assertEqual(evidence.no_slots, ("09:00",))
        self.assertTrue(evidence.approved)
        self.assertIs(evidence.earliest_required, True)
        moved = parse_user_reply("改到14:00")
        self.assertEqual(moved.intent, "update_constraint")
        self.assertEqual(moved.new_slot, "14:00")
        self.assertIsInstance(moved, ParsedReply)

    def test_live_hook_validates_and_requires_explicit_fallback(self):
        task_payload = {
            "title": "live task",
            "goals": [
                {
                    "goal_id": "live task",
                    "deadline": 240,
                    "review": 5,
                    "remote": 30,
                    "local": 40,
                    "miss": 60,
                    "quality": 5,
                }
            ],
            "duration_min": 30,
            "deadline_min": 240,
            "earliest_required": False,
            "work_start": "09:00",
            "work_end": "17:00",
            "requires_review": False,
            "evidence_missing": False,
            "requested_slot": None,
            "busy_intervals": [],
        }
        client = _FakeLiveClient(task_payload)
        parsed = parse_task_prompt(
            "local prompt",
            mode="live",
            model_client=client,
        )
        self.assertEqual(client.calls, 1)
        self.assertEqual(parsed.title, "live task")
        self.assertEqual(parsed.deadline_min, 240)

        bad_client = _FakeLiveClient({"intent": "approve"})
        with self.assertRaises(ValueError):
            parse_user_reply(
                "同意",
                mode="live",
                model_client=bad_client,
            )
        fallback = parse_user_reply(
            "同意",
            mode="live",
            model_client=bad_client,
            fallback_to_local=True,
        )
        self.assertEqual(fallback.intent, "approve")

        reply_payload = {
            "intent": "approve",
            "raw_text": "同意",
            "yes_slots": [],
            "no_slots": [],
            "new_slot": None,
            "new_deadline_min": None,
            "approved": True,
            "earliest_required": None,
            "reason": "live approval",
        }
        reply_client = _FakeLiveClient(reply_payload)
        live_reply = parse_user_reply(
            "同意",
            mode="live",
            model_client=reply_client,
        )
        self.assertEqual(live_reply.intent, "approve")
        self.assertTrue(live_reply.approved)


if __name__ == "__main__":
    unittest.main()
