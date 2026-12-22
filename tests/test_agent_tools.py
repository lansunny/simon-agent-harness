"""Tests for side-effect tools, tracing, model clients, loop, and decayed priors."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import URLError

from simon_harness.agent import (
    AgentLoop,
    AgentLoopResult,
    MockModelClient,
    ModelResponse,
    OpenAICompatibleClient,
    ToolCall,
)
from simon_harness.memory import ExperienceWiki
from simon_harness.runtime import (
    BudgetMeter,
    CircuitBreaker,
    DependencyFailure,
    ExecutionScope,
    FailureKind,
)
from simon_harness.tools import (
    SandboxEnv,
    SideEffectLevel,
    ToolCallResult,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
)
from simon_harness.trace import (
    TraceEvent,
    TraceRecorder,
    format_trace,
    read_trace,
)


class ToolStratificationTests(unittest.TestCase):
    def test_side_effect_stratification_and_rollback(self):
        registry, env = build_default_registry()
        read = registry.execute("r1", "read_calendar", {})
        self.assertTrue(read.ok)
        self.assertEqual(read.side_effect, SideEffectLevel.READ_ONLY)
        self.assertIn("booked_slots", read.output)

        hold = registry.execute(
            "h1", "hold_slot", {"slot": "2026-01-05 09:00 - 10:00"}
        )
        self.assertTrue(hold.ok)
        self.assertEqual(hold.side_effect, SideEffectLevel.REVERSIBLE_HOLD)
        self.assertEqual(hold.hold_token, "hold-1")
        self.assertEqual(
            env.held_slots["hold-1"], "2026-01-05 09:00 - 10:00"
        )
        self.assertEqual(len(registry.active_holds()), 1)
        self.assertTrue(registry.rollback(hold.hold_token))
        self.assertEqual(env.held_slots, {})
        self.assertEqual(registry.active_holds(), [])
        self.assertFalse(registry.rollback(hold.hold_token))

        # Undo a second hold via rollback_all.
        hold2 = registry.execute(
            "h2", "hold_slot", {"slot": "2026-01-05 11:00 - 12:00"}
        )
        self.assertTrue(hold2.ok)
        self.assertEqual(registry.rollback_all(), 1)
        self.assertEqual(env.held_slots, {})

        # Irreversible commit is denied for a worker and never calls handler.
        denied = registry.execute(
            "b1", "book_slot", {"slot": "2026-01-05 13:00 - 14:00"}
        )
        self.assertFalse(denied.ok)
        self.assertTrue(denied.denied)
        self.assertEqual(denied.error, "irreversible_requires_arbiter")
        self.assertEqual(denied.side_effect, SideEffectLevel.IRREVERSIBLE_COMMIT)
        self.assertEqual(env.booked_slots, [])

        booked = registry.execute(
            "b2",
            "book_slot",
            {"slot": "2026-01-05 13:00 - 14:00"},
            allow_irreversible=True,
        )
        self.assertTrue(booked.ok)
        self.assertEqual(
            env.booked_slots, ["2026-01-05 13:00 - 14:00"]
        )
        duplicate = registry.execute(
            "b3",
            "book_slot",
            {"slot": "2026-01-05 13:00 - 14:00"},
            allow_irreversible=True,
        )
        self.assertFalse(duplicate.ok)
        self.assertIn("collision", duplicate.error)

        # Release domain: reversible staging and checked irreversible publish.
        env.release_checks["app"] = {"tests_ok": True, "review_ok": True}
        checks = registry.execute(
            "c1", "inspect_release_checks", {"artifact": "app"}
        )
        self.assertTrue(checks.ok)
        self.assertEqual(checks.output, {"tests_ok": True, "review_ok": True})
        staged = registry.execute(
            "s1",
            "stage_release_draft",
            {"artifact": "app", "draft": "release notes v1"},
        )
        self.assertTrue(staged.ok)
        self.assertEqual(
            env.staged_drafts[staged.hold_token], "release notes v1"
        )
        self.assertTrue(registry.rollback(staged.hold_token))
        self.assertEqual(env.staged_drafts, {})

        denied_publish = registry.execute(
            "p1", "publish_release", {"artifact": "app", "draft": "v1"}
        )
        self.assertTrue(denied_publish.denied)
        self.assertEqual(env.published_releases, [])
        published = registry.execute(
            "p2",
            "publish_release",
            {"artifact": "app", "draft": "v1"},
            allow_irreversible=True,
        )
        self.assertTrue(published.ok)
        self.assertEqual(len(env.published_releases), 1)
        duplicate_publish = registry.execute(
            "p3",
            "publish_release",
            {"artifact": "app", "draft": "v2"},
            allow_irreversible=True,
        )
        self.assertFalse(duplicate_publish.ok)
        self.assertIn("duplicate", duplicate_publish.error)

        env.release_checks["bad"] = {"tests_ok": True, "review_ok": False}
        failed_checks = registry.execute(
            "p4",
            "publish_release",
            {"artifact": "bad"},
            allow_irreversible=True,
        )
        self.assertFalse(failed_checks.ok)
        self.assertIn("checks", failed_checks.error)

        unknown = registry.execute("u1", "missing_tool", {})
        self.assertFalse(unknown.ok)
        self.assertEqual(unknown.error, "unknown_tool")

    def test_role_allowlist_filters_schemas_and_execution(self):
        registry, env = build_default_registry()
        scheduling_tools = ("read_calendar", "hold_slot", "book_slot")
        schema_names = [
            item["function"]["name"]
            for item in registry.schemas(allowed_tools=scheduling_tools)
        ]
        self.assertEqual(
            schema_names, ["read_calendar", "hold_slot", "book_slot"]
        )
        denied_release = registry.execute(
            "x1",
            "inspect_release_checks",
            {},
            allowed_tools=scheduling_tools,
        )
        self.assertFalse(denied_release.ok)
        self.assertTrue(denied_release.denied)
        self.assertEqual(denied_release.error, "tool_not_allowed")
        denied_stage = registry.execute(
            "x2",
            "stage_release_draft",
            {"artifact": "app", "draft": "x"},
            allowed_tools=scheduling_tools,
        )
        self.assertTrue(denied_stage.denied)
        self.assertEqual(env.staged_drafts, {})
        self.assertTrue(
            registry.execute(
                "x3",
                "read_calendar",
                {},
                allowed_tools=scheduling_tools,
            ).ok
        )


class TraceTests(unittest.TestCase):
    def test_deterministic_jsonl_round_trip_and_formatting(self):
        with tempfile.TemporaryDirectory(prefix="simon_trace_") as tmp:
            path = Path(tmp) / "trace.jsonl"
            recorder = TraceRecorder(path, session_id="sess-1")
            event1 = recorder.record(
                "tool_call",
                {"tool": "read_calendar", "args": {}},
                agent_id="scheduler",
            )
            event2 = recorder.record(
                "result", {"ok": True, "note": "中文"}, agent_id="release"
            )
            self.assertIsNone(event1.ts)
            self.assertIsNone(event2.ts)
            self.assertEqual((event1.seq, event2.seq), (1, 2))
            raw_lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            self.assertNotIn('"ts"', raw_lines[0])
            self.assertEqual(
                recorder.events(), read_trace(path)
            )
            events = read_trace(path)
            self.assertEqual(events[0].agent_id, "scheduler")
            self.assertEqual(events[1].payload["note"], "中文")
            formatted = format_trace(events)
            self.assertIn("[1] tool_call (scheduler)", formatted)
            self.assertIn("read_calendar", formatted)
            self.assertIn("[2] result (release)", formatted)

            # Byte-identical fresh run with same content.
            path2 = Path(tmp) / "trace2.jsonl"
            recorder2 = TraceRecorder(path2, session_id="sess-1")
            recorder2.record(
                "tool_call",
                {"tool": "read_calendar", "args": {}},
                agent_id="scheduler",
            )
            recorder2.record(
                "result", {"ok": True, "note": "中文"}, agent_id="release"
            )
            self.assertEqual(path.read_bytes(), path2.read_bytes())

    def test_thread_safe_parallel_writes(self):
        with tempfile.TemporaryDirectory(prefix="simon_trace_threads_") as tmp:
            path = Path(tmp) / "parallel.jsonl"
            recorder = TraceRecorder(path, session_id="parallel")
            errors = []

            def worker(worker_id):
                try:
                    for i in range(10):
                        recorder.record(
                            "parallel_event",
                            {"worker": worker_id, "i": i},
                            agent_id=f"agent-{worker_id}",
                        )
                except Exception as exc:  # pragma: no cover - failure diagnostic
                    errors.append(exc)

            threads = [
                threading.Thread(target=worker, args=(i,))
                for i in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            events = read_trace(path)
            self.assertEqual(len(events), 80)
            self.assertEqual(sorted(e.seq for e in events), list(range(1, 81)))
            self.assertTrue(all(e.ts is None for e in events))
            self.assertEqual(len(recorder.events()), 80)


class ModelClientResilienceTests(unittest.TestCase):
    def test_mock_client_budget_breaker_and_scope(self):
        budget = BudgetMeter(max_calls=1)
        client = MockModelClient(["first", "second"], budget=budget)
        first = client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(first.content, "first")
        self.assertEqual(budget.snapshot()["used_calls"], 1)
        with self.assertRaises(DependencyFailure) as caught:
            client.complete([{"role": "user", "content": "again"}])
        self.assertEqual(caught.exception.kind, FailureKind.BUDGET)
        self.assertEqual(budget.snapshot()["used_calls"], 1)

        now = [0.0]
        breaker = CircuitBreaker(
            failure_threshold=1,
            recovery_seconds=10.0,
            clock=lambda: now[0],
        )
        breaker.record_failure()
        guarded = MockModelClient(
            ["ok"], breaker=breaker, model="m"
        )
        with self.assertRaises(DependencyFailure) as caught:
            guarded.complete([])
        self.assertEqual(caught.exception.kind, FailureKind.CIRCUIT_OPEN)
        now[0] = 10.0
        response = guarded.complete([])
        self.assertEqual(response.content, "ok")
        self.assertEqual(breaker.state, "closed")

        cancelled = ExecutionScope()
        cancelled.cancel("stop")
        scoped_budget = BudgetMeter(max_calls=5)
        scoped = MockModelClient(
            ["never"], scope=cancelled, budget=scoped_budget
        )
        with self.assertRaises(DependencyFailure) as caught:
            scoped.complete([])
        self.assertEqual(caught.exception.kind, FailureKind.CANCELLED)
        self.assertEqual(scoped_budget.snapshot()["used_calls"], 0)

        clock = [0.0]
        expired = ExecutionScope(deadline_ts=5.0, clock=lambda: clock[0])
        clock[0] = 6.0
        expiring = MockModelClient(["never"], scope=expired)
        with self.assertRaises(DependencyFailure) as caught:
            expiring.complete([])
        self.assertEqual(caught.exception.kind, FailureKind.TIMEOUT)

        failing = MockModelClient(
            lambda messages, tools, response_format: (_ for _ in ()).throw(
                RuntimeError("boom")
            ),
            breaker=CircuitBreaker(failure_threshold=1),
        )
        with self.assertRaises(RuntimeError):
            failing.complete([])
        self.assertEqual(failing.breaker.state, "open")

    def test_openai_client_secret_safety_and_env_loader(self):
        with mock.patch.dict(
            os.environ, {"DEEPSEEK_API_KEY": "sk-secret-value"}, clear=False
        ):
            client = OpenAICompatibleClient.from_simon_env()
            self.assertEqual(client.model, "deepseek-chat")
            self.assertNotIn("sk-secret-value", repr(client))

        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                OpenAICompatibleClient.from_simon_env()

        breaker = CircuitBreaker(failure_threshold=1)

        def fake_urlopen(request, **kwargs):
            raise URLError("failed sk-secret-value at endpoint")

        client = OpenAICompatibleClient(
            "sk-secret-value",
            "https://api.example.invalid/v1",
            "test-model",
            breaker=breaker,
        )
        with mock.patch(
            "simon_harness.agent.model_client.urlopen", fake_urlopen
        ):
            with self.assertRaises(DependencyFailure) as caught:
                client.complete([{"role": "user", "content": "hello"}])
        error_text = str(caught.exception)
        self.assertNotIn("sk-secret-value", error_text)
        self.assertNotIn("sk-secret-value", str(caught.exception.detail))
        self.assertEqual(breaker.state, "open")


class AgentLoopTests(unittest.TestCase):
    def test_tool_call_bounded_result_and_targeted_repair(self):
        registry, env = build_default_registry()
        seen_messages = []
        issue_text = "expected output 'good'"

        def model_fn(messages, tools, response_format):
            seen_messages.append(copy.deepcopy(messages))
            call_number = len(seen_messages)
            if call_number == 1:
                return ModelResponse(
                    content="",
                    tool_calls=[
                        ToolCall("call-1", "read_calendar", {})
                    ],
                )
            if call_number == 2:
                return ModelResponse(content="bad")
            return ModelResponse(content="good")

        trace = TraceRecorder(deterministic=True)
        model = MockModelClient(model_fn)

        def validator(text):
            if text == "good":
                return {"text": text}, ""
            return None, issue_text

        loop = AgentLoop(
            model,
            registry,
            agent_id="scheduler",
            allowed_tools=("read_calendar", "hold_slot", "book_slot"),
            context_budget=12,
            max_turns=4,
            max_repairs=1,
            validator=validator,
            trace=trace,
        )
        result = loop.run(
            "must",
            "state",
            verified_memory="memory",
            optional_history="x" * 100,
            task_prompt="task",
        )
        self.assertIsInstance(result, AgentLoopResult)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.output, "good")
        self.assertEqual(result.validated_value, {"text": "good"})
        self.assertEqual(result.turns, 3)
        self.assertEqual(result.repairs, 1)
        self.assertEqual(len(result.tool_results), 1)
        self.assertTrue(result.tool_results[0].ok)
        self.assertEqual(result.context_dropped, ("optional_history",))
        self.assertIn("optional_history", result.context_dropped)
        # Tool result was fed back bounded and repair got the exact issue.
        self.assertTrue(
            any(
                msg.get("role") == "tool"
                and msg.get("name") == "read_calendar"
                for msg in seen_messages[1]
            )
        )
        self.assertEqual(seen_messages[2][-1]["content"], issue_text)
        event_types = [event.event_type for event in trace.events()]
        self.assertIn("context_dropped", event_types)
        self.assertIn("tool_call", event_types)
        self.assertIn("tool_result", event_types)
        self.assertIn("validation", event_types)
        self.assertIn("repair", event_types)

    def test_handles_context_budget_error_max_turns_and_denied(self):
        registry, env = build_default_registry()

        loop = AgentLoop(
            MockModelClient(["unused"]),
            registry,
            context_budget=1,
            trace=TraceRecorder(deterministic=True),
        )
        result = loop.run("核心约束", "state")
        self.assertEqual(result.status, "budget_exceeded")
        self.assertEqual(result.turns, 0)
        self.assertTrue(result.error)
        self.assertEqual(
            loop.trace.events()[-1].event_type, "context_budget_error"
        )

        def always_tool(messages, tools, response_format):
            return ModelResponse(
                content="",
                tool_calls=[ToolCall("call-x", "read_calendar", {})],
            )

        loop_max = AgentLoop(
            MockModelClient(always_tool),
            registry,
            max_turns=2,
        )
        result_max = loop_max.run("hard", "active")
        self.assertEqual(result_max.status, "max_turns")
        self.assertEqual(result_max.turns, 2)
        self.assertEqual(len(result_max.tool_results), 2)

        def irreversible_call(messages, tools, response_format):
            return ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        "call-book",
                        "book_slot",
                        {"slot": "2026-02-01 09:00 - 10:00"},
                    )
                ],
            )

        loop_denied = AgentLoop(
            MockModelClient(irreversible_call),
            registry,
            allow_irreversible=False,
            max_turns=2,
        )
        result_denied = loop_denied.run("hard", "active")
        self.assertEqual(result_denied.status, "denied")
        self.assertTrue(result_denied.tool_results[0].denied)
        self.assertEqual(
            result_denied.error, "irreversible_requires_arbiter"
        )
        self.assertEqual(env.booked_slots, [])

    def test_tool_result_bounding_and_hold_tokens(self):
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="huge_read",
                description="return a huge string",
                side_effect=SideEffectLevel.READ_ONLY,
                handler=lambda args: "x" * 5000,
            )
        )
        registry.register(
            ToolSpec(
                name="hold_thing",
                description="hold",
                side_effect=SideEffectLevel.REVERSIBLE_HOLD,
                handler=lambda args, hold_token=None: {
                    "token": hold_token
                },
                rollback_handler=lambda args, hold_token=None: True,
            )
        )
        calls = {"n": 0}

        def model_fn(messages, tools, response_format):
            calls["n"] += 1
            if calls["n"] == 1:
                return ModelResponse(
                    content="",
                    tool_calls=[ToolCall("c1", "huge_read", {})],
                )
            if calls["n"] == 2:
                return ModelResponse(
                    content="",
                    tool_calls=[ToolCall("c2", "hold_thing", {"x": 1})],
                )
            return ModelResponse(content="done")

        loop = AgentLoop(
            MockModelClient(model_fn),
            registry,
            max_turns=4,
        )
        result = loop.run("hard", "active")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.output, "done")
        self.assertEqual(len(result.hold_tokens), 1)
        self.assertEqual(result.hold_tokens[0], "hold-1")
        self.assertEqual(len(registry.active_holds()), 1)
        self.assertTrue(registry.rollback(result.hold_tokens[0]))
        # The huge tool result was bounded before being appended to messages.
        tool_events = [
            event for event in loop.trace.events()
            if event.event_type == "tool_result"
        ]
        self.assertEqual(len(tool_events), 2)
        self.assertTrue(tool_events[0].payload["truncated"])


class DecayedPriorsTests(unittest.TestCase):
    def test_decay_half_life_shifts_toward_recent_observations(self):
        wiki = ExperienceWiki(":memory:")
        self.addCleanup(wiki.close)
        now = 1_700_000_000.0
        day = 86400.0
        for i in range(4):
            wiki.record_episode(
                f"old-{i}",
                "routine",
                "general",
                "old method",
                "completed",
                feedback_text="顺利",
                observed_avail=0.0,
                observed_reply=0.0,
                ts=now - 10.0 * day,
            )
        for i in range(2):
            wiki.record_episode(
                f"recent-{i}",
                "routine",
                "general",
                "recent method",
                "completed",
                feedback_text="顺利",
                observed_avail=1.0,
                observed_reply=1.0,
                ts=now - 1.0 * day,
            )
        static = wiki.estimate_priors("routine", "general", now_ts=now)
        static_explicit = wiki.estimate_priors(
            "routine", "general", now_ts=now, decay_half_life_days=None
        )
        self.assertEqual(static, static_explicit)
        self.assertAlmostEqual(static.avail_prior, 3.0 / 8.0)
        self.assertAlmostEqual(static.reply_rate, 3.0 / 8.0)
        self.assertEqual(static.n_avail, 6)
        self.assertEqual(static.n_reply, 6)

        decayed = wiki.estimate_priors(
            "routine",
            "general",
            now_ts=now,
            decay_half_life_days=3.0,
        )
        old_w = 0.5 ** (10.0 / 3.0)
        new_w = 0.5 ** (1.0 / 3.0)
        expected = (2.0 * new_w + 1.0) / (4.0 * old_w + 2.0 * new_w + 2.0)
        self.assertAlmostEqual(decayed.avail_prior, expected, places=12)
        self.assertAlmostEqual(decayed.reply_rate, expected, places=12)
        self.assertGreater(decayed.avail_prior, static.avail_prior + 0.15)
        self.assertEqual(decayed.n_avail, 6)
        self.assertEqual(decayed.n_reply, 6)
        self.assertEqual(decayed.source_episode_ids, static.source_episode_ids)

        for bad in (0, -1, -0.5):
            with self.assertRaises(ValueError):
                wiki.estimate_priors(
                    "routine",
                    "general",
                    now_ts=now,
                    decay_half_life_days=bad,
                )


if __name__ == "__main__":
    unittest.main()
