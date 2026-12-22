"""Unit tests for resilience, handoff timers, retraction, and race ordering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simon_harness.runtime import (
    Alarm,
    BudgetMeter,
    CircuitBreaker,
    ConflictError,
    DependencyFailure,
    ExecutionScope,
    FailureKind,
    LocalPair,
    check_reminder,
    classify_failure,
    db,
    effects,
    fire_reminder,
    invalidate_by_memory,
    publish_reminder,
    revoke_reminder,
    switch_order_experiment,
    uncovered_scope,
)


class ResilienceTests(unittest.TestCase):
    def test_circuit_breaker_transitions(self):
        now = [0.0]
        breaker = CircuitBreaker(
            failure_threshold=2,
            recovery_seconds=10.0,
            clock=lambda: now[0],
        )
        self.assertEqual(breaker.state, "closed")
        self.assertTrue(breaker.allow())
        self.assertEqual(breaker.call(lambda x: x + 1, 1), 2)
        breaker.record_failure()
        self.assertEqual(breaker.state, "closed")
        breaker.record_failure()
        self.assertEqual(breaker.state, "open")
        self.assertFalse(breaker.allow())
        with self.assertRaises(DependencyFailure) as caught:
            breaker.call(lambda: 1)
        self.assertEqual(caught.exception.kind, FailureKind.CIRCUIT_OPEN)

        now[0] = 10.0
        self.assertEqual(breaker.state, "half_open")
        self.assertTrue(breaker.allow())
        breaker.record_success()
        self.assertEqual(breaker.state, "closed")
        self.assertTrue(breaker.allow())
        self.assertEqual(breaker.failures, 0)

        breaker.record_failure()
        breaker.record_failure()
        now[0] = 20.0
        self.assertEqual(breaker.state, "half_open")
        breaker.record_failure()
        self.assertEqual(breaker.state, "open")

    def test_failure_classification(self):
        timeout = classify_failure(TimeoutError("slow"))
        self.assertEqual(timeout.kind, FailureKind.TIMEOUT)
        self.assertTrue(timeout.retryable)
        self.assertIn("slow", timeout.detail)

        transient = classify_failure(ConnectionError("reset"))
        self.assertEqual(transient.kind, FailureKind.TRANSIENT)
        self.assertTrue(transient.retryable)

        bad = classify_failure(ValueError("bad input"))
        self.assertEqual(bad.kind, FailureKind.BAD_INPUT)
        self.assertFalse(bad.retryable)

        auth = classify_failure(PermissionError("denied"))
        self.assertEqual(auth.kind, FailureKind.AUTH)

        original = DependencyFailure(
            FailureKind.RATE_LIMIT, retryable=True, detail="later"
        )
        self.assertIs(classify_failure(original), original)

    def test_budget_meter_atomic_refusal(self):
        meter = BudgetMeter(max_calls=2, max_tokens=10)
        meter.consume(calls=1, tokens=5)
        snap = meter.snapshot()
        self.assertEqual(snap["used_calls"], 1)
        self.assertEqual(snap["used_tokens"], 5)
        self.assertEqual(snap["remaining_calls"], 1)
        self.assertEqual(snap["remaining_tokens"], 5)

        with self.assertRaises(DependencyFailure) as caught:
            meter.consume(calls=2, tokens=0)
        self.assertEqual(caught.exception.kind, FailureKind.BUDGET)
        self.assertEqual(meter.snapshot()["used_calls"], 1)
        self.assertEqual(meter.snapshot()["used_tokens"], 5)

        with self.assertRaises(DependencyFailure):
            meter.consume(calls=1, tokens=6)
        self.assertEqual(meter.snapshot()["used_calls"], 1)
        self.assertEqual(meter.snapshot()["used_tokens"], 5)

        meter.consume(calls=1, tokens=5)
        self.assertEqual(meter.snapshot()["used_calls"], 2)
        self.assertEqual(meter.snapshot()["used_tokens"], 10)
        with self.assertRaises(DependencyFailure):
            meter.consume(calls=1, tokens=0)

    def test_execution_scope_cancel_and_deadline(self):
        now = [0.0]
        scope = ExecutionScope(deadline_ts=10.0, clock=lambda: now[0])
        self.assertFalse(scope.cancelled)
        self.assertFalse(scope.expired)
        self.assertAlmostEqual(scope.remaining(), 10.0)
        scope.check()
        now[0] = 4.0
        self.assertAlmostEqual(scope.remaining(), 6.0)
        now[0] = 10.0
        self.assertTrue(scope.expired)
        self.assertEqual(scope.remaining(), 0.0)
        with self.assertRaises(DependencyFailure) as caught:
            scope.check()
        self.assertEqual(caught.exception.kind, FailureKind.TIMEOUT)

        cancelled = ExecutionScope(deadline_ts=None)
        self.assertIsNone(cancelled.remaining())
        cancelled.cancel("user stop")
        self.assertTrue(cancelled.cancelled)
        with self.assertRaises(DependencyFailure) as caught:
            cancelled.check()
        self.assertEqual(caught.exception.kind, FailureKind.CANCELLED)
        self.assertIn("user stop", caught.exception.detail)


class HandoffTests(unittest.TestCase):
    def test_split_sqlite_failover_and_duplicate_suppression(self):
        with tempfile.TemporaryDirectory(prefix="simon_rt_") as tmp:
            pair = LocalPair(tmp)
            alarm = Alarm("job-1", 1, 10, 10)
            publish_reminder(pair.sink, alarm)
            acks = pair.arm(alarm)
            self.assertEqual(acks, {"A": True, "B": True})
            self.assertEqual(uncovered_scope(acks), ())

            results = pair.tick(10, fail_worker="A")
            self.assertTrue(any(row.get("executed") for row in results))
            rows = effects(pair.sink, "job-1")
            self.assertEqual(len(rows), 1)
            rev, owner, at, stale = rows[0]
            self.assertEqual(rev, 1)
            self.assertEqual(owner, "B")
            self.assertEqual(at, 10)
            self.assertEqual(stale, 0)

            # Duplicate tick via the recovered worker is suppressed by sink dedup.
            second = pair.tick(10)
            self.assertTrue(all(not row.get("executed") for row in second))
            self.assertEqual(len(effects(pair.sink, "job-1")), 1)
            pair.close()
        self.assertFalse(Path(tmp).exists())

    def test_worker_durability_across_fresh_pair_instance(self):
        with tempfile.TemporaryDirectory(prefix="simon_durable_") as tmp:
            pair1 = LocalPair(tmp)
            alarm = Alarm("job-durable", 1, 15, 15)
            publish_reminder(pair1.sink, alarm)
            pair1.arm(alarm)
            pair1.close()

            pair2 = LocalPair(tmp)
            pair2.tick(15, fail_worker="A")
            rows = effects(pair2.sink, "job-durable")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][1], "B")
            pair2.close()

    def test_uncovered_scope_when_worker_missing(self):
        self.assertEqual(
            uncovered_scope({}, "one_worker"),
            ("A_exit", "B_exit"),
        )
        self.assertEqual(
            uncovered_scope({"A": True, "B": False}),
            ("A_exit", "A_file"),
        )
        self.assertEqual(
            uncovered_scope({"A": True, "B": True}),
            (),
        )
        with self.assertRaises(ValueError):
            uncovered_scope({"A": True}, "unknown")

    def test_switch_order_races(self):
        with tempfile.TemporaryDirectory(prefix="simon_switch_") as tmp:
            root = Path(tmp)
            pre = switch_order_experiment(
                root / "pre_sink.sqlite",
                root / "pre_workers",
                "pre_register",
            )
            switch = switch_order_experiment(
                root / "switch_sink.sqlite",
                root / "switch_workers",
                "switch_first",
            )
            self.assertEqual(pre["total"], 8)
            self.assertEqual(pre["missed"], 0)
            self.assertEqual(switch["total"], 8)
            self.assertEqual(switch["missed"], 3)
            self.assertEqual(pre["executed"], 8)
            self.assertEqual(switch["executed"], 5)

    def test_publish_guard_retract_and_fire_rules(self):
        with tempfile.TemporaryDirectory(prefix="simon_sink_") as tmp:
            sink = Path(tmp) / "sink.sqlite"
            alarm = Alarm(
                "job-mem",
                1,
                20,
                20,
                memory_deps={"episode_ids": ["ep1", "ep2"]},
            )
            publish_reminder(
                sink,
                alarm,
                memory_validator=lambda deps: (True, []),
            )
            # A rejecting validator blocks firing atomically.
            blocked = fire_reminder(
                sink,
                "job-mem",
                1,
                "A",
                20,
                memory_validator=lambda deps: (False, ["retracted:ep1"]),
            )
            self.assertFalse(blocked["executed"])
            self.assertEqual(blocked["reason"], "memory_invalid")
            self.assertEqual(effects(sink, "job-mem"), [])

            # Invalidation revokes active rows tied to retracted episodes.
            invalidated = invalidate_by_memory(sink, {"ep1"})
            self.assertEqual(len(invalidated), 1)
            self.assertEqual(invalidated[0]["job"], "job-mem")
            self.assertEqual(invalidated[0]["rev"], 1)
            self.assertTrue(any("retracted:ep1" in r for r in invalidated[0]["reasons"]))
            after = fire_reminder(sink, "job-mem", 1, "A", 20)
            self.assertFalse(after["executed"])
            self.assertEqual(after["reason"], "revoked")

            # Publishing again with a rejecting memory validator raises ConflictError.
            with self.assertRaises(ConflictError):
                publish_reminder(
                    sink,
                    Alarm(
                        "job-bad",
                        1,
                        30,
                        30,
                        memory_deps={"episode_ids": ["epx"]},
                    ),
                    memory_validator=lambda deps: (False, ["retracted:epx"]),
                )
            self.assertEqual(fire_reminder(sink, "job-bad", 1, "A", 30)["reason"], "missing")

            # Revision replacement and revocation semantics.
            old = Alarm("job-rev", 1, 40, 40)
            new = Alarm("job-rev", 2, 45, 45)
            publish_reminder(sink, old)
            with self.assertRaises(ConflictError):
                publish_reminder(sink, new)  # predecessor required
            with self.assertRaises(ConflictError):
                publish_reminder(sink, new, previous=Alarm("job-rev", 1, 35, 40))
            publish_reminder(sink, new, previous=old)
            stale = fire_reminder(sink, "job-rev", 1, "A", 45)
            self.assertFalse(stale["executed"])
            self.assertEqual(stale["reason"], "stale_revision")
            delivered = fire_reminder(sink, "job-rev", 2, "A", 45)
            self.assertTrue(delivered["executed"])
            self.assertEqual(delivered["rev"], 2)
            duplicate = fire_reminder(sink, "job-rev", 2, "B", 45)
            self.assertFalse(duplicate["executed"])
            self.assertEqual(duplicate["reason"], "duplicate")
            self.assertFalse(revoke_reminder(sink, "job-rev", expected_rev=1))
            self.assertTrue(revoke_reminder(sink, "job-rev", expected_rev=2))
            self.assertEqual(len(effects(sink, "job-rev")), 1)

            # check_reminder directly uses ConflictError.
            with db(sink) as conn:
                conn.execute("BEGIN IMMEDIATE")
                with self.assertRaises(ConflictError):
                    check_reminder(
                        conn,
                        Alarm("job-rev", 3, 50, 50),
                        previous=None,
                    )
        self.assertFalse(Path(tmp).exists())


if __name__ == "__main__":
    unittest.main()
