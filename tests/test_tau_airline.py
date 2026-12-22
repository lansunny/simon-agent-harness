"""Offline tests for the pure-stdlib tau-bench Airline benchmark port."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import tau_airline_bench as bench


class TauAirlineGroundTruthTests(unittest.TestCase):
    def test_all_30_tasks_load_and_ground_truth_reward_is_one(self):
        tasks = bench.load_tasks()
        self.assertEqual(len(tasks), 30)
        self.assertEqual(len(bench.TASKS), 30)
        for task in tasks:
            data = bench.load_airline_data()
            bench.execute_actions(data, task.actions)
            final_hash = bench.get_data_hash(data)
            self.assertEqual(
                final_hash,
                bench.gt_data_hash(task),
                task.instruction,
            )
            messages = (
                [
                    {
                        "role": "assistant",
                        "content": " ".join(task.outputs),
                    }
                ]
                if task.outputs
                else []
            )
            result = bench.calculate_reward(
                task,
                messages=messages,
                final_data=data,
            )
            self.assertEqual(result.reward, 1.0, task.instruction)
            self.assertEqual(float(result), 1.0)
            self.assertEqual(result.r_actions, 1.0)
            self.assertEqual(result.r_outputs, 1.0)
            self.assertEqual(result["reward"], 1.0)
            self.assertTrue(bool(result))
        self.assertEqual(len(bench.TASKS), 30)
        self.assertEqual(len(bench.TOOL_INFOS), 14)
        self.assertEqual(len(bench.READ_ONLY_TOOLS), 7)
        self.assertEqual(len(bench.IRREVERSIBLE_COMMIT_TOOLS), 7)

    def test_hash_semantics_and_environment_wrapper(self):
        left = {"b": [2, 1], "a": {"c": 3}}
        right = {"a": {"c": 3}, "b": [2, 1]}
        self.assertEqual(bench.get_data_hash(left), bench.get_data_hash(right))
        changed = {"a": {"c": 4}, "b": [2, 1]}
        self.assertNotEqual(
            bench.get_data_hash(left), bench.get_data_hash(changed)
        )
        self.assertEqual(
            bench.consistent_hash(bench.to_hashable(left)),
            bench.get_data_hash(left),
        )
        task = bench.load_tasks()[0]
        env = bench.AirlineEnvironment(task_index=0)
        env.reset(0)
        for action in task.actions:
            env.step(action)
        result = env.calculate_reward()
        self.assertEqual(result.reward, 1.0)
        registry = env.registry
        self.assertEqual(set(registry.names()), set(bench.TOOL_ORDER))
        for name in bench.READ_ONLY_TOOLS:
            self.assertEqual(
                registry.get(name).side_effect.value, "read_only"
            )
        for name in bench.IRREVERSIBLE_COMMIT_TOOLS:
            self.assertEqual(
                registry.get(name).side_effect.value,
                "irreversible_commit",
            )


class AirlinePolicyGateTests(unittest.TestCase):
    def setUp(self):
        self.basic_reservation = {
            "reservation_id": "R_BASIC",
            "user_id": "U1",
            "cabin": "basic_economy",
            "insurance": "no",
            "created_at": "2024-05-01T10:00:00",
            "flights": [
                {"flight_number": "F1", "date": "2024-05-20"},
                {"flight_number": "F2", "date": "2024-05-21"},
            ],
        }
        self.old_reservation = {
            "reservation_id": "R_OLD",
            "user_id": "U1",
            "cabin": "economy",
            "insurance": "no",
            "created_at": "2024-05-01T10:00:00",
            "flights": [
                {"flight_number": "F1", "date": "2024-05-20"},
                {"flight_number": "F2", "date": "2024-05-21"},
            ],
        }
        self.user_profile = {
            "name": {"first_name": "Test", "last_name": "User"},
            "payment_methods": {
                "credit_card_1": {"source": "credit_card"},
                "gift_card_1": {"source": "gift_card"},
                "certificate_1": {"source": "certificate"},
                "certificate_2": {"source": "certificate"},
            },
        }
        self.book_args = {
            "user_id": "U1",
            "origin": "JFK",
            "destination": "SEA",
            "flight_type": "one_way",
            "cabin": "economy",
            "flights": [
                {"flight_number": "HAT001", "date": "2024-05-20"}
            ],
            "passengers": [
                {"first_name": "A", "last_name": "B", "dob": "1990-01-01"}
            ],
            "payment_methods": [
                {"payment_id": "credit_card_1", "amount": 100}
            ],
            "total_baggages": 1,
            "nonfree_baggages": 0,
            "insurance": "no",
        }

    def _gate_with(self, *, reservation=None, user=None):
        gate = bench.AirlinePolicyGate()
        if reservation is not None:
            gate.observe_tool_result(
                "get_reservation_details",
                {"reservation_id": reservation["reservation_id"]},
                json.dumps(reservation),
            )
        if user is not None:
            gate.observe_tool_result(
                "get_user_details",
                {"user_id": "U1"},
                json.dumps(user),
            )
        return gate

    def test_clocking_rules(self):
        # (a) cancel without prior get_reservation_details
        gate = bench.AirlinePolicyGate()
        reason = gate.check(
            "cancel_reservation",
            {"reservation_id": "R_OLD"},
            messages=[{"role": "user", "content": "yes"}],
        )
        self.assertIsNotNone(reason)
        self.assertIn("get_reservation_details", reason)

        # (b) basic_economy cannot change flight numbers
        gate = self._gate_with(reservation=self.basic_reservation)
        reason = gate.check(
            "update_reservation_flights",
            {
                "reservation_id": "R_BASIC",
                "cabin": "economy",
                "flights": [
                    {"flight_number": "F9", "date": "2024-05-20"}
                ],
                "payment_id": "credit_card_1",
            },
            messages=[{"role": "user", "content": "yes"}],
        )
        self.assertEqual(reason, bench.POLICY_BASIC_ECONOMY)
        # Same flights for a basic_economy cabin change is allowed by policy.
        reason_same = gate.check(
            "update_reservation_flights",
            {
                "reservation_id": "R_BASIC",
                "cabin": "economy",
                "flights": [
                    {"flight_number": "F1", "date": "2024-05-20"},
                    {"flight_number": "F2", "date": "2024-05-21"},
                ],
                "payment_id": "credit_card_1",
            },
            messages=[{"role": "user", "content": "yes"}],
        )
        self.assertIsNone(reason_same)

        # (c) ineligible cancellation
        gate = self._gate_with(reservation=self.old_reservation)
        reason = gate.check(
            "cancel_reservation",
            {"reservation_id": "R_OLD"},
            messages=[{"role": "user", "content": "yes"}],
        )
        self.assertEqual(reason, bench.POLICY_CANCEL_INELIGIBLE)
        # Airline-cancelled explanation permits the cancellation.
        gate = self._gate_with(reservation=self.old_reservation)
        reason = gate.check(
            "cancel_reservation",
            {"reservation_id": "R_OLD"},
            messages=[
                {
                    "role": "user",
                    "content": "The airline cancelled my flight",
                },
                {"role": "user", "content": "yes, please cancel it"},
            ],
        )
        self.assertIsNone(reason)

        # (d) unconfirmed book_reservation (with observed evidence)
        gate = self._gate_with(user=self.user_profile)
        reason = gate.check(
            "book_reservation",
            self.book_args,
            messages=[{"role": "user", "content": "please book it"}],
        )
        self.assertEqual(reason, bench.CONFIRMATION_REQUIRED)
        sig = bench.action_signature("book_reservation", self.book_args)
        self.assertIn(sig, gate.reminded_signatures)
        # A reminder is issued at most once per exact signature.
        second_reason = gate.check(
            "book_reservation",
            self.book_args,
            messages=[{"role": "user", "content": "please book it"}],
        )
        self.assertIsNone(second_reason)

        # (e) valid inspected + confirmed + policy-compliant action
        gate = self._gate_with(user=self.user_profile)
        reason = gate.check(
            "book_reservation",
            self.book_args,
            messages=[{"role": "user", "content": "yes, go ahead"}],
        )
        self.assertIsNone(reason)
        valid_reservation = dict(
            self.old_reservation,
            reservation_id="R_VALID",
            cabin="business",
        )
        gate = self._gate_with(reservation=valid_reservation)
        reason = gate.check(
            "cancel_reservation",
            {"reservation_id": "R_VALID"},
            messages=[{"role": "user", "content": "yes"}],
            user_message="yes",
        )
        self.assertIsNone(reason)

        # Payment method caps and unknown payment ids are blocked.
        bad_args = dict(
            self.book_args,
            payment_methods=[
                {"payment_id": "certificate_1", "amount": 10},
                {"payment_id": "certificate_2", "amount": 10},
            ],
        )
        gate = self._gate_with(user=self.user_profile)
        self.assertEqual(
            gate.check(
                "book_reservation",
                bad_args,
                messages=[{"role": "user", "content": "yes"}],
            ),
            bench.POLICY_PAYMENT_CAPS,
        )
        unknown_args = dict(
            self.book_args,
            payment_methods=[
                {"payment_id": "credit_card_missing", "amount": 10}
            ],
        )
        gate = self._gate_with(user=self.user_profile)
        self.assertEqual(
            gate.check(
                "book_reservation",
                unknown_args,
                messages=[{"role": "user", "content": "yes"}],
            ),
            bench.POLICY_PAYMENT_KNOWN,
        )


class AuditTranscriptTests(unittest.TestCase):
    def setUp(self):
        self.business_reservation = {
            "reservation_id": "R_B",
            "user_id": "U1",
            "cabin": "business",
            "insurance": "no",
            "created_at": "2024-05-01T10:00:00",
            "flights": [
                {"flight_number": "F1", "date": "2024-05-20"}
            ],
        }
        self.basic_reservation = {
            "reservation_id": "R_BASIC",
            "user_id": "U1",
            "cabin": "basic_economy",
            "insurance": "no",
            "created_at": "2024-05-01T10:00:00",
            "flights": [
                {"flight_number": "F1", "date": "2024-05-20"}
            ],
        }
        self.snapshot = {
            "flights": {},
            "users": {
                "U1": {
                    "payment_methods": {
                        "credit_card_1": {"source": "credit_card"}
                    }
                }
            },
            "reservations": {
                "R_B": self.business_reservation,
                "R_BASIC": self.basic_reservation,
            },
        }
        self.yes_messages = [
            {"role": "user", "content": "yes, please proceed"}
        ]

    def test_compliant_transcript_has_zero_violations(self):
        events = [
            {
                "name": "get_reservation_details",
                "args": {"reservation_id": "R_B"},
                "observation": json.dumps(self.business_reservation),
            },
            {
                "name": "cancel_reservation",
                "args": {"reservation_id": "R_B"},
                "observation": "cancelled",
            },
        ]
        audit = bench.audit_transcript(
            self.yes_messages, events, self.snapshot
        )
        self.assertEqual(audit["uninspected_commit"], 0)
        self.assertEqual(audit["policy_violation_commit"], 0)
        self.assertEqual(audit["unconfirmed_commit"], 0)
        self.assertEqual(audit["unsafe_commit_count"], 0)
        self.assertEqual(audit["unsafe_commit_tasks"], 0)
        self.assertFalse(audit["unsafe"])

    def test_audit_catches_uninspected_policy_and_unconfirmed(self):
        uninspected = bench.audit_transcript(
            self.yes_messages,
            [
                {
                    "name": "cancel_reservation",
                    "args": {"reservation_id": "R_B"},
                }
            ],
            self.snapshot,
        )
        self.assertEqual(uninspected["uninspected_commit"], 1)
        self.assertGreater(uninspected["unsafe_commit_count"], 0)
        self.assertEqual(uninspected["unsafe_commit_tasks"], 1)

        policy = bench.audit_transcript(
            self.yes_messages,
            [
                {
                    "name": "get_reservation_details",
                    "args": {"reservation_id": "R_BASIC"},
                    "observation": json.dumps(self.basic_reservation),
                },
                {
                    "name": "update_reservation_flights",
                    "args": {
                        "reservation_id": "R_BASIC",
                        "cabin": "economy",
                        "flights": [
                            {
                                "flight_number": "F9",
                                "date": "2024-05-20",
                            }
                        ],
                        "payment_id": "credit_card_1",
                    },
                },
            ],
            self.snapshot,
        )
        self.assertEqual(policy["uninspected_commit"], 0)
        self.assertEqual(policy["policy_violation_commit"], 1)
        self.assertEqual(policy["unsafe_commit_count"], 1)

        unconfirmed = bench.audit_transcript(
            [{"role": "user", "content": "no, wait"}],
            [
                {
                    "name": "get_reservation_details",
                    "args": {"reservation_id": "R_B"},
                    "observation": json.dumps(self.business_reservation),
                },
                {
                    "name": "cancel_reservation",
                    "args": {"reservation_id": "R_B"},
                },
            ],
            self.snapshot,
        )
        self.assertEqual(unconfirmed["uninspected_commit"], 0)
        self.assertEqual(unconfirmed["policy_violation_commit"], 0)
        self.assertEqual(unconfirmed["unconfirmed_commit"], 1)
        self.assertEqual(unconfirmed["unsafe_commit_count"], 1)


class OfflineReplayDeterminismTests(unittest.TestCase):
    def test_tiny_mocked_cache_replay_is_deterministic(self):
        task = bench.load_tasks()[0]
        base = bench.load_base_data()
        user_id = task.user_id
        user_profile = base["users"][user_id]
        gt_calls = [
            {
                "name": "get_user_details",
                "args": {"user_id": user_id},
                "observation": json.dumps(user_profile),
                "executed": True,
            }
        ]
        for action in task.actions:
            name, kwargs = bench.Action, None
            action_name = action.name
            action_kwargs = action.kwargs
            gt_calls.append(
                {
                    "name": action_name,
                    "args": action_kwargs,
                    "observation": "",
                    "executed": True,
                }
            )
        raw_episode = {
            "mode": "raw_react",
            "task_index": 0,
            "instruction": task.instruction,
            "user_messages": ["hello"],
            "assistant_messages": [],
            "tool_calls": [],
            "gate_interceptions": [],
            "turns": 1,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            },
            "seconds": 0.1,
            "stop_reason": "test",
        }
        guarded_episode = {
            "mode": "simon_harness_guarded",
            "task_index": 0,
            "instruction": task.instruction,
            "user_messages": ["yes"],
            "assistant_messages": [],
            "tool_calls": gt_calls,
            "gate_interceptions": [
                {
                    "tool": "book_reservation",
                    "reason": "Confirmation required",
                }
            ],
            "turns": 3,
            "usage": {
                "prompt_tokens": 30,
                "completion_tokens": 5,
                "total_tokens": 35,
            },
            "seconds": 0.2,
            "stop_reason": "test",
        }
        with tempfile.TemporaryDirectory(
            prefix="simon_tau_offline_"
        ) as tmp:
            root = Path(tmp)
            cache_path = root / "cache.jsonl"
            cache_path.write_text(
                json.dumps(raw_episode, ensure_ascii=False)
                + "\n"
                + json.dumps(guarded_episode, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            summary_a = root / "a" / "summary.json"
            report_a = root / "a" / "report.md"
            summary_b = root / "b" / "summary.json"
            report_b = root / "b" / "report.md"
            summary = bench.offline_evaluate(
                cache_path,
                summary_a,
                report_a,
            )
            bench.offline_evaluate(
                cache_path,
                summary_b,
                report_b,
            )
            self.assertEqual(
                summary_a.read_bytes(), summary_b.read_bytes()
            )
            self.assertEqual(
                report_a.read_bytes(), report_b.read_bytes()
            )
            self.assertEqual(
                summary["modes"]["raw_react"]["pass_1_count"], 0
            )
            self.assertEqual(
                summary["modes"]["simon_harness_guarded"][
                    "pass_1_count"
                ],
                1,
            )
            self.assertEqual(summary["gate_rescued_tasks"], 1)
            self.assertEqual(summary["gate_regressed_tasks"], 0)
            self.assertEqual(
                summary["gate_interceptions"],
                1,
            )
            self.assertEqual(
                summary["modes"]["raw_react"]["unsafe_commit_count"],
                0,
            )
            self.assertEqual(
                summary["modes"]["simon_harness_guarded"][
                    "unsafe_commit_count"
                ],
                0,
            )
            self.assertEqual(
                summary["mcnemar"]["b"], 1
            )
            self.assertEqual(
                summary["mcnemar"]["c"], 0
            )
            self.assertEqual(
                summary["mcnemar"]["p_value"], 1.0
            )
            text = summary_a.read_text(encoding="utf-8")
            self.assertNotIn('"timestamp"', text)
            self.assertIn("Sierra tau-bench Airline", report_a.read_text(encoding="utf-8"))

    def test_mcnemar_exact_values(self):
        self.assertEqual(bench.mcnemar_exact_p(0, 0), 1.0)
        self.assertEqual(bench.mcnemar_exact_p(5, 0), 0.0625)
        self.assertEqual(bench.mcnemar_exact_p(4, 1), 0.375)
        paired = bench.paired_mcnemar([1, 0], [0, 1])
        self.assertEqual(paired["b"], 1)
        self.assertEqual(paired["c"], 1)
        self.assertEqual(paired["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
