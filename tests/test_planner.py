"""Unit tests for the planning layer."""

from __future__ import annotations

import unittest

from simon_harness.planner import (
    CORNER,
    Case,
    Config,
    Engine,
    Goal,
    Plan,
    STEP,
    SafeVoiCase,
    choose_best,
    entropy_binary,
    evaluate_policy_action,
    exact_schedule,
    guard,
    replay,
    safe_voi_exact,
    safe_voi_pruned,
    select_safe_voi,
    simulate,
    timed_voi_unconstrained,
    worst_case_critical,
    worst_case_critical_action,
)
from simon_harness.planner.safe_voi import (
    BASE_SEEDS,
    REGIMES,
    expected_critical,
    query_score,
    skip_score,
)


BASE = (
    Goal("A", 170, 15, 20, 45, 100, 20),
    Goal("B", 195, 10, 25, 50, 65, 12),
    Goal("C", 215, 10, 15, 35, 40, 8),
)
BUSY = ((), ((55, 115),), ((20, 90),), ((40, 70), (105, 140)))


def case_at(slack, busy=(), device=0, discount=1, spacing=0):
    from dataclasses import replace

    goals = tuple(
        replace(
            g,
            deadline=g.deadline + slack + i * spacing,
            quality=g.quality // discount,
        )
        for i, g in enumerate(BASE)
    )
    return Case(goals, busy, device)


class PortfolioSearchGuardTests(unittest.TestCase):
    def test_simulation_and_exact_schedule(self):
        case = case_at(50, BUSY[1], 0)
        trace = []
        plan = Plan((0, 1, 2), (0, 1, 2), frozenset({0, 1, 2}))
        hard, total = simulate(case, plan, 20, CORNER, trace)
        self.assertGreaterEqual(hard, 0)
        self.assertGreaterEqual(total, hard)
        self.assertTrue(trace)
        self.assertEqual(STEP, 5)

        best_plan = exact_schedule(case, 20)
        self.assertIsInstance(best_plan, Plan)
        best_hard = simulate(case, best_plan, 20, CORNER)[0]
        self.assertEqual(best_hard, 0)
        self.assertTrue(all(
            simulate(case, p, 20, CORNER)[0] >= best_hard
            for p in (
                Plan((0, 1, 2), (0, 1, 2), frozenset({0, 1, 2})),
                Plan((0, 1, 2), (0, 1, 2), frozenset()),
            )
        ))

    def test_search_engine_result_contract_and_guard_monotonicity(self):
        case = case_at(50, BUSY[1], 0)
        engine = Engine(case, 25, Config(width=4, defer=True))
        result = engine.advance(64)
        self.assertEqual(replay(case, 25, result.plan), result.upper)
        self.assertLessEqual(result.lower[0], result.upper[0])
        self.assertLessEqual(result.lower, result.upper)
        self.assertLessEqual(result.expanded, 64)

        low = guard(case, 0, 0)
        high = guard(case, 0, 64)
        self.assertGreater(high.alert_at, low.alert_at)
        self.assertGreaterEqual(high.alert_at, low.alert_at)

        # Any verified wait is backed by a witness that survives the strict
        # compound-failure corner with zero irreversible loss at alert_at.
        for advice in (low, high):
            if advice.alert_at > 0:
                self.assertIsNotNone(advice.witness)
                self.assertEqual(
                    simulate(case, advice.witness, advice.alert_at, CORNER)[0],
                    0,
                )
            self.assertGreaterEqual(advice.expanded, 0)
        self.assertLessEqual(high.expanded, 64)
        self.assertTrue(high.exact)
        self.assertEqual(
            high.conflict_by,
            (high.alert_at // STEP + 1) * STEP,
        )

        with self.assertRaises(ValueError):
            guard(case, 0, -1)


class SafeVoiTests(unittest.TestCase):
    def test_pruned_matches_exact_and_never_violates_critical_safety(self):
        for regime in REGIMES:
            for i in range(8):
                case = SafeVoiCase(BASE_SEEDS[regime] + i, regime)
                pruned = safe_voi_pruned(case)
                exact = safe_voi_exact(case)
                self.assertEqual(pruned["action"], exact["action"])
                self.assertAlmostEqual(pruned["score"], exact["score"], places=9)
                action = pruned["action"]
                expected_tasks, critical_ok, critical_exp = evaluate_policy_action(
                    case, action
                )
                self.assertAlmostEqual(expected_tasks, pruned["score"], places=9)
                self.assertEqual(critical_ok, 1)
                self.assertEqual(
                    critical_ok, worst_case_critical_action(case, action)
                )
                self.assertAlmostEqual(
                    critical_exp, expected_critical(case, action), places=12
                )

    def test_prehold_enabled_agrees_with_unconstrained_voi(self):
        for i in range(16):
            case = SafeVoiCase(BASE_SEEDS["prehold_enabled"] + i, "prehold_enabled")
            selected = select_safe_voi(case)
            unconstrained_action, _ = timed_voi_unconstrained(case)
            self.assertEqual(selected["action"], unconstrained_action)
            self.assertEqual(
                worst_case_critical_action(case, selected["action"]), 1
            )

    def test_prior_override_changes_query_while_true_dynamics_are_independent(self):
        found = None
        profiles = (
            ([0.01] * 6, [0.01] * 6),
            ([0.99] * 6, [0.99] * 6),
            ([0.8] * 6, [0.35] * 6),
            ([0.2] * 6, [0.9] * 6),
        )
        for regime in REGIMES:
            for i in range(64):
                case = SafeVoiCase(BASE_SEEDS[regime] + i, regime)
                baseline = select_safe_voi(case)
                for est_p, est_reply in profiles:
                    override = select_safe_voi(
                        case, est_p=est_p, est_reply=est_reply
                    )
                    if override["action"] != baseline["action"]:
                        found = (case, baseline, override, est_p, est_reply)
                        break
                if found:
                    break
            if found:
                break
        self.assertIsNotNone(found)
        case, baseline, override, est_p, est_reply = found
        self.assertIn("action", override)
        self.assertIn("predicted_score", override)
        self.assertIn("pruned", override)
        self.assertIn("scored", override)
        self.assertIn("bounds", override)
        self.assertIn("safe_actions", override)
        self.assertIn(0, override["safe_actions"])

        base_true = evaluate_policy_action(case, baseline["action"])
        over_true = evaluate_policy_action(case, override["action"])
        self.assertEqual(base_true, evaluate_policy_action(case, baseline["action"]))
        self.assertEqual(over_true, evaluate_policy_action(case, override["action"]))
        action = override["action"]
        if action == 0:
            expected_score = skip_score(case, {})
        else:
            expected_score = query_score(case, action - 1, {})
        self.assertAlmostEqual(over_true[0], expected_score, places=12)
        self.assertEqual(over_true[1], worst_case_critical_action(case, action))
        self.assertAlmostEqual(
            over_true[2], expected_critical(case, action), places=12
        )

        # Overrides also flow through the reference-shaped wrapper.
        pruned_override = safe_voi_pruned(
            case, est_p=est_p, est_reply=est_reply
        )
        self.assertEqual(pruned_override["action"], override["action"])

    def test_conservative_est_reply_gate_and_helpers(self):
        case = SafeVoiCase(4100, "tight_critical")
        case.prehold = False
        case.crit_deadline = 1
        case.delays = (1, 1, 1, 1, 1, 1)
        case.replies = (0.6, 0.6, 0.6, 0.6, 0.6, 0.6)
        self.assertEqual(
            [worst_case_critical(case, q) for q in range(6)], [0] * 6
        )
        self.assertEqual(
            [case.worst_case_critical(q) for q in range(6)], [0] * 6
        )
        default_decision = select_safe_voi(case)
        self.assertEqual(default_decision["safe_actions"], [0])
        belief_decision = select_safe_voi(case, est_reply=[1.0] * 6)
        self.assertEqual(belief_decision["safe_actions"], [0, 1, 2, 3, 4, 5, 6])

        self.assertEqual(entropy_binary(0.0), 0.0)
        self.assertEqual(entropy_binary(1.0), 0.0)
        self.assertAlmostEqual(entropy_binary(0.5), 1.0)
        action, score = choose_best(case, actions=[0, 1], est_p=[0.5] * 6)
        self.assertIn(action, (0, 1))
        self.assertIsInstance(score, float)


if __name__ == "__main__":
    unittest.main()
