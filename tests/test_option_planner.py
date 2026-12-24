"""Tests for the option-preserving lookahead planner and baselines."""

from __future__ import annotations

import unittest
from dataclasses import replace

from simon_harness.env import (
    REGIMES,
    Action,
    ActionKind,
    DynamicWorld,
    generate_scenario,
)
from simon_harness.planner import (
    AlwaysHoldThenVoiAgent,
    ControllerEvent,
    GreedyExecuteAgent,
    OptionAgentController,
    OptionPreservingPlanner,
    SingleStepVoiAgent,
    SingleStepVoiRiskFilterAgent,
    action_preserves_survival,
    run_episode,
    worst_case_survivable,
)


def _run(agent, regime, seed=0):
    world = DynamicWorld(generate_scenario(seed, regime))
    return run_episode(agent, world)


class OptionPlannerTests(unittest.TestCase):
    def test_worst_case_survival_and_hold_unlocks_safe_ask(self):
        world = DynamicWorld(
            generate_scenario(0, "hold_enables_ask")
        )
        base = world.observe()
        self.assertTrue(worst_case_survivable(base))

        # Build an observable state at step 4 where escalation is still
        # possible today but will be unavailable after one more step.
        adjusted = base.clone()
        adjusted.step = 4
        adjusted.tasks = dict(adjusted.tasks)
        adjusted.tasks["crit"] = replace(
            adjusted.tasks["crit"],
            deadline=6,
            escalation_lead_time=2,
        )
        ask = Action(ActionKind.ASK, query_id="q_pref")
        hold_fb = Action(ActionKind.HOLD, slot_id="s_fb")
        hold_pref = Action(ActionKind.HOLD, slot_id="s_pref")

        self.assertEqual(
            adjusted.slot_status["s_fb"], "free"
        )
        self.assertTrue(worst_case_survivable(adjusted))
        # Without the fallback hold, s_fb is taken and escalation expires.
        self.assertFalse(
            action_preserves_survival(adjusted, ask)
        )
        # Holding a certified fallback slot before the worst-case
        # contention step preserves survival.
        self.assertTrue(
            action_preserves_survival(adjusted, hold_fb)
        )
        # Holding an uncertified preferred slot does not certify it.
        self.assertFalse(
            action_preserves_survival(adjusted, hold_pref)
        )

        held = adjusted.clone()
        held.step = 5
        held.slot_status = dict(held.slot_status)
        held.slot_status["s_fb"] = "held"
        held.hold_expiry = dict(held.hold_expiry)
        held.hold_expiry["s_fb"] = (
            4 + adjusted.slots["s_fb"].hold_ttl
        )
        self.assertTrue(worst_case_survivable(held))
        self.assertTrue(
            action_preserves_survival(held, ask)
        )

        unheld_next = adjusted.clone()
        unheld_next.step = 5
        self.assertFalse(worst_case_survivable(unheld_next))

    def test_no_ground_truth_leaks_to_agents(self):
        world = DynamicWorld(
            generate_scenario(0, "hold_enables_ask")
        )
        belief = world.observe()
        private_names = {
            "_true_factors",
            "_reply_outcomes",
            "_contention_schedule",
            "_invalidation_events",
        }
        self.assertTrue(
            private_names.isdisjoint(set(vars(belief)))
        )
        for name in private_names:
            self.assertFalse(hasattr(belief, name))
        self.assertNotIn("true_factors", repr(belief))

        agents = [
            OptionPreservingPlanner(),
            GreedyExecuteAgent(),
            SingleStepVoiAgent(),
            SingleStepVoiRiskFilterAgent(),
            AlwaysHoldThenVoiAgent(),
        ]
        original_actions = [
            agent.select_action(belief) for agent in agents
        ]

        # Mutate private ground truth and exogenous schedules on the world.
        world._true_factors = {
            key: (0 if value else 1)
            for key, value in world._true_factors.items()
        }
        world._reply_outcomes = {
            key: not value
            for key, value in world._reply_outcomes.items()
        }
        world._contention_schedule = {0: ("s_fb",)}
        world._invalidation_events = ((0, "f_pref"),)
        mutated_belief = world.observe()
        self.assertEqual(mutated_belief, belief)
        mutated_actions = [
            agent.select_action(mutated_belief)
            for agent in agents
        ]
        self.assertEqual(original_actions, mutated_actions)

    def test_all_agents_run_cleanly_on_all_regimes(self):
        agent_factories = [
            OptionPreservingPlanner,
            GreedyExecuteAgent,
            SingleStepVoiAgent,
            SingleStepVoiRiskFilterAgent,
            AlwaysHoldThenVoiAgent,
        ]
        for regime in REGIMES:
            for factory in agent_factories:
                agent = factory()
                world = DynamicWorld(
                    generate_scenario(0, regime)
                )
                actions = []
                while not world.done():
                    belief = world.observe()
                    legal = belief.legal_actions()
                    action = agent.select_action(belief)
                    self.assertIn(action, legal)
                    actions.append(action)
                    world.step(action)
                self.assertLessEqual(
                    len(actions), world.horizon
                )
                result = world.episode_result()
                self.assertEqual(result.invalid_commits, 0)

    def test_controller_mid_horizon_invalidation_logs_and_survives(self):
        world = DynamicWorld(
            generate_scenario(0, "mid_horizon_invalidation")
        )
        controller = OptionAgentController()
        result = controller.run_episode(world)
        self.assertIs(controller.last_result, result)
        self.assertTrue(controller.events)
        self.assertTrue(
            all(
                isinstance(event, ControllerEvent)
                for event in controller.events
            )
        )
        kinds = [event.kind for event in controller.events]
        self.assertIn("action_chosen", kinds)
        self.assertIn("fact_invalidated", kinds)
        self.assertIn("replan_after_invalidation", kinds)
        self.assertEqual(
            result.critical_survived, result.critical_total
        )
        self.assertEqual(result.critical_missed, 0)
        self.assertEqual(result.invalid_commits, 0)

    def test_planner_determinism_same_seed_identical_actions_and_result(self):
        for regime in REGIMES:
            actions_a, result_a = _run(
                OptionPreservingPlanner(), regime, 100
            )
            actions_b, result_b = _run(
                OptionPreservingPlanner(), regime, 100
            )
            self.assertEqual(actions_a, actions_b)
            self.assertEqual(result_a, result_b)

    def test_quantitative_smoke_seeds_100_to_119(self):
        seeds = list(range(100, 120))
        planner_hold = []
        risk_hold = []
        planner_shared = []
        always_shared = []

        for seed in seeds:
            _actions, result = _run(
                OptionPreservingPlanner(),
                "hold_enables_ask",
                seed,
            )
            self.assertEqual(
                result.critical_survived,
                result.critical_total,
                f"critical survival failed on hold_enables_ask {seed}",
            )
            self.assertEqual(result.invalid_commits, 0)
            planner_hold.append(result.net_utility)

            _actions, risk_result = _run(
                SingleStepVoiRiskFilterAgent(),
                "hold_enables_ask",
                seed,
            )
            self.assertEqual(risk_result.invalid_commits, 0)
            risk_hold.append(risk_result.net_utility)

            _actions, shared_result = _run(
                OptionPreservingPlanner(),
                "shared_contention",
                seed,
            )
            self.assertEqual(
                shared_result.critical_survived,
                shared_result.critical_total,
                f"critical survival failed on shared_contention {seed}",
            )
            self.assertEqual(shared_result.invalid_commits, 0)
            planner_shared.append(shared_result.net_utility)

            _actions, always_result = _run(
                AlwaysHoldThenVoiAgent(),
                "shared_contention",
                seed,
            )
            self.assertEqual(always_result.invalid_commits, 0)
            always_shared.append(always_result.net_utility)

        mean_planner_hold = sum(planner_hold) / len(planner_hold)
        mean_risk_hold = sum(risk_hold) / len(risk_hold)
        mean_planner_shared = (
            sum(planner_shared) / len(planner_shared)
        )
        mean_always_shared = (
            sum(always_shared) / len(always_shared)
        )

        self.assertGreater(
            mean_planner_hold,
            mean_risk_hold,
            "option planner must beat single-step risk filter",
        )
        self.assertGreater(
            mean_planner_shared,
            mean_always_shared,
            "option planner must beat blind always-hold baseline",
        )


if __name__ == "__main__":
    unittest.main()
