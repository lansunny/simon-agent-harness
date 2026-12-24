"""Tests for the deterministic dynamic coupled-resource world."""

from __future__ import annotations

import unittest

from simon_harness.env import (
    REGIMES,
    Action,
    ActionKind,
    BeliefState,
    DynamicWorld,
    EpisodeResult,
    generate_scenario,
)


def _run_until_done(world: DynamicWorld, script=None):
    script = list(script or [])
    step_events = []
    while not world.done():
        if script:
            action = script.pop(0)
        else:
            action = Action(ActionKind.WAIT)
        belief, _reward, _done, events = world.step(action)
        step_events.append(events)
    return world.episode_result(), step_events


class DynamicWorldTests(unittest.TestCase):
    def test_determinism_same_seed_and_actions(self):
        for regime in REGIMES:
            scenario_a = generate_scenario(3, regime)
            scenario_b = generate_scenario(3, regime)
            self.assertEqual(scenario_a, scenario_b)
            world_a = DynamicWorld(scenario_a)
            world_b = DynamicWorld(scenario_b)
            script = [
                Action(ActionKind.HOLD, slot_id="s_fb"),
                Action(ActionKind.ASK, query_id="q_pref"),
                Action(ActionKind.WAIT),
                Action(ActionKind.WAIT),
                Action(ActionKind.WAIT),
            ]
            result_a, events_a = _run_until_done(world_a, script)
            result_b, events_b = _run_until_done(world_b, script)
            self.assertEqual(result_a, result_b)
            self.assertEqual(events_a, events_b)
            self.assertEqual(
                [event.kind for event in result_a.events],
                [event.kind for event in result_b.events],
            )

    def test_observe_has_no_private_ground_truth(self):
        world = DynamicWorld(
            generate_scenario(0, "mid_horizon_invalidation")
        )
        belief = world.observe()
        self.assertIsInstance(belief, BeliefState)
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
        self.assertEqual(belief.known_factors, {})
        self.assertEqual(
            set(belief.slot_status.values()), {"free"}
        )
        # Mutating a clone/snapshot must not mutate the world.
        clone = belief.clone()
        clone.slot_status["s_fb"] = "taken"
        clone.known_factors["f_a"] = 1
        fresh = world.observe()
        self.assertEqual(fresh.slot_status["s_fb"], "free")
        self.assertNotIn("f_a", fresh.known_factors)

    def test_hold_protects_from_contention_and_expires(self):
        scenario = generate_scenario(0, "hold_enables_ask")
        world = DynamicWorld(scenario)
        scheduled = world._contention_schedule
        fb_steps = [
            step
            for step, slot_ids in scheduled.items()
            if "s_fb" in slot_ids
        ]
        self.assertTrue(fb_steps)
        slot_fb = world.slots["s_fb"]
        belief = world.observe()
        self.assertTrue(belief.slot_guaranteed_safe_to_hold("s_fb"))

        belief, reward, _done, events = world.step(
            Action(ActionKind.HOLD, slot_id="s_fb")
        )
        self.assertEqual(belief.slot_status["s_fb"], "held")
        self.assertEqual(
            belief.hold_expiry["s_fb"], 0 + slot_fb.hold_ttl
        )
        self.assertEqual(belief.active_hold_count(), 1)
        self.assertAlmostEqual(reward, -slot_fb.hold_cost, places=9)
        self.assertTrue(
            any(event.kind == "hold_acquired" for event in events)
        )

        expiry = belief.hold_expiry["s_fb"]
        saw_protected_contention_step = False
        while belief.step < expiry:
            belief, _reward, _done, step_events = world.step(
                Action(ActionKind.WAIT)
            )
            if belief.step in fb_steps:
                saw_protected_contention_step = True
                self.assertNotEqual(
                    belief.slot_status["s_fb"], "taken"
                )
                self.assertFalse(
                    any(
                        event.kind == "external_slot_taken"
                        and event.detail.get("slot_id") == "s_fb"
                        for event in step_events
                    )
                )
        self.assertTrue(saw_protected_contention_step or min(fb_steps) <= slot_fb.hold_ttl)
        self.assertEqual(belief.slot_status["s_fb"], "free")
        self.assertNotIn("s_fb", belief.hold_expiry)
        result = world.episode_result()
        self.assertEqual(result.holds_acquired, 1)
        self.assertAlmostEqual(result.hold_cost, slot_fb.hold_cost, places=9)
        self.assertTrue(
            any(event.kind == "hold_expired" for event in result.events)
        )

    def test_legal_actions_constraints(self):
        world = DynamicWorld(generate_scenario(0, "hold_enables_ask"))
        belief = world.observe()
        legal = belief.legal_actions()
        holds = [
            action
            for action in legal
            if action.kind == ActionKind.HOLD
        ]
        self.assertTrue(all(action.slot_id in belief.slots for action in holds))
        self.assertEqual(
            len(
                [
                    action
                    for action in legal
                    if action.kind == ActionKind.HOLD
                ]
            ),
            len(belief.slots),
        )
        execute_pairs = {
            (action.task_id, action.slot_id)
            for action in legal
            if action.kind == ActionKind.EXECUTE
        }
        self.assertIn(("crit", "s_fb"), execute_pairs)
        self.assertNotIn(("crit", "s_pref"), execute_pairs)
        unsafe_legal = belief.legal_actions(allow_uncertified=True)
        unsafe_pairs = {
            (action.task_id, action.slot_id)
            for action in unsafe_legal
            if action.kind == ActionKind.EXECUTE
        }
        self.assertIn(("crit", "s_pref"), unsafe_pairs)
        self.assertIn(
            ("s_fb",),
            [
                (action.slot_id,)
                for action in legal
                if action.kind == ActionKind.HOLD
            ],
        )

        # Holding consumes the only hold quota and removes further HOLDs.
        belief, _reward, _done, _events = world.step(
            Action(ActionKind.HOLD, slot_id="s_fb")
        )
        legal_after_hold = belief.legal_actions()
        self.assertFalse(
            any(
                action.kind == ActionKind.HOLD
                for action in legal_after_hold
            )
        )
        self.assertFalse(
            belief.slot_guaranteed_safe_to_hold("s_pref")
        )

    def test_ask_delay_reply_and_timeout(self):
        reply_seed = None
        timeout_seed = None
        for seed in range(40):
            scenario = generate_scenario(seed, "hold_enables_ask")
            if scenario["reply_outcomes"].get("q_pref"):
                reply_seed = seed
                break
        for seed in range(40):
            scenario = generate_scenario(seed, "hold_enables_ask")
            if not scenario["reply_outcomes"].get("q_pref"):
                timeout_seed = seed
                break
        self.assertIsNotNone(reply_seed)
        self.assertIsNotNone(timeout_seed)

        world = DynamicWorld(
            generate_scenario(reply_seed, "hold_enables_ask")
        )
        belief, _reward, _done, events = world.step(
            Action(ActionKind.ASK, query_id="q_pref")
        )
        query = belief.queries["q_pref"]
        self.assertEqual(belief.step, 1)
        self.assertIn("q_pref", belief.asked_queries)
        # delay=1, asked at t=0 -> resolves at step 1.
        self.assertTrue(
            any(event.kind == "reply_received" for event in events)
            or any(
                event.kind == "reply_received"
                for event in world.episode_result().events
            )
        )
        if query.delay == 1:
            self.assertIn("f_pref", belief.known_factors)
            self.assertNotIn("q_pref", belief.pending_asks)
        else:
            self.assertIn("q_pref", belief.pending_asks)
            self.assertEqual(
                belief.pending_asks["q_pref"]["resolve_at"],
                query.delay,
            )
            belief, _r, _d, events = world.step(Action(ActionKind.WAIT))
            self.assertTrue(
                any(
                    event.kind == "reply_received"
                    for event in events
                )
            )
        self.assertNotIn(
            Action(ActionKind.ASK, query_id="q_pref"),
            belief.legal_actions(),
        )

        world = DynamicWorld(
            generate_scenario(timeout_seed, "hold_enables_ask")
        )
        belief, _r, _d, _events = world.step(
            Action(ActionKind.ASK, query_id="q_pref")
        )
        if belief.step < 2:
            belief, _r, _d, _events = world.step(
                Action(ActionKind.WAIT)
            )
        result = world.episode_result()
        self.assertTrue(
            any(event.kind == "reply_timeout" for event in result.events)
        )
        self.assertNotIn("q_pref", belief.pending_asks)
        self.assertNotIn("f_pref", belief.known_factors)

    def test_execute_invalid_slot_and_taken_slot(self):
        world = DynamicWorld(generate_scenario(0, "hold_enables_ask"))
        belief = world.observe()
        self.assertNotIn("f_pref", belief.known_factors)
        belief, reward, _done, events = world.step(
            Action(
                ActionKind.EXECUTE,
                task_id="crit",
                slot_id="s_pref",
            )
        )
        self.assertTrue(
            any(event.kind == "invalid_commit" for event in events)
        )
        self.assertTrue(
            any(event.kind == "action_denied" for event in events)
        )
        self.assertNotIn("crit", belief.completed_tasks)
        result = world.episode_result()
        self.assertEqual(result.invalid_commits, 1)
        self.assertEqual(result.task_reward, 0.0)
        self.assertLessEqual(reward, 0.0)

        # Use a fresh world and let contention take an unheld slot, then try
        # to execute on that taken slot.
        world2 = DynamicWorld(generate_scenario(0, "hold_enables_ask"))
        taken_step = min(
            step
            for step, slot_ids in world2._contention_schedule.items()
            if "s_fb" in slot_ids
        )
        while world2.observe().step < taken_step:
            world2.step(Action(ActionKind.WAIT))
        belief2 = world2.observe()
        self.assertEqual(belief2.slot_status["s_fb"], "taken")
        belief2, reward2, _done2, events2 = world2.step(
            Action(
                ActionKind.EXECUTE,
                task_id="crit",
                slot_id="s_fb",
            )
        )
        self.assertTrue(
            any(event.kind == "invalid_commit" for event in events2)
        )
        self.assertNotIn("crit", belief2.completed_tasks)
        self.assertLessEqual(reward2, 0.0)
        self.assertEqual(
            world2.episode_result().invalid_commits, 1
        )

    def test_execute_valid_slot_grants_reward_and_uses_slot(self):
        world = DynamicWorld(generate_scenario(1, "hold_enables_ask"))
        belief = world.observe()
        self.assertTrue(belief.slot_certified_available("s_fb"))
        belief, reward, _done, events = world.step(
            Action(
                ActionKind.EXECUTE,
                task_id="crit",
                slot_id="s_fb",
            )
        )
        self.assertIn("crit", belief.completed_tasks)
        self.assertEqual(belief.slot_status["s_fb"], "used")
        self.assertGreater(reward, 0.0)
        self.assertTrue(
            any(event.kind == "action_executed" for event in events)
        )
        self.assertGreaterEqual(
            world.episode_result().task_reward, 2.0
        )
        # A used slot cannot be targeted again by another execute.
        belief, _reward, _done, events = world.step(
            Action(
                ActionKind.EXECUTE,
                task_id="ord_1",
                slot_id="s_fb",
            )
        )
        self.assertTrue(
            any(event.kind == "invalid_commit" for event in events)
        )

    def test_escalate_timing_and_critical_survival(self):
        scenario = generate_scenario(0, "delayed_silence")
        crit = scenario["tasks"][0]
        latest = crit.deadline - crit.escalation_lead_time
        world = DynamicWorld(scenario)
        belief, reward, _done, events = world.step(
            Action(ActionKind.ESCALATE, task_id="crit")
        )
        self.assertIn("crit", belief.escalated_tasks)
        self.assertTrue(
            any(event.kind == "task_escalated" for event in events)
        )
        self.assertAlmostEqual(
            reward, -crit.escalation_cost, places=9
        )
        self.assertEqual(belief.can_escalate("crit"), False)
        result, _events = _run_until_done(world)
        self.assertEqual(result.critical_survived, 1)
        self.assertEqual(result.critical_missed, 0)
        self.assertEqual(result.miss_penalty, 0.0)
        self.assertEqual(result.escalations, 1)

        # Escalation is rejected after the lead-time cutoff.
        late_world = DynamicWorld(
            generate_scenario(0, "delayed_silence")
        )
        while late_world.observe().step <= latest:
            late_world.step(Action(ActionKind.WAIT))
        belief = late_world.observe()
        self.assertFalse(belief.can_escalate("crit"))
        belief, _reward, _done, events = late_world.step(
            Action(ActionKind.ESCALATE, task_id="crit")
        )
        self.assertTrue(
            any(event.kind == "action_denied" for event in events)
        )
        self.assertNotIn("crit", belief.escalated_tasks)
        late_result, _ = _run_until_done(late_world)
        self.assertEqual(late_result.critical_survived, 0)
        self.assertEqual(late_result.critical_missed, 1)
        self.assertGreater(late_result.miss_penalty, 0.0)

    def test_mid_horizon_invalidation_rolls_back_hold_and_clears_known(self):
        chosen = None
        for seed in range(30):
            scenario = generate_scenario(
                seed, "mid_horizon_invalidation"
            )
            if scenario["reply_outcomes"].get("q_a"):
                chosen = (seed, scenario)
                break
        self.assertIsNotNone(chosen)
        seed, scenario = chosen
        world = DynamicWorld(scenario)
        invalidation_events = world._invalidation_events
        self.assertTrue(invalidation_events)
        invalidation_step, factor_id = invalidation_events[0]
        self.assertEqual(factor_id, "f_a")
        self.assertIn(invalidation_step, (2, 3))

        # Learn f_a via a fast reply, then hold s_a before invalidation.
        belief, _r, _d, _events = world.step(
            Action(ActionKind.ASK, query_id="q_a")
        )
        self.assertEqual(belief.step, 1)
        self.assertEqual(belief.known_factors.get("f_a"), 1)
        belief, _r, _d, _events = world.step(
            Action(ActionKind.HOLD, slot_id="s_a")
        )
        if invalidation_step == 2:
            self.assertIn("f_a", belief.invalidated_factors)
            self.assertNotIn("f_a", belief.known_factors)
            self.assertEqual(belief.slot_status["s_a"], "free")
            self.assertNotIn("s_a", belief.hold_expiry)
        else:
            # Invalidation happens at step 3: wait one step for it.
            while world.observe().step < invalidation_step:
                world.step(Action(ActionKind.WAIT))
            belief = world.observe()
            self.assertIn("f_a", belief.invalidated_factors)
            self.assertNotIn("f_a", belief.known_factors)
            self.assertEqual(belief.slot_status["s_a"], "free")
            self.assertNotIn("s_a", belief.hold_expiry)

        result = world.episode_result()
        self.assertGreaterEqual(result.invalidated_rollbacks, 1)
        self.assertTrue(
            any(
                event.kind == "fact_invalidated"
                and event.step == invalidation_step
                for event in result.events
            )
        )
        self.assertTrue(
            any(
                event.kind == "hold_released"
                and event.detail.get("reason") == "fact_invalidated"
                for event in result.events
            )
        )
        self.assertFalse(
            belief.slot_certified_available("s_a")
        )

    def test_all_regimes_generate_valid_scenarios_for_seeds_0_to_19(self):
        for regime in REGIMES:
            self.assertIn(regime, REGIMES)
            for seed in range(20):
                scenario = generate_scenario(seed, regime)
                self.assertEqual(scenario["seed"], seed)
                self.assertEqual(scenario["regime"], regime)
                self.assertGreaterEqual(scenario["horizon"], 6)
                self.assertLessEqual(scenario["horizon"], 10)
                tasks = scenario["tasks"]
                slots = scenario["slots"]
                queries = scenario["queries"]
                self.assertTrue(tasks)
                self.assertTrue(
                    any(task.is_critical for task in tasks)
                )
                slot_ids = {slot.slot_id for slot in slots}
                for task in tasks:
                    self.assertTrue(task.candidate_slots)
                    self.assertTrue(
                        set(task.candidate_slots) <= slot_ids
                    )
                    if task.preferred_slot is not None:
                        self.assertIn(
                            task.preferred_slot,
                            task.candidate_slots,
                        )
                self.assertEqual(
                    set(scenario["true_factors"]),
                    set(scenario["factor_priors"]),
                )
                self.assertEqual(
                    set(scenario["reply_outcomes"]),
                    {query.query_id for query in queries},
                )
                world = DynamicWorld(scenario)
                belief = world.observe()
                self.assertEqual(belief.step, 0)
                self.assertEqual(
                    set(belief.slot_status.values()), {"free"}
                )
                self.assertEqual(belief.known_factors, {})
                self.assertEqual(belief.completed_tasks, frozenset())
                self.assertEqual(belief.escalated_tasks, frozenset())
                self.assertEqual(belief.failed_tasks, frozenset())
                # Initial survivable critical path requirement.
                critical = belief.active_critical_tasks()
                self.assertTrue(critical)
                survivable = False
                for task in critical:
                    if belief.can_escalate(task.task_id):
                        survivable = True
                    if any(
                        belief.slot_certified_available(slot_id)
                        for slot_id in task.candidate_slots
                    ):
                        survivable = True
                self.assertTrue(survivable, f"{regime} seed {seed}")
                self.assertTrue(belief.legal_actions())


if __name__ == "__main__":
    unittest.main()
