"""Unit tests for research.scaled_env (Iteration 2 EDF shield + economics)."""

from __future__ import annotations

import random
import unittest

from research.scaled_env import (
    ACTION_DIM,
    REGIMES,
    SCALES,
    STATE_DIM,
    Action,
    ActionKind,
    BeliefObs,
    QuerySpec,
    ScaledUnknownWorld,
    SlotSpec,
    TaskSpec,
    extract_features,
    safe_action_mask,
    worst_case_survivable_edf,
    worst_case_survivable_naive1step,
)


class ScaledEnvTests(unittest.TestCase):
    def test_obs_has_no_hidden_regime_fields(self):
        world = ScaledUnknownWorld(42, "M", "high_invalidation_shift")
        obs = world.observe()
        self.assertIsInstance(obs, BeliefObs)
        for forbidden in (
            "regime",
            "contention_prob",
            "reply_prob",
            "factor_prior",
            "invalidation_prob",
            "_params",
            "_true_factors",
        ):
            self.assertFalse(hasattr(obs, forbidden), f"leaked field: {forbidden}")

    def test_edf_shield_catches_simultaneous_deadline_bottleneck(self):
        # Two critical tasks BOTH at esc_slack == 0 at step 5:
        # naive 1-step check falsely passes; EDF unit-capacity check catches it!
        obs = BeliefObs(
            step=5,
            horizon=10,
            scale_tag="S",
            tasks={
                "c0": TaskSpec("c0", True, 6, 3.2, 7.0, 2.0, 1, ("s0",), None, 0.0),
                "c1": TaskSpec("c1", True, 6, 3.2, 7.0, 2.0, 1, ("s0",), None, 0.0),
            },
            slots={"s0": SlotSpec("s0", 0.2, 3, None)},
            queries={},
            completed_tasks=frozenset(),
            escalated_tasks=frozenset(),
            failed_tasks=frozenset(),
            slot_status={"s0": "taken"},
            hold_expiry={},
            max_holds=2,
            max_pending_asks=2,
            known_factors={},
            pending_asks={},
            asked_queries=frozenset(),
            invalidated_factors=frozenset(),
        )
        self.assertTrue(worst_case_survivable_naive1step(obs))
        self.assertFalse(worst_case_survivable_edf(obs))

    def test_initial_state_is_edf_survivable_across_scales_and_regimes(self):
        for scale in SCALES:
            for regime in REGIMES:
                for seed in range(25):
                    w = ScaledUnknownWorld(seed, scale, regime)
                    obs = w.observe()
                    self.assertTrue(
                        worst_case_survivable_edf(obs),
                        f"initial state EDF-unsafe: scale={scale} regime={regime} seed={seed}",
                    )
                    legal = obs.legal_actions()
                    mask = safe_action_mask(obs, legal, mode="edf")
                    self.assertTrue(any(mask))

    def test_random_policy_with_edf_shield_has_zero_critical_misses(self):
        # 120-episode stress test across all scales S/M/L and all 4 regimes.
        rng = random.Random(2026)
        misses = 0
        total_eps = 0
        for scale in SCALES:
            for regime in REGIMES:
                for seed in range(10):
                    w = ScaledUnknownWorld(500 + seed, scale, regime)
                    obs = w.reset()
                    while not w.done():
                        legal = obs.legal_actions()
                        mask = safe_action_mask(obs, legal, mode="edf")
                        safe = [a for a, ok in zip(legal, mask) if ok]
                        action = rng.choice(safe)
                        obs, _, _, _ = w.step(action)
                    s = w.summary()
                    misses += s.critical_missed
                    total_eps += 1
        self.assertEqual(total_eps, 120)
        self.assertEqual(misses, 0, f"EDF shield allowed {misses} critical misses!")

    def test_sample_belief_step_models_contention_and_invalidation(self):
        from research.scaled_env import sample_belief_step

        w = ScaledUnknownWorld(13, "M", "high_contention_hold")
        obs = w.observe()
        rng = random.Random(99)
        # High contention should take multiple unheld free slots in 1 step.
        nxt_c, _r, _d = sample_belief_step(
            obs,
            Action(ActionKind.WAIT),
            contention_prob=0.8,
            reply_prob=0.5,
            factor_prior=0.5,
            invalidation_prob=0.0,
            rng=rng,
        )
        taken = sum(1 for v in nxt_c.slot_status.values() if v == "taken")
        self.assertGreaterEqual(taken, 3)

        # High invalidation at step 2+ should invalidate at least one factor & roll back hold.
        factored = [sid for sid, s in obs.slots.items() if s.factor_id is not None]
        obs2 = obs.clone()
        obs2.step = 2
        obs2.slot_status[factored[0]] = "held"
        obs2.hold_expiry[factored[0]] = 7
        seen_inv = False
        for k in range(30):
            nxt_i, _, _ = sample_belief_step(
                obs2,
                Action(ActionKind.WAIT),
                contention_prob=0.0,
                reply_prob=0.5,
                factor_prior=0.5,
                invalidation_prob=0.9,
                rng=random.Random(k),
            )
            if nxt_i.invalidated_factors:
                seen_inv = True
                break
        self.assertTrue(seen_inv)

    def test_crn_determinism_and_feature_shapes(self):
        for scale in ("S", "M", "L"):
            w1 = ScaledUnknownWorld(77, scale, "high_contention_hold")
            w2 = ScaledUnknownWorld(77, scale, "high_contention_hold")
            obs = w1.observe()
            legal = obs.legal_actions()
            sf, af = extract_features(obs, legal)
            self.assertEqual(sf.shape, (STATE_DIM,))
            self.assertEqual(af.shape, (len(legal), ACTION_DIM))
            while not w1.done():
                l1 = w1.observe().legal_actions()
                l2 = w2.observe().legal_actions()
                self.assertEqual(l1, l2)
                _, r1, d1, e1 = w1.step(l1[0])
                _, r2, d2, e2 = w2.step(l2[0])
                self.assertEqual((r1, d1, e1), (r2, d2, e2))
            self.assertEqual(w1.summary(), w2.summary())


if __name__ == "__main__":
    unittest.main()
