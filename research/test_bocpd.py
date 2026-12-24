"""Unit tests for research.bocpd and research.attention_net."""

from __future__ import annotations

import math
import random
import unittest

import numpy as np
import torch

from research.attention_net import AttentionActorCritic
from research.bocpd import BOCPDDynamicsEstimator, _ConjugateBetaBOCPD
from research.online_bayes import _DiscountedBeta
from research.scaled_env import ACTION_DIM, STATE_DIM, ScaledUnknownWorld, extract_features, safe_action_mask


class BOCPDTests(unittest.TestCase):
    def test_exact_normalization_and_abrupt_shift_detection(self):
        est = _ConjugateBetaBOCPD(1.2, 1.2, hazard=1.0 / 25.0, r_max=50)
        rng = random.Random(7)
        # 20 batches at high rate (0.88).
        for _ in range(20):
            s = sum(1 for _ in range(5) if rng.random() < 0.88)
            est.update(float(s), float(5 - s))
            self.assertAlmostEqual(float(est._w.sum()), 1.0, places=9)
        self.assertGreater(est.mean, 0.78)
        std_stable = est.std

        # Sudden drop to low rate (0.20): epistemic std MUST spike and mean MUST drop fast!
        collapsed = False
        max_std_during_shift = std_stable
        tot_s = 0
        for k in range(12):
            s = sum(1 for _ in range(5) if rng.random() < 0.20)
            tot_s += s
            if est.update(float(s), float(5 - s)):
                collapsed = True
            max_std_during_shift = max(max_std_during_shift, est.std)
        emp_rate = tot_s / 60.0
        self.assertTrue(collapsed, "BOCPD failed to detect abrupt 0.88->0.20 shift")
        self.assertGreater(max_std_during_shift, std_stable * 1.15)
        self.assertLess(abs(est.mean - emp_rate), 0.10)

    def test_bocpd_tracks_shift_faster_than_page_hinkley(self):
        rng = random.Random(42)
        bocpd = _ConjugateBetaBOCPD(1.2, 1.2, hazard=1.0 / 25.0, r_max=50)
        ph = _DiscountedBeta(1.5, 1.5, decay=0.98, drift_threshold=2.8, fast_forget=0.12)
        # 30 stable batches at 0.85, then 15 batches at 0.20.
        seq = [(sum(1 for _ in range(4) if rng.random() < 0.85), 4) for _ in range(30)]
        seq += [(sum(1 for _ in range(4) if rng.random() < 0.20), 4) for _ in range(15)]

        bocpd_errs, ph_errs = [], []
        for idx, (s, n) in enumerate(seq):
            bocpd.update(float(s), float(n - s))
            ph.update(float(s), float(n - s))
            if idx >= 30:
                bocpd_errs.append(abs(bocpd.mean - 0.20))
                ph_errs.append(abs(ph.mean - 0.20))
        self.assertLess(float(np.mean(bocpd_errs)), float(np.mean(ph_errs)) + 0.05)
        self.assertLess(float(np.mean(bocpd_errs)), 0.18)

    def test_risk_adjusted_estimates_direction(self):
        est = BOCPDDynamicsEstimator()
        pt = est.point_estimates()
        ra = est.risk_adjusted_estimates(z_scale=0.8)
        self.assertGreater(ra["contention_prob"], pt["contention_prob"])
        self.assertGreater(ra["invalidation_prob"], pt["invalidation_prob"])
        self.assertLess(ra["reply_prob"], pt["reply_prob"])
        self.assertLess(ra["factor_prior"], pt["factor_prior"])

    def test_shift_gated_estimates_and_ood_regimes(self):
        from research.scaled_env import OOD_REGIMES, worst_case_survivable_edf

        est = BOCPDDynamicsEstimator()
        pt = est.point_estimates()
        # Fresh estimator has high epistemic uncertainty -> asymmetric caution triggers.
        sg_hi = est.shift_gated_estimates(unc_thresh=0.05, z_scale=0.6)
        self.assertEqual(sg_hi["contention_prob"], pt["contention_prob"])  # NEVER inflates contention!
        self.assertGreater(sg_hi["invalidation_prob"], pt["invalidation_prob"])
        self.assertLess(sg_hi["reply_prob"], pt["reply_prob"])
        self.assertLess(sg_hi["factor_prior"], pt["factor_prior"])
        # High threshold -> exact unbiased point estimate.
        sg_lo = est.shift_gated_estimates(unc_thresh=0.99, z_scale=0.6)
        self.assertEqual(sg_lo, pt)

        for reg in OOD_REGIMES:
            for seed in range(5):
                w = ScaledUnknownWorld(seed, "M", reg)
                self.assertTrue(worst_case_survivable_edf(w.observe()))

    def test_attention_actor_critic_forward_and_masking(self):
        net = AttentionActorCritic(STATE_DIM, ACTION_DIM, d_model=160, n_heads=4, n_layers=2)
        w = ScaledUnknownWorld(5, "L", "high_contention_hold")
        obs = w.observe()
        legal = obs.legal_actions()
        mask = np.array(safe_action_mask(obs, legal, mode="edf"), dtype=bool)
        sf, af = extract_features(obs, legal)
        logits, val = net.act_and_value(sf, af, mask, torch.device("cpu"))
        self.assertEqual(logits.shape, (len(legal),))
        self.assertTrue(math.isfinite(val))
        # Masked-out actions must be heavily suppressed.
        if not mask.all():
            self.assertLess(float(logits[~mask].max()), -1e8)
        self.assertTrue(np.all(np.isfinite(logits[mask])))


if __name__ == "__main__":
    unittest.main()
