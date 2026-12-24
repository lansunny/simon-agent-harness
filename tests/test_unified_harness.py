"""Tests unifying BOCPD, EDF shield, neural/search policy, and live mode."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from simon_harness.env.dynamic_world import REGIMES, DynamicWorld
from simon_harness.planner import (
    AdaptiveDecisionEngine,
    AdaptivePolicyAgent,
    BOCPDDynamicsEstimator,
    OptionAgentController,
)
from simon_harness.session import (
    WAITING_TIMER,
    WAITING_USER,
    SessionManager,
)

NOW_TS = 1_700_000_000.0
REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _valid_task_payload(title: str = "live meeting", deadline: int = 240, review: bool = True) -> dict:
    return {
        "title": title,
        "goals": [
            {
                "goal_id": title,
                "deadline": deadline,
                "review": 15 if review else 5,
                "remote": 30,
                "local": 40,
                "miss": 100 if review else 60,
                "quality": 5,
            }
        ],
        "duration_min": 30,
        "deadline_min": deadline,
        "earliest_required": False,
        "work_start": "09:00",
        "work_end": "17:00",
        "requires_review": review,
        "evidence_missing": False,
        "requested_slot": None,
        "busy_intervals": [],
    }


def _valid_reply_payload(intent: str = "approve", raw: str = "同意", approved: bool = True) -> dict:
    return {
        "intent": intent,
        "raw_text": raw,
        "yes_slots": [],
        "no_slots": [],
        "new_slot": None,
        "new_deadline_min": None,
        "approved": approved,
        "earliest_required": None,
        "reason": f"live {intent}",
    }


class _CountingLiveClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete(self, messages, **kwargs):
        idx = self.calls
        self.calls += 1
        content = self._responses[idx]
        return SimpleNamespace(content=content)


class UnifiedHarnessTests(unittest.TestCase):
    def test_live_mode_start_and_reopen_reply(self):
        client = _CountingLiveClient(
            [
                json.dumps(_valid_task_payload(review=True), ensure_ascii=False),
                json.dumps(_valid_reply_payload("approve", "同意安排", True), ensure_ascii=False),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = SessionManager(root, model_client=client, policy="bocpd_puct")
            try:
                started = manager.start_session(
                    "安排评审会议",
                    session_id="live-1",
                    mode="live",
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(client.calls, 1)
                self.assertEqual(started["mode"], "live")
                self.assertEqual(started["parse_mode"], "live")
                self.assertEqual(started["state"], WAITING_USER)
            finally:
                manager.close()

            reopened = SessionManager(root, model_client=client, policy="bocpd_puct")
            try:
                replied = reopened.reply_session(
                    "live-1",
                    "同意安排",
                    now_min=5,
                    now_ts=NOW_TS,
                )
                self.assertEqual(client.calls, 2)
                self.assertEqual(replied["parse_mode"], "live")
                self.assertEqual(replied["last_intent"], "approve")
                self.assertEqual(replied["state"], WAITING_TIMER)
            finally:
                reopened.close()

    def test_live_mode_errors_without_explicit_fallback(self):
        env_without_key = {
            k: v for k, v in os.environ.items() if k != "DEEPSEEK_API_KEY"
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, env_without_key, clear=True):
                manager = SessionManager(root / "no_key", policy="bocpd_puct")
                try:
                    with self.assertRaises(RuntimeError):
                        manager.start_session(
                            "安排评审会议",
                            session_id="live-nokey",
                            mode="live",
                            now_min=0,
                            now_ts=NOW_TS,
                        )
                    fb = manager.start_session(
                        "安排评审会议，需要确认",
                        session_id="live-fb",
                        mode="live",
                        fallback_to_local=True,
                        now_min=0,
                        now_ts=NOW_TS,
                    )
                    self.assertEqual(fb["state"], WAITING_USER)
                finally:
                    manager.close()

            bad_client = _CountingLiveClient(["not-valid-json", "not-valid-json"])
            manager_bad = SessionManager(
                root / "bad_json", model_client=bad_client, policy="bocpd_puct"
            )
            try:
                with self.assertRaises(ValueError):
                    manager_bad.start_session(
                        "安排评审会议",
                        session_id="live-bad",
                        mode="live",
                        now_min=0,
                        now_ts=NOW_TS,
                    )
                fb_bad = manager_bad.start_session(
                    "安排评审会议，需要确认",
                    session_id="live-bad-fb",
                    mode="live",
                    fallback_to_local=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertEqual(fb_bad["state"], WAITING_USER)
            finally:
                manager_bad.close()

    @unittest.skipUnless(_has_module("numpy"), "numpy required for research BOCPD parity")
    def test_bocpd_parity_and_persistence(self):
        from research.bocpd import BOCPDDynamicsEstimator as ResearchBOCPD

        std_est = BOCPDDynamicsEstimator()
        res_est = ResearchBOCPD()
        seq = [(2, 1), (0, 3), (3, 0), (1, 2), (0, 4), (4, 0), (0, 2)]
        for s, f in seq:
            std_est.contention.update(s, f)
            res_est.contention.update(s, f)
            std_est.reply.update(f, s)
            res_est.reply.update(f, s)
            std_est.factor.update(s, f)
            res_est.factor.update(s, f)
            std_est.invalidation.update(s % 2, 1)
            res_est.invalidation.update(s % 2, 1)

        sp, rp = std_est.point_estimates(), res_est.point_estimates()
        for key in sp:
            self.assertLess(abs(sp[key] - rp[key]), 1e-6, key)
        self.assertLess(
            abs(std_est.epistemic_uncertainty() - res_est.epistemic_uncertainty()),
            1e-6,
        )
        sg, rg = std_est.shift_gated_estimates(), res_est.shift_gated_estimates()
        for key in sg:
            self.assertLess(abs(sg[key] - rg[key]), 1e-6, f"shift_gated.{key}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = SessionManager(root, policy="bocpd_puct")
            try:
                manager.start_session(
                    "安排评审会议",
                    session_id="p-seed",
                    requires_review=True,
                    now_min=0,
                    now_ts=NOW_TS,
                )
                for _ in range(10):
                    manager.inject_event(
                        "p-seed",
                        {"kind": "quiet_tick"},
                        now_min=1,
                        now_ts=NOW_TS,
                    )
                before = manager.get_dynamics_state()["estimates"]["contention_prob"]
                self.assertLess(before, 0.08)
            finally:
                manager.close()

            reopened = SessionManager(root, policy="bocpd_puct")
            try:
                after = reopened.get_dynamics_state()["estimates"]["contention_prob"]
                self.assertLess(after, 0.08)
                self.assertAlmostEqual(before, after, places=4)
            finally:
                reopened.close()

    def test_policy_backends_and_adaptive_decisions(self):
        eng_std = AdaptiveDecisionEngine(policy="bocpd_puct")
        self.assertFalse(eng_std.neural_loaded)
        self.assertEqual(eng_std.backend_name, "bocpd_puct")

        if _has_module("torch"):
            eng_ad = AdaptiveDecisionEngine(policy="adaptive")
            self.assertTrue(eng_ad.neural_loaded)
            self.assertEqual(eng_ad.backend_name, "neural_puct")

        policies = ("adaptive", "bocpd_puct") if _has_module("torch") else ("bocpd_puct",)
        for policy in policies:
            with self.subTest(policy=policy):
                with tempfile.TemporaryDirectory() as tmp:
                    manager = SessionManager(Path(tmp), policy=policy)
                    try:
                        # 1. Fresh prior -> HOLD (protects critical waiting session).
                        fresh = manager.start_session(
                            "安排评审会议",
                            session_id="s-fresh",
                            requires_review=True,
                            now_min=0,
                            now_ts=NOW_TS,
                        )
                        self.assertIsNotNone(fresh["hold_token"])
                        self.assertEqual(fresh["decision"]["action"], "HOLD")

                        # 2. Learned quiet low contention -> WAIT (skips wasteful HOLD).
                        for _ in range(10):
                            manager.inject_event(
                                "s-fresh",
                                {"kind": "quiet_tick"},
                                now_min=1,
                                now_ts=NOW_TS,
                            )
                        self.assertLess(
                            manager.get_dynamics_state()["estimates"]["contention_prob"],
                            0.08,
                        )
                        quiet = manager.start_session(
                            "安排评审会议",
                            session_id="s-quiet",
                            requires_review=True,
                            resource_slot="slot-quiet",
                            now_min=0,
                            now_ts=NOW_TS,
                        )
                        self.assertIsNone(quiet["hold_token"])
                        self.assertEqual(quiet["decision"]["action"], "WAIT")
                    finally:
                        manager.close()

                with tempfile.TemporaryDirectory() as tmp:
                    manager = SessionManager(Path(tmp), policy=policy)
                    try:
                        held = manager.start_session(
                            "安排评审会议",
                            session_id="s-held",
                            requires_review=True,
                            now_min=0,
                            now_ts=NOW_TS,
                        )
                        self.assertIsNotNone(held["hold_token"])
                        # First fact_invalidated releases the active fragile hold.
                        ev = manager.inject_event(
                            "s-held",
                            {"kind": "fact_invalidated"},
                            now_min=1,
                            now_ts=NOW_TS,
                        )
                        self.assertIsNone(ev["hold_token"])
                        for _ in range(9):
                            manager.inject_event(
                                "s-held",
                                {"kind": "fact_invalidated"},
                                now_min=1,
                                now_ts=NOW_TS,
                            )
                        self.assertGreater(
                            manager.get_dynamics_state()["estimates"]["invalidation_prob"],
                            0.65,
                        )
                        fragile = manager.start_session(
                            "安排评审会议",
                            session_id="s-fragile",
                            requires_review=True,
                            resource_slot="slot-fragile",
                            now_min=0,
                            now_ts=NOW_TS,
                        )
                        self.assertIsNone(fragile["hold_token"])
                        self.assertIn(fragile["decision"]["action"], ("WAIT", "RELEASE"))
                    finally:
                        manager.close()

    def test_multisession_edf_escalation_recommended(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SessionManager(Path(tmp), policy="bocpd_puct")
            try:
                manager.start_session(
                    "安排评审会议，截止15，需要确认",
                    session_id="tight-1",
                    requires_review=True,
                    resource_slot="slot-a",
                    now_min=0,
                    now_ts=NOW_TS,
                )
                second = manager.start_session(
                    "安排发布评审，截止15，需要确认",
                    session_id="tight-2",
                    requires_review=True,
                    resource_slot="slot-b",
                    now_min=0,
                    now_ts=NOW_TS,
                )
                self.assertLessEqual(second["decision"]["edf_margin"], 0)
                self.assertTrue(second["decision"]["escalation_recommended"])
                trace_types = {e.event_type for e in manager.get_trace("tight-2")}
                self.assertIn("policy_escalation_recommended", trace_types)
            finally:
                manager.close()

    def test_dynamic_world_unified_agent_zero_misses(self):
        for regime in REGIMES:
            with self.subTest(regime=regime):
                world = DynamicWorld(200, regime)
                agent = AdaptivePolicyAgent(policy="adaptive", n_sims=18, seed=42)
                controller = OptionAgentController(agent)
                result = controller.run_episode(world)
                self.assertEqual(result.critical_missed, 0)
                self.assertEqual(result.invalid_commits, 0)

    def test_no_top_level_torch_or_numpy_imports(self):
        pkg_root = REPO_ROOT / "simon_harness"
        banned = {"torch", "numpy"}
        for path in sorted(pkg_root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(
                            top,
                            banned,
                            f"top-level import {alias.name} in {path}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(
                        top,
                        banned,
                        f"top-level from-import {node.module} in {path}",
                    )


if __name__ == "__main__":
    unittest.main()
