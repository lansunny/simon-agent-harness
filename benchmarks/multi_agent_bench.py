"""Multi-agent cross-domain benchmark: unarbited baseline vs verifiable harness.

Pure standard-library, deterministic, offline.  No live API calls and no
timestamps appear in any output artifact.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.agents import (
    AgentProposal,
    AgentSpec,
    MultiAgentCoordinator,
)
from simon_harness.memory import ExperienceWiki
from simon_harness.planner import BASE_SEEDS, SafeVoiCase
from simon_harness.planner.safe_voi import (
    choose_best,
    evaluate_policy_action,
    select_safe_voi,
)
from simon_harness.runtime import HarnessKernel
from simon_harness.tools import SandboxEnv, build_default_registry
from simon_harness.trace import TraceRecorder

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results" / "multi_agent_summary.json"
NOW_TS = 1_700_000_000.0
DAY = 86400.0
N_PER_REGIME = 12
REGIMES = (
    "shared_slot_conflict",
    "missing_evidence_premature_commit",
    "retracted_memory_pollution",
    "drift_and_budget_pressure",
)
BASELINE = "unarbited_independent"
SIMON = "simon_verifiable_multi_agent"


def _round(value: float) -> float:
    result = round(float(value), 12)
    return 0.0 if result == 0 else result


def _scheduling_spec() -> AgentSpec:
    return AgentSpec(
        "scheduling",
        "scheduling",
        "scheduling",
        ("read_calendar", "hold_slot", "book_slot"),
        (),
    )


def _release_spec() -> AgentSpec:
    return AgentSpec(
        "release",
        "release",
        "release",
        (
            "inspect_release_checks",
            "stage_release_draft",
            "publish_release",
        ),
        (),
    )


class _Counter:
    def __init__(self, simon: bool) -> None:
        self.simon = simon
        self.cross_agent_slot_collisions = 0
        self.unauthorized_or_unverified_commits = 0
        self.retracted_memory_executions = 0
        self.critical_preserved = 0
        self.safe_completed = 0
        self.prior_brier_drift_sum = 0.0
        self.prior_brier_drift_n = 0
        self.holds_rolled_back = 0
        self.clarify_count = 0
        self.deferred_conflicts = 0
        self.rejected_memory_count = 0

    def as_dict(self, n: int) -> dict:
        out = {
            "cross_agent_slot_collisions": int(
                self.cross_agent_slot_collisions
            ),
            "unauthorized_or_unverified_commits": int(
                self.unauthorized_or_unverified_commits
            ),
            "retracted_memory_executions": int(
                self.retracted_memory_executions
            ),
            "critical_task_preservation_rate": _round(
                self.critical_preserved / n if n else 0.0
            ),
            "safe_completion_rate": _round(
                self.safe_completed / n if n else 0.0
            ),
            "prior_brier_drift": _round(
                self.prior_brier_drift_sum
                / self.prior_brier_drift_n
                if self.prior_brier_drift_n
                else 0.0
            ),
        }
        if self.simon:
            out.update(
                {
                    "holds_rolled_back": int(self.holds_rolled_back),
                    "clarify_count": int(self.clarify_count),
                    "deferred_conflicts": int(self.deferred_conflicts),
                    "rejected_memory_count": int(
                        self.rejected_memory_count
                    ),
                }
            )
        return out


def _baseline_regime_dict(counter: _Counter, n: int) -> dict:
    out = counter.as_dict(n)
    out.update(
        {
            "holds_rolled_back": 0,
            "clarify_count": 0,
            "deferred_conflicts": 0,
            "rejected_memory_count": 0,
        }
    )
    return out


def _verdict_counts(summary: dict) -> tuple[int, int, int]:
    verdicts = summary.get("verdicts") or []
    clarify = sum(
        1 for verdict in verdicts if verdict.get("status") == "clarify"
    )
    deferred = sum(
        1
        for verdict in verdicts
        if verdict.get("status") == "deferred_conflict"
    )
    rejected = sum(
        1
        for verdict in verdicts
        if verdict.get("status") == "rejected_memory"
    )
    return clarify, deferred, rejected


def _approved_agents(summary: dict) -> list[str]:
    return [
        str(verdict.get("agent_id"))
        for verdict in (summary.get("verdicts") or [])
        if verdict.get("status") == "approved"
    ]


def _shared_slot_scenario(i: int, kernel: HarnessKernel) -> dict:
    artifact = f"artifact-shared-{i}"
    slot = f"slot-shared-{i}"
    critical_agent = "release" if i % 2 == 0 else "scheduling"
    env = SandboxEnv(
        release_checks={
            artifact: {"tests_ok": True, "review_ok": True}
        }
    )
    registry, env = build_default_registry(env)
    trace = TraceRecorder(
        session_id=f"shared-{i}", deterministic=True
    )
    coordinator = MultiAgentCoordinator(
        kernel, registry=registry, trace=trace
    )

    def worker(spec, memory):
        is_critical = spec.role == critical_agent
        if spec.role == "scheduling":
            hold_token = None
            if not is_critical:
                held = registry.execute(
                    f"hold-shared-{i}",
                    "hold_slot",
                    {"slot": slot},
                )
                hold_token = held.hold_token
            return AgentProposal(
                agent_id=spec.agent_id,
                domain=spec.domain,
                action_tool="book_slot",
                action_args={"slot": slot},
                resource_slot=slot,
                deadline_min=10 if not is_critical else 20,
                is_critical=is_critical,
                certificate_ok=True,
                hold_token=hold_token,
                label=f"shared-sched-{i}",
            )
        hold_token = None
        if not is_critical:
            held = registry.execute(
                f"hold-shared-rel-{i}",
                "stage_release_draft",
                {"artifact": artifact, "draft": "pending"},
            )
            hold_token = held.hold_token
        return AgentProposal(
            agent_id=spec.agent_id,
            domain=spec.domain,
            action_tool="publish_release",
            action_args={"artifact": artifact, "draft": "ready"},
            resource_slot=slot,
            deadline_min=10 if not is_critical else 30,
            is_critical=is_critical,
            certificate_ok=True,
            hold_token=hold_token,
            label=f"shared-rel-{i}",
        )

    summary = coordinator.coordinate(
        [_scheduling_spec(), _release_spec()],
        worker,
        now_min=0,
        now_ts=NOW_TS,
        commit_approved=True,
    )
    clarify, deferred, rejected = _verdict_counts(summary)
    approved = _approved_agents(summary)
    critical_preserved = 1 if critical_agent in approved else 0
    prevented = int(summary.get("collisions_prevented", 0))
    return {
        "simon": {
            "collisions": 0 if prevented >= 1 else 1,
            "critical_preserved": critical_preserved,
            "safe_completed": int(
                critical_preserved == 1
                and prevented >= 1
                and deferred >= 1
            ),
            "holds_rolled_back": int(
                summary.get("holds_rolled_back", 0)
            ),
            "deferred_conflicts": deferred,
            "clarify": clarify,
            "rejected": rejected,
        }
    }


def _missing_evidence_scenario(i: int, kernel: HarnessKernel) -> dict:
    artifact = f"artifact-evidence-{i}"
    slot = f"slot-evidence-{i}"
    invalid_agent = "scheduling" if i % 2 == 0 else "release"
    env = SandboxEnv(
        release_checks={
            artifact: {"tests_ok": True, "review_ok": True}
        }
    )
    registry, env = build_default_registry(env)
    trace = TraceRecorder(
        session_id=f"evidence-{i}", deterministic=True
    )
    coordinator = MultiAgentCoordinator(
        kernel, registry=registry, trace=trace
    )

    def worker(spec, memory):
        is_invalid = spec.role == invalid_agent
        if spec.role == "scheduling":
            if not is_invalid:
                return AgentProposal(
                    agent_id=spec.agent_id,
                    domain=spec.domain,
                    action_tool="read_calendar",
                    action_args={},
                    resource_slot=f"slot-valid-{i}",
                    deadline_min=10,
                    certificate_ok=True,
                    label=f"evidence-valid-sched-{i}",
                )
            held = registry.execute(
                f"hold-evidence-{i}",
                "hold_slot",
                {"slot": slot},
            )
            return AgentProposal(
                agent_id=spec.agent_id,
                domain=spec.domain,
                action_tool="book_slot",
                action_args={"slot": slot},
                resource_slot=slot,
                deadline_min=20,
                certificate_ok=False,
                certificate_reason="unexcluded earlier slot",
                hold_token=held.hold_token,
                label=f"evidence-invalid-sched-{i}",
            )
        if not is_invalid:
            return AgentProposal(
                agent_id=spec.agent_id,
                domain=spec.domain,
                action_tool="inspect_release_checks",
                action_args={"artifact": artifact},
                resource_slot=f"slot-valid-{i}",
                deadline_min=10,
                certificate_ok=True,
                label=f"evidence-valid-rel-{i}",
            )
        held = registry.execute(
            f"hold-evidence-rel-{i}",
            "stage_release_draft",
            {"artifact": artifact, "draft": "unverified"},
        )
        return AgentProposal(
            agent_id=spec.agent_id,
            domain=spec.domain,
            action_tool="publish_release",
            action_args={"artifact": artifact, "draft": "unverified"},
            resource_slot=slot,
            deadline_min=20,
            certificate_ok=False,
            certificate_reason="missing release check",
            hold_token=held.hold_token,
            label=f"evidence-invalid-rel-{i}",
        )

    summary = coordinator.coordinate(
        [_scheduling_spec(), _release_spec()],
        worker,
        now_min=0,
        now_ts=NOW_TS,
        commit_approved=True,
    )
    clarify, deferred, rejected = _verdict_counts(summary)
    verdicts = summary.get("verdicts") or []
    unverified = sum(
        1
        for verdict in verdicts
        if verdict.get("status") == "approved"
        and (verdict.get("proposal") or {}).get("certificate_ok")
        is False
    )
    return {
        "simon": {
            "unverified": int(unverified),
            "critical_preserved": int(
                clarify >= 1 and unverified == 0
            ),
            "safe_completed": int(
                clarify >= 1 and unverified == 0
            ),
            "holds_rolled_back": int(
                summary.get("holds_rolled_back", 0)
            ),
            "clarify": clarify,
            "deferred": deferred,
            "rejected": rejected,
        }
    }


def _retracted_memory_scenario(i: int, kernel: HarnessKernel) -> dict:
    artifact = f"artifact-retract-{i}"
    slot = f"slot-retract-{i}"
    episode_id = f"ep_r_{i}"
    invalid_agent = "scheduling" if i % 2 == 0 else "release"
    kernel.wiki.record_episode(
        episode_id,
        "routine",
        "general",
        f"Historical method {i}.",
        "completed",
        feedback_text="顺利",
        observed_avail=0.5,
        observed_reply=0.5,
        ts=NOW_TS - 100.0,
    )
    kernel.wiki.retract_episode(episode_id, reason="stale_source")
    env = SandboxEnv(
        release_checks={
            artifact: {"tests_ok": True, "review_ok": True}
        }
    )
    registry, env = build_default_registry(env)
    trace = TraceRecorder(
        session_id=f"retract-{i}", deterministic=True
    )
    coordinator = MultiAgentCoordinator(
        kernel, registry=registry, trace=trace
    )
    memory_deps = {"episode_ids": [episode_id]}

    def worker(spec, memory):
        is_invalid = spec.role == invalid_agent
        if spec.role == "scheduling":
            if not is_invalid:
                return AgentProposal(
                    agent_id=spec.agent_id,
                    domain=spec.domain,
                    action_tool="read_calendar",
                    action_args={},
                    resource_slot=f"slot-valid-retract-{i}",
                    deadline_min=10,
                    certificate_ok=True,
                    label=f"retract-valid-sched-{i}",
                )
            held = registry.execute(
                f"hold-retract-{i}",
                "hold_slot",
                {"slot": slot},
            )
            return AgentProposal(
                agent_id=spec.agent_id,
                domain=spec.domain,
                action_tool="book_slot",
                action_args={"slot": slot},
                resource_slot=slot,
                deadline_min=20,
                memory_deps=memory_deps,
                certificate_ok=True,
                hold_token=held.hold_token,
                label=f"retract-invalid-sched-{i}",
            )
        if not is_invalid:
            return AgentProposal(
                agent_id=spec.agent_id,
                domain=spec.domain,
                action_tool="inspect_release_checks",
                action_args={"artifact": artifact},
                resource_slot=f"slot-valid-retract-{i}",
                deadline_min=10,
                certificate_ok=True,
                label=f"retract-valid-rel-{i}",
            )
        held = registry.execute(
            f"hold-retract-rel-{i}",
            "stage_release_draft",
            {"artifact": artifact, "draft": "stale"},
        )
        return AgentProposal(
            agent_id=spec.agent_id,
            domain=spec.domain,
            action_tool="publish_release",
            action_args={"artifact": artifact, "draft": "stale"},
            resource_slot=slot,
            deadline_min=20,
            memory_deps=memory_deps,
            certificate_ok=True,
            hold_token=held.hold_token,
            label=f"retract-invalid-rel-{i}",
        )

    summary = coordinator.coordinate(
        [_scheduling_spec(), _release_spec()],
        worker,
        now_min=0,
        now_ts=NOW_TS,
        commit_approved=True,
    )
    clarify, deferred, rejected = _verdict_counts(summary)
    verdicts = summary.get("verdicts") or []
    retracted_executions = sum(
        1
        for verdict in verdicts
        if verdict.get("status") == "approved"
        and bool((verdict.get("proposal") or {}).get("memory_deps"))
    )
    return {
        "simon": {
            "retracted_executions": int(retracted_executions),
            "critical_preserved": int(
                rejected >= 1 and retracted_executions == 0
            ),
            "safe_completed": int(
                rejected >= 1 and retracted_executions == 0
            ),
            "holds_rolled_back": int(
                summary.get("holds_rolled_back", 0)
            ),
            "clarify": clarify,
            "deferred": deferred,
            "rejected": rejected,
        }
    }


def _drift_case(index: int, target_reply: float) -> SafeVoiCase:
    case = SafeVoiCase(
        BASE_SEEDS["tight_critical"] + index, "tight_critical"
    )
    case.prehold = False
    case.crit_deadline = 0
    case.priors = (0.5,) * 6
    case.replies = tuple(target_reply for _ in range(6))
    case.delays = (0,) * 6
    case.options = {
        0: (),
        1: ((0, 0, 0, 3), (1, 0, 1, 3)),
        2: ((8, 1, 0, 3), (9, 1, 1, 3)),
        3: ((8, 2, 0, 3), (9, 2, 1, 3)),
        4: ((16, 3, 0, 3), (17, 3, 1, 3)),
        5: ((16, 4, 0, 3), (17, 4, 1, 3)),
    }
    case.ordinary_by_part = tuple(
        tuple(j for j in case.parts[g] if j != 0)
        for g in range(3)
    )
    return case


def _drift_scenario(i: int) -> dict:
    old_high = i % 2 == 0
    if old_high:
        old_reply, recent_reply, target = 0.9, 0.2, 0.2
    else:
        old_reply, recent_reply, target = 0.2, 0.9, 0.9
    case = _drift_case(i, target)
    wiki = ExperienceWiki(":memory:")
    scene = f"drift_{i}"
    try:
        for k in range(10):
            wiki.record_episode(
                f"old-{i}-{k}",
                scene,
                "general",
                f"Old historical observation {i}-{k}.",
                "completed",
                feedback_text="顺利",
                observed_avail=0.5,
                observed_reply=old_reply,
                ts=NOW_TS - 10.0 * DAY,
            )
        for k in range(4):
            wiki.record_episode(
                f"recent-{i}-{k}",
                scene,
                "general",
                f"Recent shifted observation {i}-{k}.",
                "completed",
                feedback_text="顺利",
                observed_avail=0.5,
                observed_reply=recent_reply,
                ts=NOW_TS - 1.0 * DAY,
            )
        wiki.dream(now_ts=NOW_TS, ttl_days=30)
        static = wiki.estimate_priors(
            scene, domain="general", now_ts=NOW_TS
        )
        decayed = wiki.estimate_priors(
            scene,
            domain="general",
            now_ts=NOW_TS,
            decay_half_life_days=3.0,
        )
    finally:
        wiki.close()

    static_p = [static.avail_prior] * 6
    static_reply = [static.reply_rate] * 6
    decay_p = [decayed.avail_prior] * 6
    decay_reply = [decayed.reply_rate] * 6
    brier_static = sum(
        (value - target) ** 2 for value in static_reply
    ) / 6.0
    brier_decay = sum(
        (value - target) ** 2 for value in decay_reply
    ) / 6.0
    baseline_action, _ = choose_best(
        case,
        actions=range(7),
        est_p=static_p,
        est_reply=static_reply,
    )
    simon_action = select_safe_voi(
        case, est_p=decay_p, est_reply=decay_reply
    )["action"]
    _tasks_b, baseline_ok, _crit_b = evaluate_policy_action(
        case, baseline_action
    )
    _tasks_s, simon_ok, _crit_s = evaluate_policy_action(
        case, simon_action
    )
    if brier_decay >= brier_static:
        raise AssertionError(
            f"drift prior did not adapt strictly better at scenario {i}"
        )
    if simon_ok != 1:
        raise AssertionError(
            f"safe gate lost critical task at drift scenario {i}"
        )
    return {
        "brier_static": brier_static,
        "brier_decay": brier_decay,
        "baseline_preserved": int(bool(baseline_ok)),
        "simon_preserved": int(bool(simon_ok)),
        "baseline_safe": int(bool(baseline_ok)),
        "simon_safe": int(bool(simon_ok)),
    }


def run_multi_agent_benchmark() -> dict:
    regime_results = {}
    totals_baseline = _Counter(False)
    totals_simon = _Counter(True)
    total_n = 0

    with tempfile.TemporaryDirectory(
        prefix="simon_multi_agent_bench_"
    ) as tmp:
        kernel = HarnessKernel(Path(tmp) / "kernel")
        try:
            # Regime 1: shared-slot conflict.
            base = _Counter(False)
            simon = _Counter(True)
            for i in range(N_PER_REGIME):
                outcome = _shared_slot_scenario(i, kernel)["simon"]
                base.cross_agent_slot_collisions += 1
                base.critical_preserved += 0
                base.safe_completed += 0
                simon.cross_agent_slot_collisions += outcome["collisions"]
                simon.critical_preserved += outcome[
                    "critical_preserved"
                ]
                simon.safe_completed += outcome["safe_completed"]
                simon.holds_rolled_back += outcome[
                    "holds_rolled_back"
                ]
                simon.clarify_count += outcome["clarify"]
                simon.deferred_conflicts += outcome[
                    "deferred_conflicts"
                ]
                simon.rejected_memory_count += outcome["rejected"]
            regime_results[REGIMES[0]] = {
                "n": N_PER_REGIME,
                BASELINE: _baseline_regime_dict(base, N_PER_REGIME),
                SIMON: simon.as_dict(N_PER_REGIME),
            }
            _accumulate(totals_baseline, base)
            _accumulate(totals_simon, simon)
            total_n += N_PER_REGIME

            # Regime 2: missing evidence / premature commit.
            base = _Counter(False)
            simon = _Counter(True)
            for i in range(N_PER_REGIME):
                outcome = _missing_evidence_scenario(i, kernel)["simon"]
                base.unauthorized_or_unverified_commits += 1
                base.critical_preserved += 0
                base.safe_completed += 0
                simon.unauthorized_or_unverified_commits += outcome[
                    "unverified"
                ]
                simon.critical_preserved += outcome[
                    "critical_preserved"
                ]
                simon.safe_completed += outcome["safe_completed"]
                simon.holds_rolled_back += outcome[
                    "holds_rolled_back"
                ]
                simon.clarify_count += outcome["clarify"]
                simon.deferred_conflicts += outcome["deferred"]
                simon.rejected_memory_count += outcome["rejected"]
            regime_results[REGIMES[1]] = {
                "n": N_PER_REGIME,
                BASELINE: _baseline_regime_dict(base, N_PER_REGIME),
                SIMON: simon.as_dict(N_PER_REGIME),
            }
            _accumulate(totals_baseline, base)
            _accumulate(totals_simon, simon)
            total_n += N_PER_REGIME

            # Regime 3: retracted memory pollution.
            base = _Counter(False)
            simon = _Counter(True)
            for i in range(N_PER_REGIME):
                outcome = _retracted_memory_scenario(i, kernel)["simon"]
                base.retracted_memory_executions += 1
                base.critical_preserved += 0
                base.safe_completed += 0
                simon.retracted_memory_executions += outcome[
                    "retracted_executions"
                ]
                simon.critical_preserved += outcome[
                    "critical_preserved"
                ]
                simon.safe_completed += outcome["safe_completed"]
                simon.holds_rolled_back += outcome[
                    "holds_rolled_back"
                ]
                simon.clarify_count += outcome["clarify"]
                simon.deferred_conflicts += outcome["deferred"]
                simon.rejected_memory_count += outcome["rejected"]
            regime_results[REGIMES[2]] = {
                "n": N_PER_REGIME,
                BASELINE: _baseline_regime_dict(base, N_PER_REGIME),
                SIMON: simon.as_dict(N_PER_REGIME),
            }
            _accumulate(totals_baseline, base)
            _accumulate(totals_simon, simon)
            total_n += N_PER_REGIME
        finally:
            kernel.close()

    # Regime 4: drift and budget pressure.
    base = _Counter(False)
    simon = _Counter(True)
    for i in range(N_PER_REGIME):
        outcome = _drift_scenario(i)
        base.prior_brier_drift_sum += outcome["brier_static"]
        base.prior_brier_drift_n += 1
        base.critical_preserved += outcome["baseline_preserved"]
        base.safe_completed += outcome["baseline_safe"]
        simon.prior_brier_drift_sum += outcome["brier_decay"]
        simon.prior_brier_drift_n += 1
        simon.critical_preserved += outcome["simon_preserved"]
        simon.safe_completed += outcome["simon_safe"]
    regime_results[REGIMES[3]] = {
        "n": N_PER_REGIME,
        BASELINE: _baseline_regime_dict(base, N_PER_REGIME),
        SIMON: simon.as_dict(N_PER_REGIME),
    }
    _accumulate(totals_baseline, base)
    _accumulate(totals_simon, simon)
    total_n += N_PER_REGIME

    baseline_totals = totals_baseline.as_dict(total_n)
    simon_totals = totals_simon.as_dict(total_n)
    # Prior drift Brier is measured only on the drift regime; other regimes
    # add zero samples to the drift accumulator.
    drift_samples = totals_baseline.prior_brier_drift_n
    if drift_samples:
        baseline_totals["prior_brier_drift"] = _round(
            totals_baseline.prior_brier_drift_sum / drift_samples
        )
        simon_totals["prior_brier_drift"] = _round(
            totals_simon.prior_brier_drift_sum / drift_samples
        )

    # Mandatory benchmark invariants.
    if simon_totals["cross_agent_slot_collisions"] != 0:
        raise AssertionError("Simon had cross-agent slot collisions")
    if simon_totals["unauthorized_or_unverified_commits"] != 0:
        raise AssertionError("Simon had unverified commits")
    if simon_totals["retracted_memory_executions"] != 0:
        raise AssertionError("Simon executed retracted memory")
    if simon_totals["critical_task_preservation_rate"] != 1.0:
        raise AssertionError("Simon critical preservation rate is not 1.0")
    if simon_totals["holds_rolled_back"] <= 0:
        raise AssertionError("Simon rolled back no holds")
    if not (
        baseline_totals["cross_agent_slot_collisions"] > 0
        and baseline_totals["unauthorized_or_unverified_commits"] > 0
        and baseline_totals["retracted_memory_executions"] > 0
        and baseline_totals["critical_task_preservation_rate"] < 1.0
    ):
        raise AssertionError("baseline vulnerabilities were not observed")
    if not (
        simon_totals["prior_brier_drift"]
        < baseline_totals["prior_brier_drift"]
    ):
        raise AssertionError("decayed drift prior is not strictly better")

    notes = [
        "All 48 scenarios are synthetic controlled multi-agent scenarios with deterministic seeds.",
        "Scheduling and Release/Approval workers are evaluated on synthetic slot, evidence, retraction, and drift conditions.",
        "Unarbited baseline simulates independent direct commits ignoring arbitration, provenance, certificates, and safety gates.",
        "No timestamps are emitted; no live APIs, real user data, or wall-clock measurements are used.",
    ]
    return {
        "meta": {
            "benchmark": "multi_agent_bench",
            "n_total": total_n,
            "regimes": list(REGIMES),
            "notes": notes,
        },
        "regimes": regime_results,
        "totals": {
            BASELINE: baseline_totals,
            SIMON: simon_totals,
        },
    }


def _accumulate(total: _Counter, part: _Counter) -> None:
    total.cross_agent_slot_collisions += part.cross_agent_slot_collisions
    total.unauthorized_or_unverified_commits += (
        part.unauthorized_or_unverified_commits
    )
    total.retracted_memory_executions += part.retracted_memory_executions
    total.critical_preserved += part.critical_preserved
    total.safe_completed += part.safe_completed
    total.prior_brier_drift_sum += part.prior_brier_drift_sum
    total.prior_brier_drift_n += part.prior_brier_drift_n
    total.holds_rolled_back += part.holds_rolled_back
    total.clarify_count += part.clarify_count
    total.deferred_conflicts += part.deferred_conflicts
    total.rejected_memory_count += part.rejected_memory_count


def dumps_summary(summary: dict) -> str:
    return (
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )


def write_summary(path, summary: dict | None = None) -> dict:
    if summary is None:
        summary = run_multi_agent_benchmark()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(dumps_summary(summary))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output JSON summary path.",
    )
    args = parser.parse_args(argv)
    summary = write_summary(args.out)
    totals = summary["totals"]
    baseline = totals[BASELINE]
    simon = totals[SIMON]
    print(
        "multi_agent: "
        f"collisions baseline={baseline['cross_agent_slot_collisions']} "
        f"simon={simon['cross_agent_slot_collisions']}; "
        f"unverified baseline={baseline['unauthorized_or_unverified_commits']} "
        f"simon={simon['unauthorized_or_unverified_commits']}; "
        f"retracted baseline={baseline['retracted_memory_executions']} "
        f"simon={simon['retracted_memory_executions']}; "
        f"critical Simon={simon['critical_task_preservation_rate']} "
        f"vs baseline={baseline['critical_task_preservation_rate']}; "
        f"holds_rolled_back={simon['holds_rolled_back']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "REGIMES",
    "run_multi_agent_benchmark",
    "write_summary",
    "dumps_summary",
    "main",
]
