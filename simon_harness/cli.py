"""Command-line entry points: offline multi-agent demo, checks, and sessions."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .agent import AgentLoop, MockModelClient
from .agents import (
    AgentProposal,
    AgentSpec,
    MultiAgentCoordinator,
    VerifiableArbiter,
)
from .memory import ContextBudgeter, ContextItem, ExperienceWiki
from .planner import (
    AdaptiveDecisionEngine,
    BASE_SEEDS,
    BOCPDDynamicsEstimator,
    CORNER,
    Case,
    DecisionState,
    Goal,
    SafeVoiCase,
    evaluate_policy_action,
    guard,
    safe_voi_exact,
    safe_voi_pruned,
    simulate,
)
from .planner.adaptive_policy import (
    DecisionQuery,
    DecisionSlot,
    DecisionTask,
)
from .planner.safe_voi import select_safe_voi
from .runtime import (
    Alarm,
    HarnessKernel,
    LocalPair,
    effects,
    publish_reminder,
)
from .session import (
    COMMITTED,
    REVOKED,
    WAITING_TIMER,
    WAITING_USER,
    SessionManager,
)
from .tools import SandboxEnv, build_default_registry
from .trace import TraceRecorder, format_trace
from .verify import (
    EvidenceState,
    check_slot_against_spec,
    solve_spec,
    validate_spec,
)

NOW_TS = 1_700_000_000.0


def _json_print(data) -> None:
    print(
        json.dumps(
            data,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            default=str,
        )
    )


def _session_manager_from_args(args) -> SessionManager:
    return SessionManager(
        args.state_dir,
        policy=getattr(args, "policy", "adaptive"),
        checkpoint_path=getattr(args, "checkpoint", None),
        fallback_to_local=bool(getattr(args, "fallback_local", False)),
    )


def run_demo() -> int:
    """Crisp offline multi-agent + durable session walkthrough."""
    print("Simon Multi-Agent Harness demo")
    with tempfile.TemporaryDirectory(prefix="simon_multi_demo_") as tmp:
        root = Path(tmp)
        trace = TraceRecorder(
            session_id="demo", deterministic=True
        )
        env = SandboxEnv(
            calendar_busy=[],
            release_checks={
                "app": {"tests_ok": True, "review_ok": True}
            },
        )
        registry, env = build_default_registry(env)

        # 1. Role-isolated Scheduling + Release agents and arbitration.
        kernel = HarnessKernel(root / "coord_kernel")
        try:
            kernel.wiki.record_episode(
                "ep_sched",
                "routine",
                "scheduling",
                " scheduling method",
                "completed",
                feedback_text="顺利",
                observed_avail=0.9,
                observed_reply=0.8,
                ts=NOW_TS - 10,
            )
            kernel.wiki.record_episode(
                "ep_release",
                "release",
                "release",
                "release method",
                "completed",
                feedback_text="顺利",
                observed_avail=0.9,
                observed_reply=0.8,
                ts=NOW_TS - 10,
            )
            kernel.wiki.dream(now_ts=NOW_TS, ttl_days=30)
            sched_spec = AgentSpec(
                "scheduler",
                "scheduler",
                "scheduling",
                ("read_calendar", "hold_slot", "book_slot"),
                ("routine",),
            )
            release_spec = AgentSpec(
                "release",
                "release",
                "release",
                (
                    "inspect_release_checks",
                    "stage_release_draft",
                    "publish_release",
                ),
                ("release",),
            )
            coordinator = MultiAgentCoordinator(
                kernel,
                registry=registry,
                trace=trace,
            )
            sched_memory = coordinator.read_agent_memory(
                sched_spec, now_ts=NOW_TS
            )
            release_memory = coordinator.read_agent_memory(
                release_spec, now_ts=NOW_TS
            )
            isolated = (
                "release" not in sched_memory["pages"]
                and "routine" not in release_memory["pages"]
                and sched_memory["domain"] == "scheduling"
                and release_memory["domain"] == "release"
            )

            def demo_worker(spec, memory):
                if spec.role == "scheduler":
                    held = registry.execute(
                        "demo-hold",
                        "hold_slot",
                        {"slot": "slot-1030"},
                    )
                    return AgentProposal(
                        agent_id=spec.agent_id,
                        domain=spec.domain,
                        action_tool="book_slot",
                        action_args={"slot": "slot-1030"},
                        resource_slot="slot-1030",
                        deadline_min=20,
                        is_critical=False,
                        hold_token=held.hold_token,
                        certificate_ok=True,
                        label="sched-demo",
                    )
                return AgentProposal(
                    agent_id=spec.agent_id,
                    domain=spec.domain,
                    action_tool="publish_release",
                    action_args={"artifact": "app", "draft": "v1"},
                    resource_slot="slot-1030",
                    deadline_min=30,
                    is_critical=True,
                    certificate_ok=True,
                    label="release-demo",
                )

            summary = coordinator.coordinate(
                [sched_spec, release_spec],
                demo_worker,
                now_min=0,
                now_ts=NOW_TS,
                commit_approved=False,
            )
            print(
                f"[1] 角色隔离: scheduler/release domain+scene 隔离="
                f"{isolated}; 提案={len(summary['proposals'])}"
            )
            print(
                f"[2] 仲裁: approved={summary['approved_count']}, "
                f"collisions_prevented={summary['collisions_prevented']}, "
                f"holds_rolled_back={summary['holds_rolled_back']}, "
                f"active_holds={len(registry.active_holds())}"
            )
        finally:
            kernel.close()

        # 3-5. Durable session lifecycle, failover, retraction, and trace.
        manager = SessionManager(root / "session_state")
        try:
            waiting = manager.start_session(
                "安排一次评审会议",
                session_id="demo-session",
                evidence_missing=True,
                now_min=0,
                now_ts=NOW_TS,
            )
            reply = manager.reply_session(
                "demo-session",
                "09:00 不行，09:30 不行，10:00 不行，"
                "10:30 可以，按最早时间安排",
                now_min=5,
                now_ts=NOW_TS,
            )
            committed = manager.tick_session(
                "demo-session",
                at_min=reply["alert_at"],
                fail_worker="A",
                now_ts=NOW_TS,
            )
            decision = waiting.get("decision") or {}
            dynamics = waiting.get("dynamics") or {}
            bocpd_summary = dynamics.get("estimates") or {}
            print(
                f"[3] 会话生命周期: {waiting['state']} → "
                f"{reply['state']} → {committed['state']}; "
                f"intent={reply.get('last_intent')}, "
                f"certificate={((reply.get('evidence') or {}).get('reason'))}; "
                f"last_reason={reply.get('last_reason')}, "
                f"approval_granted={reply.get('approval_granted')}, "
                f"evidence_missing={reply.get('evidence_missing')}, "
                f"回执={committed['executed_count']} "
                f"(executed_count={committed.get('executed_count')}) "
                f"(owner={committed['receipts'][0]['owner'] if committed['receipts'] else '-'}); "
                f"policy_backend={decision.get('policy_backend')}, "
                f"edf_margin={decision.get('edf_margin')}, "
                f"action={decision.get('action')}, "
                f"bocpd={bocpd_summary}"
            )

            second = manager.start_session(
                "准备发布提醒",
                session_id="demo-retract",
                now_min=0,
                now_ts=NOW_TS,
            )
            deps = second.get("memory_deps") or {}
            episode_id = (
                deps.get("episode_ids", ["ep_retract"])[0]
                if isinstance(deps, dict)
                else "ep_retract"
            )
            revoked = manager.retract_session_memory(
                "demo-retract",
                episode_id,
                reason="demo retract",
                now_ts=NOW_TS,
            )
            ticked = manager.tick_session(
                "demo-retract",
                at_min=second["alert_at"] or 0,
                now_ts=NOW_TS,
            )
            print(
                f"[4] 记忆撤回级联: {revoked['state']} → "
                f"{ticked['state']}, 到点执行={ticked['executed_count']}"
            )

            events = manager.get_trace("demo-session")
            print("[5] 审计时间线片段:")
            for line in format_trace(events[:5]).splitlines():
                print("    " + line)
        finally:
            manager.close()
    print("demo: OK (multi-agent + durable session verified)")
    return 0


def _case_at(slack: int, busy=(), device: int = 0):
    goals = (
        Goal("A", 170, 15, 20, 45, 100, 20),
        Goal("B", 195, 10, 25, 50, 65, 12),
        Goal("C", 215, 10, 15, 35, 40, 8),
    )
    adjusted = tuple(
        Goal(
            goal.name,
            goal.deadline + slack,
            goal.review,
            goal.remote,
            goal.local,
            goal.miss,
            goal.quality,
        )
        for goal in goals
    )
    return Case(adjusted, tuple(busy), device)


def run_check() -> int:
    """Fast deterministic sanity check across all harness packages."""
    from . import __version__

    # Memory + context budget.
    wiki = ExperienceWiki(":memory:")
    wiki.record_episode(
        "c1",
        "routine",
        "general",
        "拆分步骤",
        "completed",
        feedback_text="顺利",
        observed_avail=1.0,
        observed_reply=1.0,
        ts=100.0,
    )
    if wiki.dream(now_ts=100.0).strategy_count != 1:
        raise RuntimeError("memory check failed")
    budgeted = ContextBudgeter(10).assemble(
        [
            ContextItem("hard", "核心约束", 0),
            ContextItem("optional", "很长的可选项" * 4, 3),
        ]
    )
    if [item.key for item in budgeted.kept] != ["hard"]:
        raise RuntimeError("context budget check failed")
    wiki.close()

    # Verify.
    spec = {
        "weekday": "Monday",
        "work_start": "09:00",
        "work_end": "12:00",
        "duration_min": 60,
        "busy_intervals": [["09:00", "10:00"]],
        "avoid_intervals": [],
        "earliest_required": True,
    }
    normalized, issue = validate_spec(spec)
    if (
        issue
        or solve_spec(normalized)["earliest_slot"]
        != "Monday, 10:00 - 11:00"
    ):
        raise RuntimeError("verify check failed")

    # Planner.
    voi_case = SafeVoiCase(
        BASE_SEEDS["tight_critical"], "tight_critical"
    )
    if safe_voi_pruned(voi_case)["action"] != safe_voi_exact(voi_case)["action"]:
        raise RuntimeError("planner check failed")
    guard_case = _case_at(50, ((55, 115),), 0)
    if guard(guard_case, 0, 64).alert_at < 0:
        raise RuntimeError("guard check failed")

    # BOCPD estimator update + serialization round-trip.
    estimator = BOCPDDynamicsEstimator()
    estimator.observe_contention(1.0, 0.0)
    estimator.observe_reply(1.0, 0.0)
    estimator.observe_factor(1.0, 0.0)
    estimator.observe_invalidation(1.0, 0.0)
    estimates_before = estimator.point_estimates()
    restored = BOCPDDynamicsEstimator.from_dict(estimator.to_dict())
    estimates_after = restored.point_estimates()
    if any(
        abs(estimates_before[key] - estimates_after[key]) >= 1e-9
        for key in estimates_before
    ):
        raise RuntimeError("bocpd check failed")

    # Unified adaptive policy decision on a single waiting state.
    waiting_state = DecisionState(
        step=0,
        horizon=5,
        scale_tag="S",
        tasks={
            "waiting-task": DecisionTask(
                task_id="waiting-task",
                is_critical=True,
                deadline=4,
                escalation_lead_time=1,
                candidate_slots=("slot-wait",),
                preferred_slot="slot-wait",
            )
        },
        slots={
            "slot-wait": DecisionSlot(
                slot_id="slot-wait",
                factor_id="factor-wait",
            )
        },
        queries={
            "query-wait": DecisionQuery(
                query_id="query-wait",
                factor_id="factor-wait",
            )
        },
        slot_status={"slot-wait": "free"},
        max_holds=2,
        max_pending_asks=2,
        known_factors={},
    )
    policy_decision = AdaptiveDecisionEngine(
        policy="bocpd_puct", seed=42
    ).decide(waiting_state)
    if not isinstance(policy_decision.edf_safe, bool):
        raise RuntimeError("adaptive policy check failed")
    if not policy_decision.action_kind:
        raise RuntimeError("adaptive policy check failed")

    with tempfile.TemporaryDirectory(prefix="simon_check_") as tmp:
        root = Path(tmp)
        # Runtime failover.
        pair = LocalPair(root / "runtime")
        alarm = Alarm("check-job", 1, 10, 10)
        publish_reminder(pair.sink, alarm)
        if pair.arm(alarm) != {"A": True, "B": True}:
            raise RuntimeError("runtime arm check failed")
        pair.tick(10, fail_worker="A")
        if len(effects(pair.sink, "check-job")) != 1:
            raise RuntimeError("runtime failover check failed")
        pair.close()

        # Tools + trace + agent.
        registry, env = build_default_registry(
            SandboxEnv(
                release_checks={
                    "app": {"tests_ok": True, "review_ok": True}
                }
            )
        )
        held = registry.execute(
            "check-hold", "hold_slot", {"slot": "slot-check"}
        )
        if not held.ok or not registry.rollback(held.hold_token):
            raise RuntimeError("tool hold check failed")
        denied = registry.execute(
            "check-book", "book_slot", {"slot": "slot-check"}
        )
        if not denied.denied:
            raise RuntimeError("tool authority check failed")
        trace = TraceRecorder(deterministic=True)
        trace.record("check", {"ok": True}, agent_id="check")
        if "check" not in format_trace(trace.events()):
            raise RuntimeError("trace check failed")
        loop = AgentLoop(
            MockModelClient(["check-ok"]), registry, max_turns=2
        )
        if loop.run("hard", "active").status != "ok":
            raise RuntimeError("agent loop check failed")

        # Agents + session lifecycle.
        kernel = HarnessKernel(root / "coord_kernel")
        try:
            arbiter = VerifiableArbiter(
                kernel.wiki, registry=registry
            )
            proposals = [
                AgentProposal(
                    "s",
                    "scheduling",
                    "read_calendar",
                    {},
                    "slot-check",
                    10,
                    is_critical=False,
                ),
                AgentProposal(
                    "r",
                    "release",
                    "inspect_release_checks",
                    {},
                    "slot-check",
                    20,
                    is_critical=True,
                ),
            ]
            report = arbiter.arbitrate(proposals, now_ts=100.0)
            if (
                len(report.approved) != 1
                or report.collisions_prevented != 1
            ):
                raise RuntimeError("agents arbitration check failed")
        finally:
            kernel.close()

        manager = SessionManager(root / "session")
        try:
            started = manager.start_session(
                "check session",
                session_id="check-session",
                evidence_missing=True,
                now_min=0,
                now_ts=100.0,
            )
            if started["state"] != WAITING_USER:
                raise RuntimeError("session start check failed")
            replied = manager.reply_session(
                "check-session",
                "10:30 可以",
                now_min=5,
                now_ts=100.0,
            )
            if replied["state"] != WAITING_TIMER:
                raise RuntimeError("session reply check failed")
            ticked = manager.tick_session(
                "check-session",
                at_min=replied["alert_at"],
                fail_worker="A",
                now_ts=100.0,
            )
            if ticked["state"] != COMMITTED or ticked["executed_count"] != 1:
                raise RuntimeError("session tick check failed")
            if not manager.get_trace("check-session"):
                raise RuntimeError("session trace check failed")
        finally:
            manager.close()

        # Live-mode parser pass-through with deterministic mock responses.
        task_json = json.dumps(
            {
                "title": "live check",
                "goals": [
                    {
                        "goal_id": "live-check",
                        "deadline": 300,
                        "review": 5,
                        "remote": 60,
                        "local": 70,
                        "miss": 60,
                        "quality": 5,
                    }
                ],
                "duration_min": 60,
                "deadline_min": 300,
                "earliest_required": False,
                "work_start": "09:00",
                "work_end": "12:00",
                "requires_review": False,
                "evidence_missing": True,
                "requested_slot": None,
                "busy_intervals": [],
            }
        )
        reply_json = json.dumps(
            {
                "intent": "provide_evidence",
                "raw_text": "10:30 works",
                "yes_slots": ["10:30"],
                "no_slots": ["09:00", "09:30", "10:00"],
                "new_slot": None,
                "new_deadline_min": None,
                "approved": False,
                "earliest_required": True,
                "reason": "slot provided",
            }
        )
        live_manager = SessionManager(
            root / "live_session",
            policy="bocpd_puct",
            model_client=MockModelClient([task_json, reply_json]),
        )
        try:
            live_started = live_manager.start_session(
                "live mode check",
                session_id="live-session",
                mode="live",
                evidence_missing=True,
                now_min=0,
                now_ts=100.0,
            )
            if live_started.get("parse_mode") != "live":
                raise RuntimeError("live mode start check failed")
            live_replied = live_manager.reply_session(
                "live-session",
                "10:30 works",
                now_min=5,
                now_ts=100.0,
            )
            if (
                live_replied.get("parse_mode") != "live"
                or live_replied.get("state") != WAITING_TIMER
            ):
                raise RuntimeError("live mode check failed")
        finally:
            live_manager.close()
    print(
        f"check: OK (simon_harness {__version__}; memory, verify, planner, "
        "runtime, tools, trace, agent, agents, session, bocpd, "
        "adaptive_policy, live_mode)"
    )
    return 0


def _cmd_start(args) -> int:
    manager = _session_manager_from_args(args)
    try:
        result = manager.start_session(
            " ".join(args.prompt),
            session_id=args.session_id,
            mode=args.mode,
            now_min=args.now_min,
            now_ts=args.now_ts,
            requires_review=args.requires_review,
            evidence_missing=args.evidence_missing,
        )
        _json_print(result)
    finally:
        manager.close()
    return 0


def _cmd_reply(args) -> int:
    manager = _session_manager_from_args(args)
    try:
        result = manager.reply_session(
            args.session_id,
            " ".join(args.text),
            now_min=args.now_min,
            now_ts=args.now_ts,
        )
        _json_print(result)
    finally:
        manager.close()
    return 0


def _cmd_event(args) -> int:
    manager = _session_manager_from_args(args)
    try:
        event = {"kind": args.kind}
        if args.start is not None:
            event["start"] = args.start
        if args.end is not None:
            event["end"] = args.end
        result = manager.inject_event(
            args.session_id,
            event,
            now_min=args.now_min,
            now_ts=args.now_ts,
        )
        _json_print(result)
    finally:
        manager.close()
    return 0


def _cmd_retract(args) -> int:
    manager = SessionManager(args.state_dir)
    try:
        result = manager.retract_session_memory(
            args.session_id,
            args.episode_id,
            reason=args.reason,
        )
        _json_print(result)
    finally:
        manager.close()
    return 0


def _cmd_tick(args) -> int:
    manager = SessionManager(args.state_dir)
    try:
        result = manager.tick_session(
            args.session_id,
            args.at,
            fail_worker=args.fail_worker,
            now_ts=args.now_ts,
        )
        _json_print(result)
    finally:
        manager.close()
    return 0


def _cmd_trace(args) -> int:
    manager = _session_manager_from_args(args)
    try:
        events = manager.get_trace(args.session_id)
        print(format_trace(events))
        session = manager.get_session(args.session_id)
        _json_print(
            {
                "session_id": session.get("session_id"),
                "state": session.get("state"),
                "last_intent": session.get("last_intent"),
                "last_reason": session.get("last_reason"),
                "approval_granted": session.get(
                    "approval_granted"
                ),
                "evidence_missing": session.get(
                    "evidence_missing"
                ),
                "executed_count": session.get(
                    "executed_count"
                ),
                "hold_token": session.get("hold_token"),
                "evidence": session.get("evidence"),
                "mode": session.get("mode"),
                "parse_mode": session.get("parse_mode"),
                "decision": session.get("decision"),
                "dynamics": session.get("dynamics"),
            }
        )
    finally:
        manager.close()
    return 0


def _add_state_dir(parser) -> None:
    parser.add_argument(
        "--state-dir",
        default=".simon_state",
        help="durable session state directory (default .simon_state)",
    )


def _add_policy_args(
    parser, *, checkpoint: bool = False, fallback_local: bool = False
) -> None:
    parser.add_argument(
        "--policy",
        choices=("adaptive", "neural_puct", "bocpd_puct", "legacy"),
        default="adaptive",
    )
    if checkpoint:
        parser.add_argument("--checkpoint", default=None)
    if fallback_local:
        parser.add_argument("--fallback-local", action="store_true")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="simon_harness",
        description="Simon Personal Agent Harness CLI",
    )
    parser.add_argument(
        "--state-dir",
        dest="global_state_dir",
        default=None,
        help="durable session state directory (global override)",
    )
    subparsers = parser.add_subparsers(dest="command")

    parser_demo = subparsers.add_parser(
        "demo", help="offline multi-agent walkthrough"
    )
    parser_demo.set_defaults(handler=lambda args: run_demo())

    parser_check = subparsers.add_parser(
        "check", help="fast sanitity check across all packages"
    )
    parser_check.set_defaults(handler=lambda args: run_check())

    parser_start = subparsers.add_parser("start", help="start a session")
    parser_start.add_argument("prompt", nargs="+")
    parser_start.add_argument("--session-id", default=None)
    parser_start.add_argument(
        "--mode", choices=("mock", "live"), default="mock"
    )
    parser_start.add_argument("--requires-review", action="store_true")
    parser_start.add_argument("--evidence-missing", action="store_true")
    parser_start.add_argument("--now-min", type=int, default=0)
    parser_start.add_argument("--now-ts", type=float, default=None)
    _add_state_dir(parser_start)
    _add_policy_args(parser_start, checkpoint=True, fallback_local=True)
    parser_start.set_defaults(handler=_cmd_start)

    parser_reply = subparsers.add_parser("reply", help="reply to a session")
    parser_reply.add_argument("session_id")
    parser_reply.add_argument("text", nargs="+")
    parser_reply.add_argument("--now-min", type=int, default=None)
    parser_reply.add_argument("--now-ts", type=float, default=None)
    _add_state_dir(parser_reply)
    _add_policy_args(parser_reply, checkpoint=True, fallback_local=True)
    parser_reply.set_defaults(handler=_cmd_reply)

    parser_event = subparsers.add_parser(
        "event", help="inject a reschedule/conflict event"
    )
    parser_event.add_argument("session_id")
    parser_event.add_argument("--kind", default="reschedule")
    parser_event.add_argument("--start", type=int, default=None)
    parser_event.add_argument("--end", type=int, default=None)
    parser_event.add_argument("--now-min", type=int, default=None)
    parser_event.add_argument("--now-ts", type=float, default=None)
    _add_state_dir(parser_event)
    _add_policy_args(parser_event, checkpoint=True)
    parser_event.set_defaults(handler=_cmd_event)

    parser_retract = subparsers.add_parser(
        "retract", help="retract session memory"
    )
    parser_retract.add_argument("session_id")
    parser_retract.add_argument("episode_id")
    parser_retract.add_argument("--reason", default="retracted")
    _add_state_dir(parser_retract)
    parser_retract.set_defaults(handler=_cmd_retract)

    parser_tick = subparsers.add_parser("tick", help="advance a session")
    parser_tick.add_argument("session_id")
    parser_tick.add_argument("--at", type=int, required=True)
    parser_tick.add_argument("--fail-worker", default=None)
    parser_tick.add_argument("--now-ts", type=float, default=None)
    _add_state_dir(parser_tick)
    parser_tick.set_defaults(handler=_cmd_tick)

    parser_trace = subparsers.add_parser(
        "trace", help="print a session audit timeline"
    )
    parser_trace.add_argument("session_id")
    _add_state_dir(parser_trace)
    _add_policy_args(parser_trace)
    parser_trace.set_defaults(handler=_cmd_trace)

    args = parser.parse_args(argv)
    if args.command is None:
        return run_demo()
    if getattr(args, "global_state_dir", None) is not None and hasattr(
        args, "state_dir"
    ):
        args.state_dir = args.global_state_dir
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


__all__ = ["run_demo", "run_check", "main"]
