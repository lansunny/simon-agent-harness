"""Durable SQLite session lifecycle manager with restart recovery."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from contextlib import closing, contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

from ..planner import (
    AdaptiveDecisionEngine,
    BOCPDDynamicsEstimator,
    Case,
    Goal,
    guard,
    sessions_to_decision_state,
)
from ..runtime import Alarm, HarnessKernel, revoke_reminder
from ..tools import SandboxEnv, build_default_registry
from ..trace.recorder import TraceRecorder, format_trace, read_trace
from ..verify import EvidenceState, select_first
from .intent_parser import (
    ParsedTask,
    parse_task_prompt,
    parse_user_reply,
)


class SessionState(str, Enum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    WAITING_USER = "WAITING_USER"
    WAITING_TIMER = "WAITING_TIMER"
    RESUMED = "RESUMED"
    COMMITTED = "COMMITTED"
    REVOKED = "REVOKED"
    FAILED = "FAILED"


CREATED = SessionState.CREATED.value
RUNNING = SessionState.RUNNING.value
WAITING_USER = SessionState.WAITING_USER.value
WAITING_TIMER = SessionState.WAITING_TIMER.value
RESUMED = SessionState.RESUMED.value
COMMITTED = SessionState.COMMITTED.value
REVOKED = SessionState.REVOKED.value
FAILED = SessionState.FAILED.value


class _State(str):
    """String lifecycle state with case-insensitive comparison convenience."""

    def __eq__(self, other):
        if isinstance(other, str):
            return self.lower() == other.lower()
        return NotImplemented

    def __hash__(self):
        return hash(self.lower())


def _state(value: str) -> _State:
    return _State(str(value))


def _minutes_to_clock(minutes: int) -> str:
    value = int(minutes)
    return f"{value // 60:02d}:{value % 60:02d}"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_safe(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


def _extract_episode_ids(deps: Any) -> set[str]:
    found: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if "episode_ids" in value:
                raw = value["episode_ids"]
                if isinstance(raw, str):
                    found.add(raw)
                elif isinstance(raw, (list, tuple, set, frozenset)):
                    for item in raw:
                        if isinstance(item, str):
                            found.add(item)
            else:
                for nested in value.values():
                    if isinstance(
                        nested, (dict, list, tuple, set, frozenset)
                    ):
                        visit(nested)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                if isinstance(item, str):
                    found.add(item)
                elif isinstance(
                    item, (dict, list, tuple, set, frozenset)
                ):
                    visit(item)
        elif isinstance(value, str):
            found.add(value)

    visit(deps)
    return found


def _parsed_task_from_dict(
    prompt: str, raw: Any
) -> ParsedTask:
    if not isinstance(raw, dict):
        return parse_task_prompt(str(prompt or ""))
    goals_raw = raw.get("goals")
    goals: list[dict] = []
    if isinstance(goals_raw, (list, tuple)):
        for item in goals_raw:
            if isinstance(item, dict):
                goals.append(dict(item))
    if not goals:
        return parse_task_prompt(str(prompt or ""))
    busy: list[tuple[int, int]] = []
    for item in raw.get("busy_intervals") or ():
        if isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = int(item[0]), int(item[1])
            if start < end:
                busy.append((start, end))
    requested = raw.get("requested_slot")
    return ParsedTask(
        title=str(raw.get("title") or "task"),
        goals=tuple(goals),
        duration_min=max(1, int(raw.get("duration_min", 30) or 30)),
        deadline_min=max(1, int(raw.get("deadline_min", 300) or 300)),
        earliest_required=bool(raw.get("earliest_required", False)),
        work_start=str(raw.get("work_start") or "09:00"),
        work_end=str(raw.get("work_end") or "17:00"),
        requires_review=bool(raw.get("requires_review", False)),
        evidence_missing=bool(raw.get("evidence_missing", False)),
        requested_slot=None if requested is None else str(requested),
        busy_intervals=tuple(sorted(set(busy))),
    )


class SessionManager:
    """Durable interactions over HarnessKernel and per-session trace files."""

    _COLUMNS = (
        "session_id",
        "prompt",
        "mode",
        "state",
        "now_min",
        "now_ts",
        "requires_review",
        "evidence_missing",
        "memory_deps_json",
        "resource_slot",
        "job",
        "rev",
        "alert_at",
        "target",
        "limit_min",
        "busy_json",
        "last_reply",
        "plan_json",
        "parsed_task_json",
        "evidence_json",
        "approval_granted",
        "hold_token",
        "last_intent",
        "last_reason",
        "decision_json",
    )

    def __init__(
        self,
        root_dir,
        *,
        model_client: Any = None,
        fallback_to_local: bool = False,
        policy: str = "adaptive",
        checkpoint_path: str | Path | None = None,
    ) -> None:
        if policy not in (
            "adaptive",
            "neural_puct",
            "bocpd_puct",
            "legacy",
        ):
            raise ValueError(
                f"unknown policy {policy!r}; expected one of "
                "('adaptive', 'neural_puct', 'bocpd_puct', 'legacy')"
            )
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.kernel_root = self.root / "kernel"
        self.sessions_db = self.root / "sessions.sqlite"
        self.db_path = self.sessions_db
        self.traces_dir = self.root / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.kernel = HarnessKernel(self.kernel_root)
        self.env = SandboxEnv()
        self.registry, self.env = build_default_registry(self.env)
        self.tool_registry = self.registry
        self.sandbox = self.env
        self._traces: dict[str, TraceRecorder] = {}
        self._closed = False
        self.model_client = model_client
        self.fallback_to_local = bool(fallback_to_local)
        self.policy_mode = policy
        self.checkpoint_path = (
            None if checkpoint_path is None else str(checkpoint_path)
        )
        self._init_schema()
        self.bocpd = self._load_bocpd()
        self.policy_engine = (
            None
            if policy == "legacy"
            else AdaptiveDecisionEngine(
                policy=policy,
                checkpoint_path=checkpoint_path,
                estimator=self.bocpd,
            )
        )

    def _init_schema(self) -> None:
        with closing(sqlite3.connect(self.sessions_db)) as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sessions(
                        session_id TEXT PRIMARY KEY,
                        prompt TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        state TEXT NOT NULL,
                        now_min INTEGER NOT NULL,
                        now_ts REAL,
                        requires_review INTEGER NOT NULL,
                        evidence_missing INTEGER NOT NULL,
                        memory_deps_json TEXT NOT NULL,
                        resource_slot TEXT,
                        job TEXT NOT NULL,
                        rev INTEGER,
                        alert_at INTEGER,
                        target INTEGER,
                        limit_min INTEGER,
                        busy_json TEXT NOT NULL,
                        last_reply TEXT,
                        plan_json TEXT,
                        parsed_task_json TEXT,
                        evidence_json TEXT,
                        approval_granted INTEGER NOT NULL DEFAULT 1,
                        hold_token TEXT,
                        last_intent TEXT,
                        last_reason TEXT,
                        decision_json TEXT
                    );
                    CREATE TABLE IF NOT EXISTS meta(
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    """
                )
                existing = {
                    row[1]
                    for row in conn.execute(
                        "PRAGMA table_info(sessions)"
                    ).fetchall()
                }
                migrations = {
                    "parsed_task_json": "TEXT",
                    "evidence_json": "TEXT",
                    "approval_granted": (
                        "INTEGER NOT NULL DEFAULT 1"
                    ),
                    "hold_token": "TEXT",
                    "last_intent": "TEXT",
                    "last_reason": "TEXT",
                    "decision_json": "TEXT",
                }
                for column, declaration in migrations.items():
                    if column not in existing:
                        conn.execute(
                            f"ALTER TABLE sessions ADD COLUMN "
                            f"{column} {declaration}"
                        )

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.sessions_db)) as conn:
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                pass

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_data(row: Any) -> dict[str, Any]:
        data = dict(row)
        data["requires_review"] = bool(data["requires_review"])
        data["evidence_missing"] = bool(data["evidence_missing"])
        if data.get("approval_granted") is None:
            data["approval_granted"] = not data["requires_review"]
        else:
            data["approval_granted"] = bool(
                data["approval_granted"]
            )
        data["memory_deps"] = json.loads(
            data.pop("memory_deps_json") or "null"
        )
        data["busy"] = json.loads(data.pop("busy_json") or "[]")
        data["plan"] = json.loads(data.pop("plan_json") or "null")
        data["parsed_task"] = json.loads(
            data.pop("parsed_task_json", None) or "null"
        )
        data["evidence_state"] = json.loads(
            data.pop("evidence_json", None) or "null"
        )
        data["decision"] = json.loads(
            data.pop("decision_json", None) or "null"
        )
        data["hold_token"] = data.get("hold_token")
        data["last_intent"] = data.get("last_intent")
        data["last_reason"] = data.get("last_reason")
        data["limit"] = data.pop("limit_min")
        return data

    def _load_raw(self, session_id: str) -> dict[str, Any]:
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown session: {session_id}")
        return self._row_to_data(row)

    def _active_sessions_raw(self) -> list[dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE state NOT IN "
                "('REVOKED', 'COMMITTED', 'FAILED')"
            ).fetchall()
        return [self._row_to_data(row) for row in rows]

    def _load_bocpd(self) -> BOCPDDynamicsEstimator:
        with self._db() as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'bocpd_state'"
            ).fetchone()
        if row is None:
            return BOCPDDynamicsEstimator()
        try:
            payload = json.loads(row["value"])
        except Exception:
            return BOCPDDynamicsEstimator()
        try:
            return BOCPDDynamicsEstimator.from_dict(payload)
        except Exception:
            return BOCPDDynamicsEstimator()

    def _save_bocpd(self) -> None:
        payload = json.dumps(
            self.bocpd.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        with self._db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) "
                "VALUES('bocpd_state', ?)",
                (payload,),
            )

    def get_dynamics_state(self) -> dict[str, Any]:
        state = self.bocpd.summary()
        engine = self.policy_engine
        state["policy_mode"] = self.policy_mode
        state["policy_backend"] = (
            "legacy" if engine is None else engine.backend_name
        )
        state["neural_loaded"] = bool(
            engine is not None and engine.neural_loaded
        )
        state["checkpoint"] = (
            None if engine is None else engine.checkpoint_path
        )
        return state

    def _save_raw(self, data: dict[str, Any]) -> None:
        values = (
            data["session_id"],
            data["prompt"],
            data["mode"],
            str(data["state"]),
            int(data["now_min"]),
            data.get("now_ts"),
            int(bool(data.get("requires_review"))),
            int(bool(data.get("evidence_missing"))),
            json.dumps(
                data.get("memory_deps"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
            data.get("resource_slot"),
            data["job"],
            data.get("rev"),
            data.get("alert_at"),
            data.get("target"),
            data.get("limit"),
            json.dumps(
                data.get("busy") or [],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            data.get("last_reply"),
            json.dumps(
                data.get("plan"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
            json.dumps(
                _json_safe(data.get("parsed_task")),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
            json.dumps(
                _json_safe(data.get("evidence_state")),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
            int(bool(data.get("approval_granted"))),
            data.get("hold_token"),
            data.get("last_intent"),
            data.get("last_reason"),
            json.dumps(
                _json_safe(data.get("decision")),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
        )
        placeholders = ", ".join("?" for _ in self._COLUMNS)
        with self._db() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO sessions("
                f"{', '.join(self._COLUMNS)}) VALUES ({placeholders})",
                values,
            )

    def _new_session_id(self) -> str:
        with self._db() as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'session_seq'"
            ).fetchone()
            seq = int(row["value"]) if row else 0
            while True:
                seq += 1
                candidate = f"session-{seq}"
                exists = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ?",
                    (candidate,),
                ).fetchone()
                if exists is None:
                    break
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('session_seq', ?)",
                (str(seq),),
            )
            return candidate

    # ------------------------------------------------------------------
    # Trace helpers
    # ------------------------------------------------------------------
    def _trace_path(self, session_id: str) -> Path:
        return self.traces_dir / f"{session_id}.jsonl"

    def _trace(self, session_id: str) -> TraceRecorder:
        recorder = self._traces.get(session_id)
        if recorder is not None:
            return recorder
        path = self._trace_path(session_id)
        recorder = TraceRecorder(
            path=path,
            session_id=session_id,
            deterministic=True,
        )
        if path.is_file():
            existing = read_trace(path)
            if existing:
                recorder._events = list(existing)
                recorder._seq = max(event.seq for event in existing)
        self._traces[session_id] = recorder
        return recorder

    def _record(
        self,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        agent_id: str = "session",
    ) -> None:
        self._trace(session_id).record(
            event_type, _json_safe(payload), agent_id=agent_id
        )

    def _receipts(self, job: str) -> list[dict[str, Any]]:
        rows = self.kernel.effects(job)
        return [
            {
                "rev": int(rev),
                "owner": owner,
                "at": int(at),
                "stale": int(stale),
            }
            for rev, owner, at, stale in rows
        ]

    # ------------------------------------------------------------------
    # Parsed task, case, evidence, and hold helpers
    # ------------------------------------------------------------------
    def _parsed_task(self, data: dict[str, Any]) -> ParsedTask:
        parsed = _parsed_task_from_dict(
            data.get("prompt", ""), data.get("parsed_task")
        )
        if not isinstance(data.get("parsed_task"), dict):
            data["parsed_task"] = _json_safe(parsed)
        return parsed

    def _case_for_data(self, data: dict[str, Any]) -> Case:
        parsed = self._parsed_task(data)
        goals: list[Goal] = []
        for raw_goal in parsed.goals:
            goal_id = str(
                raw_goal.get(
                    "goal_id",
                    raw_goal.get("name", parsed.title or "task"),
                )
            )
            goals.append(
                Goal(
                    goal_id,
                    int(raw_goal.get("deadline", parsed.deadline_min)),
                    int(raw_goal.get("review", 5)),
                    int(raw_goal.get("remote", 30)),
                    int(raw_goal.get("local", 40)),
                    int(raw_goal.get("miss", 60)),
                    int(raw_goal.get("quality", 5)),
                )
            )
        if not goals:
            goals.append(
                Goal(
                    parsed.title or "task",
                    parsed.deadline_min,
                    15 if parsed.requires_review else 5,
                    max(5, min(60, parsed.duration_min)),
                    max(5, min(75, parsed.duration_min + 10)),
                    100 if parsed.requires_review else 60,
                    5,
                )
            )
        intervals: list[tuple[int, int]] = []
        for item in data.get("busy") or ():
            if (
                isinstance(item, (list, tuple))
                and len(item) == 2
            ):
                start, end = int(item[0]), int(item[1])
                if start < end:
                    intervals.append((start, end))
        return Case(
            tuple(goals), tuple(sorted(set(intervals))), 0
        )

    @staticmethod
    def _serialize_evidence(ev: EvidenceState) -> dict[str, Any]:
        return {
            "work_start": _minutes_to_clock(ev.work_start),
            "work_end": _minutes_to_clock(ev.work_end),
            "duration_min": int(ev.duration_min),
            "busy_intervals": [
                [int(start), int(end)]
                for start, end in ev.busy_intervals
            ],
            "earliest_required": bool(ev.earliest_required),
            "yes": sorted(int(slot) for slot in ev.yes),
            "no": sorted(int(slot) for slot in ev.no),
        }

    def _initial_evidence(self, parsed: ParsedTask) -> EvidenceState:
        return EvidenceState(
            work_start=parsed.work_start,
            work_end=parsed.work_end,
            duration_min=parsed.duration_min,
            busy_intervals=parsed.busy_intervals,
            earliest_required=parsed.earliest_required,
        )

    def _evidence_from_data(
        self, data: dict[str, Any]
    ) -> EvidenceState:
        raw = data.get("evidence_state")
        if isinstance(raw, dict):
            try:
                return EvidenceState(
                    work_start=raw.get("work_start", "09:00"),
                    work_end=raw.get("work_end", "17:00"),
                    duration_min=int(
                        raw.get("duration_min", 30) or 30
                    ),
                    busy_intervals=tuple(
                        (int(item[0]), int(item[1]))
                        for item in raw.get("busy_intervals") or ()
                        if isinstance(item, (list, tuple))
                        and len(item) == 2
                    ),
                    earliest_required=bool(
                        raw.get("earliest_required", False)
                    ),
                    yes=raw.get("yes") or (),
                    no=raw.get("no") or (),
                )
            except Exception:
                pass
        parsed = self._parsed_task(data)
        return self._initial_evidence(parsed)

    @staticmethod
    def _evidence_summary(ev: EvidenceState) -> dict[str, Any]:
        ok, cert_slot, cert_reason = ev.has_certificate()
        return {
            "ok": bool(ok),
            "has_certificate": bool(ok),
            "cert_slot": cert_slot,
            "slot": cert_slot,
            "certificate": cert_slot,
            "reason": cert_reason,
            "cert_reason": cert_reason,
            "earliest_required": bool(ev.earliest_required),
            "duration_min": int(ev.duration_min),
            "work_start": _minutes_to_clock(ev.work_start),
            "work_end": _minutes_to_clock(ev.work_end),
            "yes_slots": [
                _minutes_to_clock(slot)
                for slot in sorted(ev.yes)
            ],
            "no_slots": [
                _minutes_to_clock(slot)
                for slot in sorted(ev.no)
            ],
        }

    def _acquire_hold(
        self, data: dict[str, Any], session_id: str
    ) -> str | None:
        existing = data.get("hold_token")
        if existing:
            return str(existing)
        slot = data.get("resource_slot")
        if not slot:
            return None
        result = self.registry.execute(
            f"session-hold-{session_id}",
            "hold_slot",
            {"slot": str(slot)},
            agent_id="session",
        )
        if result.ok and result.hold_token:
            data["hold_token"] = result.hold_token
            return result.hold_token
        return None

    def _release_hold(self, data: dict[str, Any]) -> bool:
        token = data.get("hold_token")
        if not token:
            return False
        rolled_back = bool(self.registry.rollback(str(token)))
        data["hold_token"] = None
        return rolled_back

    # ------------------------------------------------------------------
    # Unified adaptive policy and BOCPD runtime helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parser_mode(mode: str) -> str:
        return "live" if mode == "live" else "local"

    def _recommended_query(
        self, data: dict[str, Any]
    ) -> str | None:
        if not data.get("evidence_missing"):
            return None
        try:
            ev = self._evidence_from_data(data)
            busy = tuple(ev.busy_intervals)
            candidates: list[str] = []
            for start in ev.candidate_slots():
                if start in ev.yes or start in ev.no:
                    continue
                end = start + ev.duration_min
                if any(
                    b_start < end and start < b_end
                    for b_start, b_end in busy
                ):
                    continue
                candidates.append(_minutes_to_clock(start))
            if not candidates:
                return None
            picked = select_first(
                candidates,
                earliest_required=ev.earliest_required,
            )
            return None if picked is None else str(picked)
        except Exception:
            return None

    def _evaluate_policy(
        self,
        data: dict[str, Any],
        session_id: str,
        *,
        include_current: bool = True,
    ) -> dict[str, Any] | None:
        if self.policy_engine is None:
            return None
        active = self._active_sessions_raw()
        if include_current:
            replaced = False
            for index, item in enumerate(active):
                if str(item.get("session_id")) == str(session_id):
                    active[index] = data
                    replaced = True
                    break
            if not replaced:
                active.append(data)
        state = sessions_to_decision_state(
            active, str(session_id), int(data["now_min"])
        )
        decision = self.policy_engine.decide(
            state, target_task_id=str(session_id)
        ).to_dict()
        decision["recommended_query"] = self._recommended_query(data)
        data["decision"] = decision
        self._save_bocpd()
        self._record(
            session_id,
            "policy_decision",
            {
                "session_id": session_id,
                "decision": decision,
            },
        )
        if (
            decision.get("action") == "ESCALATE"
            or not decision.get("edf_safe", True)
        ):
            self._record(
                session_id,
                "policy_escalation_recommended",
                {
                    "session_id": session_id,
                    "decision": decision,
                },
            )
        return decision

    def _apply_policy_hold(
        self,
        data: dict[str, Any],
        session_id: str,
        decision: dict[str, Any] | None,
    ) -> None:
        if decision is None:
            return
        action = decision.get("action")
        if action == "RELEASE" and data.get("hold_token"):
            self._release_hold(data)
        elif (
            action == "HOLD"
            and not data.get("hold_token")
            and data.get("resource_slot")
        ):
            self._acquire_hold(data, session_id)

    # ------------------------------------------------------------------
    # Public projection
    # ------------------------------------------------------------------
    def _public(self, data: dict[str, Any]) -> dict[str, Any]:
        receipts = self._receipts(data["job"])
        state = _state(data["state"])
        published = bool(
            data.get("rev") is not None
            and data["state"]
            not in (
                WAITING_USER,
                FAILED,
                CREATED,
                RUNNING,
                REVOKED,
            )
        )
        alarm = (
            {
                "job": data["job"],
                "rev": data.get("rev"),
                "target": data.get("target"),
                "limit": data.get("limit"),
                "alert_at": data.get("alert_at"),
            }
            if data.get("rev") is not None
            and data["state"] != REVOKED
            else None
        )
        ev = self._evidence_from_data(data)
        evidence_summary = self._evidence_summary(ev)
        return {
            "session_id": data["session_id"],
            "prompt": data["prompt"],
            "mode": data["mode"],
            "state": state,
            "status": state,
            "now_min": data["now_min"],
            "now_ts": data.get("now_ts"),
            "requires_review": bool(
                data.get("requires_review")
            ),
            "evidence_missing": bool(
                data.get("evidence_missing")
            ),
            "approval_granted": bool(
                data.get("approval_granted")
            ),
            "last_intent": data.get("last_intent"),
            "last_reason": data.get("last_reason"),
            "hold_token": data.get("hold_token"),
            "parsed_task": data.get("parsed_task"),
            "evidence": evidence_summary,
            "memory_deps": data.get("memory_deps"),
            "resource_slot": data.get("resource_slot"),
            "job": data["job"],
            "rev": data.get("rev"),
            "alert_at": data.get("alert_at"),
            "target": data.get("target"),
            "limit": data.get("limit"),
            "busy": data.get("busy") or [],
            "last_reply": data.get("last_reply"),
            "reply_text": data.get("last_reply"),
            "plan": data.get("plan"),
            "published": published,
            "alarm": alarm,
            "receipts": receipts,
            "effects": receipts,
            "executed_count": len(receipts),
            "executed": bool(receipts),
            "decision": data.get("decision"),
            "dynamics": self.get_dynamics_state(),
            "parse_mode": self._parser_mode(data["mode"]),
        }

    def _publish(
        self,
        data: dict[str, Any],
        *,
        now_min: int,
        now_ts,
        previous: Alarm | None = None,
        scene: str = "routine",
        requires_review: bool | None = None,
        approved: bool | None = None,
    ) -> dict[str, Any]:
        case = self._case_for_data(data)
        review_flag = (
            bool(data.get("requires_review"))
            if requires_review is None
            else bool(requires_review)
        )
        approval_flag = (
            bool(data.get("approval_granted"))
            if approved is None
            else bool(approved)
        )
        return self.kernel.submit_plan(
            data["job"],
            case,
            int(now_min),
            scene=scene,
            domain="general",
            budget=64,
            requires_review=review_flag,
            approved=approval_flag,
            memory_deps=data.get("memory_deps"),
            previous=previous,
            now_ts=now_ts,
        )

    def _apply_plan_result(
        self,
        data: dict[str, Any],
        result: dict[str, Any],
        *,
        session_id: str,
    ) -> None:
        data["plan"] = _json_safe(result)
        if result.get("published"):
            data["rev"] = int(result["rev"])
            alert_at = int(
                result.get("alert_at", result.get("target", 0))
            )
            data["alert_at"] = alert_at
            data["target"] = alert_at
            data["limit"] = alert_at
            data["state"] = WAITING_TIMER
        elif result.get("status") == "memory_invalid":
            data["state"] = REVOKED
            data["approval_granted"] = False
            self._record(
                session_id,
                "session_revoked",
                {
                    "session_id": session_id,
                    "state": REVOKED,
                    "reasons": result.get("reasons", []),
                },
            )
        elif result.get("status") == "awaiting_review":
            data["state"] = WAITING_USER
        else:
            data["state"] = FAILED

    def _publish_and_apply(
        self,
        data: dict[str, Any],
        *,
        session_id: str,
        now_min: int,
        now_ts,
        scene: str = "routine",
        previous: Alarm | None = None,
        requires_review: bool | None = None,
        approved: bool | None = None,
    ) -> None:
        try:
            result = self._publish(
                data,
                now_min=now_min,
                now_ts=now_ts,
                previous=previous,
                scene=scene,
                requires_review=requires_review,
                approved=approved,
            )
        except Exception as exc:
            data["state"] = FAILED
            data["last_reason"] = (
                str(exc) or type(exc).__name__
            )
            data["plan"] = {
                "status": "error",
                "error": str(exc) or type(exc).__name__,
            }
            self._save_raw(data)
            self._record(
                session_id,
                "session_failed",
                {
                    "session_id": session_id,
                    "state": FAILED,
                    "error": str(exc) or type(exc).__name__,
                },
            )
            return
        self._apply_plan_result(
            data, result, session_id=session_id
        )
        self._save_raw(data)
        if data["state"] == WAITING_TIMER:
            self._record(
                session_id,
                "session_waiting_timer",
                {
                    "session_id": session_id,
                    "state": WAITING_TIMER,
                    "job": data["job"],
                    "rev": data["rev"],
                    "alert_at": data["alert_at"],
                    "published": True,
                },
            )

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------
    def start_session(
        self,
        prompt,
        *,
        session_id=None,
        mode: str = "mock",
        model_client: Any = None,
        fallback_to_local: bool | None = None,
        now_min: int = 0,
        now_ts=None,
        requires_review: bool = False,
        memory_deps=None,
        evidence_missing: bool = False,
        resource_slot: str = "slot-1030",
    ) -> dict:
        if mode not in ("mock", "live"):
            raise ValueError("mode must be 'mock' or 'live'")
        client = self.model_client if model_client is None else model_client
        fb = (
            self.fallback_to_local
            if fallback_to_local is None
            else bool(fallback_to_local)
        )
        parse_mode = self._parser_mode(mode)
        parsed = parse_task_prompt(
            str(prompt or ""),
            mode=parse_mode,
            model_client=client,
            fallback_to_local=fb,
        )
        effective_requires_review = bool(
            requires_review or parsed.requires_review
        )
        effective_evidence_missing = bool(
            evidence_missing or parsed.evidence_missing
        )
        approval_granted = not effective_requires_review

        if session_id is None:
            session_id = self._new_session_id()
        else:
            session_id = str(session_id)
            with self._db() as conn:
                existing = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            if existing is not None:
                raise ValueError(
                    f"session already exists: {session_id}"
                )

        if memory_deps is None:
            episode_id = f"ep_{session_id}"
            if self.kernel.wiki.get_episode(episode_id) is None:
                episode_ts = (
                    float(now_ts) - 10.0
                    if now_ts is not None
                    else 0.0
                )
                self.kernel.wiki.record_episode(
                    episode_id,
                    "routine",
                    "general",
                    "Session context memory.",
                    "completed",
                    feedback_text="顺利",
                    observed_avail=1.0,
                    observed_reply=1.0,
                    ts=episode_ts,
                )
            memory_deps = {"episode_ids": [episode_id]}

        ev = self._initial_evidence(parsed)
        data: dict[str, Any] = {
            "session_id": session_id,
            "prompt": str(prompt),
            "mode": mode,
            "state": RUNNING,
            "now_min": int(now_min),
            "now_ts": None if now_ts is None else float(now_ts),
            "requires_review": effective_requires_review,
            "evidence_missing": effective_evidence_missing,
            "approval_granted": approval_granted,
            "memory_deps": memory_deps,
            "resource_slot": resource_slot,
            "job": f"session-{session_id}",
            "rev": None,
            "alert_at": None,
            "target": None,
            "limit": None,
            "busy": [
                [int(start), int(end)]
                for start, end in parsed.busy_intervals
            ],
            "last_reply": None,
            "last_intent": None,
            "last_reason": None,
            "hold_token": None,
            "parsed_task": _json_safe(parsed),
            "evidence_state": self._serialize_evidence(ev),
            "plan": None,
        }
        self._save_raw(data)
        self._record(
            session_id,
            "session_started",
            {
                "session_id": session_id,
                "prompt": str(prompt),
                "mode": mode,
                "parse_mode": parse_mode,
                "state": RUNNING,
                "resource_slot": resource_slot,
                "evidence_missing": effective_evidence_missing,
                "requires_review": effective_requires_review,
                "approval_granted": approval_granted,
                "parsed_task": data["parsed_task"],
            },
        )
        if effective_evidence_missing or effective_requires_review:
            data["state"] = WAITING_USER
            decision = self._evaluate_policy(data, session_id)
            should_hold = self.policy_mode == "legacy" or (
                decision is not None
                and decision.get("action") == "HOLD"
            )
            if should_hold and resource_slot:
                self._acquire_hold(data, session_id)
            if (
                effective_evidence_missing
                and effective_requires_review
            ):
                reason = "evidence_missing_and_review_required"
            elif effective_evidence_missing:
                reason = "evidence_missing"
            else:
                reason = "review_required"
            data["last_reason"] = reason
            self._save_raw(data)
            self._record(
                session_id,
                "session_waiting_user",
                {
                    "session_id": session_id,
                    "state": WAITING_USER,
                    "reason": reason,
                    "hold_token": data.get("hold_token"),
                    "approval_granted": approval_granted,
                    "evidence_missing": effective_evidence_missing,
                    "requires_review": effective_requires_review,
                },
            )
            return self._public(data)

        data["last_reason"] = "timer_publishing"
        self._evaluate_policy(data, session_id)
        self._publish_and_apply(
            data,
            session_id=session_id,
            now_min=data["now_min"],
            now_ts=data["now_ts"],
            requires_review=effective_requires_review,
            approved=approval_granted,
        )
        return self._public(data)

    def reply_session(
        self,
        session_id,
        reply_text,
        *,
        now_min=None,
        now_ts=None,
        model_client: Any = None,
        fallback_to_local: bool | None = None,
    ) -> dict:
        session_key = str(session_id)
        data = self._load_raw(session_key)
        if data["state"] != WAITING_USER:
            return self._public(data)
        resolved_now_min = (
            int(data["now_min"])
            if now_min is None
            else int(now_min)
        )
        resolved_now_ts = (
            data.get("now_ts")
            if now_ts is None
            else float(now_ts)
        )
        data["now_min"] = resolved_now_min
        data["now_ts"] = resolved_now_ts
        raw_reply = (
            "" if reply_text is None else str(reply_text)
        )
        client = self.model_client if model_client is None else model_client
        fb = (
            self.fallback_to_local
            if fallback_to_local is None
            else bool(fallback_to_local)
        )
        parse_mode = self._parser_mode(data["mode"])
        parsed = parse_user_reply(
            reply_text,
            mode=parse_mode,
            model_client=client,
            fallback_to_local=fb,
        )
        if parsed.intent == "provide_evidence":
            self.bocpd.observe_reply(1, 0)
            n_yes = len(parsed.yes_slots)
            n_no = len(parsed.no_slots)
            if n_yes or n_no:
                self.bocpd.observe_factor(n_yes, n_no)
        elif parsed.intent in (
            "approve",
            "cancel",
            "defer",
            "update_constraint",
        ):
            self.bocpd.observe_reply(1, 0)
        self._save_bocpd()
        data["last_reply"] = raw_reply
        data["last_intent"] = parsed.intent
        self._record(
            session_key,
            "session_replied",
            {
                "session_id": session_id,
                "reply": raw_reply,
                "now_min": resolved_now_min,
                "state": data["state"],
                "intent": parsed.intent,
            },
        )
        self._record(
            session_key,
            "session_reply_parsed",
            {
                "session_id": session_id,
                "raw_text": parsed.raw_text,
                "intent": parsed.intent,
                "approved": parsed.approved,
                "yes_slots": parsed.yes_slots,
                "no_slots": parsed.no_slots,
                "new_slot": parsed.new_slot,
                "new_deadline_min": parsed.new_deadline_min,
                "earliest_required": parsed.earliest_required,
                "reason": parsed.reason,
                "now_min": resolved_now_min,
                "parse_mode": parse_mode,
            },
        )

        if parsed.intent == "empty":
            data["state"] = WAITING_USER
            data["last_reason"] = "empty_reply_no_change"
            self._save_raw(data)
            return self._public(data)

        if parsed.intent == "unknown":
            data["state"] = WAITING_USER
            data["last_reason"] = (
                "unrecognized_reply_requires_clarification"
            )
            self._save_raw(data)
            self._record(
                session_key,
                "session_waiting_user",
                {
                    "session_id": session_id,
                    "state": WAITING_USER,
                    "reason": data["last_reason"],
                    "intent": parsed.intent,
                },
            )
            return self._public(data)

        if parsed.intent == "defer":
            advice = guard(
                self._case_for_data(data),
                resolved_now_min,
                budget=64,
            )
            alert_at = int(advice.alert_at)
            data["plan"] = {
                "status": "advisory",
                "advisory": True,
                "advisory_alert_at": alert_at,
                "alert_at": alert_at,
                "guard_status": advice.status,
                "expanded": int(advice.expanded),
                "probes": int(advice.probes),
                "unknown": int(advice.unknown),
                "published": False,
            }
            data["state"] = WAITING_USER
            data["rev"] = None
            data["alert_at"] = None
            data["target"] = None
            data["limit"] = None
            data["last_reason"] = "user_deferred"
            decision = self._evaluate_policy(data, session_key)
            self._apply_policy_hold(data, session_key, decision)
            self._save_raw(data)
            self._record(
                session_key,
                "session_deferred",
                {
                    "session_id": session_id,
                    "state": WAITING_USER,
                    "alert_at": alert_at,
                    "advisory_alert_at": alert_at,
                    "intent": parsed.intent,
                    "reason": "user_deferred",
                },
            )
            return self._public(data)

        if parsed.intent == "cancel":
            hold_rolled_back = self._release_hold(data)
            rev_value = data.get("rev")
            if rev_value is not None:
                try:
                    revoke_reminder(
                        self.kernel.sink,
                        data["job"],
                        expected_rev=int(rev_value),
                        reason="user_cancelled",
                    )
                except Exception:
                    pass
            data["state"] = REVOKED
            data["approval_granted"] = False
            data["last_reason"] = "user_cancelled"
            data["rev"] = None
            data["alert_at"] = None
            data["target"] = None
            data["limit"] = None
            self._save_raw(data)
            self._record(
                session_key,
                "session_revoked",
                {
                    "session_id": session_id,
                    "state": REVOKED,
                    "reason": "user_cancelled",
                    "last_intent": parsed.intent,
                    "hold_rolled_back": bool(hold_rolled_back),
                    "holds_rolled_back": int(
                        bool(hold_rolled_back)
                    ),
                },
            )
            public = self._public(data)
            public["hold_rolled_back"] = bool(hold_rolled_back)
            public["holds_rolled_back"] = int(
                bool(hold_rolled_back)
            )
            public["revoked"] = True
            return public

        if parsed.intent in {
            "provide_evidence",
            "update_constraint",
        }:
            ev = self._evidence_from_data(data)
            for slot in parsed.yes_slots:
                try:
                    ev.record_yes(slot)
                except ValueError:
                    pass
            for slot in parsed.no_slots:
                try:
                    ev.record_no(slot)
                except ValueError:
                    pass
            if parsed.earliest_required is not None:
                ev.earliest_required = bool(
                    parsed.earliest_required
                )
            if parsed.new_slot is not None:
                new_slot = parsed.new_slot
                if new_slot != data.get("resource_slot"):
                    self._release_hold(data)
                    data["resource_slot"] = new_slot
                    self._acquire_hold(data, session_key)
                else:
                    data["resource_slot"] = new_slot
            if parsed.new_deadline_min is not None:
                parsed_task = data.get("parsed_task")
                if isinstance(parsed_task, dict):
                    updated_task = dict(parsed_task)
                    updated_task["deadline_min"] = int(
                        parsed.new_deadline_min
                    )
                    updated_goals: list[dict] = []
                    for goal in parsed_task.get("goals", []):
                        if isinstance(goal, dict):
                            updated_goal = dict(goal)
                            updated_goal["deadline"] = int(
                                parsed.new_deadline_min
                            )
                            updated_goals.append(updated_goal)
                    updated_task["goals"] = updated_goals
                    data["parsed_task"] = updated_task
            data["evidence_state"] = self._serialize_evidence(ev)
            ok, cert_slot, cert_reason = ev.has_certificate()
            data["evidence_missing"] = not bool(ok)
            if parsed.approved and not data["requires_review"]:
                data["approval_granted"] = True
            if data["evidence_missing"]:
                data["state"] = WAITING_USER
                data["last_reason"] = cert_reason
                decision = self._evaluate_policy(data, session_key)
                self._apply_policy_hold(data, session_key, decision)
                self._save_raw(data)
                self._record(
                    session_key,
                    "session_waiting_user",
                    {
                        "session_id": session_id,
                        "state": WAITING_USER,
                        "reason": cert_reason,
                        "last_reason": cert_reason,
                        "evidence_missing": True,
                        "certificate_ok": False,
                        "cert_slot": cert_slot,
                        "cert_reason": cert_reason,
                        "intent": parsed.intent,
                    },
                )
                return self._public(data)
            if (
                data["requires_review"]
                and not data["approval_granted"]
            ):
                data["state"] = WAITING_USER
                data["last_reason"] = "review_required"
                decision = self._evaluate_policy(data, session_key)
                self._apply_policy_hold(data, session_key, decision)
                self._save_raw(data)
                self._record(
                    session_key,
                    "session_waiting_user",
                    {
                        "session_id": session_id,
                        "state": WAITING_USER,
                        "reason": "review_required",
                        "last_reason": "review_required",
                        "evidence_missing": False,
                        "certificate_ok": True,
                        "cert_slot": cert_slot,
                        "cert_reason": cert_reason,
                        "intent": parsed.intent,
                    },
                )
                return self._public(data)
            data["last_reason"] = "certificate_satisfied"
            self._evaluate_policy(data, session_key)
            self._publish_and_apply(
                data,
                session_id=session_key,
                now_min=resolved_now_min,
                now_ts=resolved_now_ts,
                scene="resume",
                requires_review=bool(data["requires_review"]),
                approved=True,
            )
            return self._public(data)

        if parsed.intent == "approve":
            data["approval_granted"] = True
            data["requires_review"] = False
            if data["evidence_missing"]:
                data["state"] = WAITING_USER
                data["last_reason"] = "approved_but_evidence_missing"
                decision = self._evaluate_policy(data, session_key)
                self._apply_policy_hold(data, session_key, decision)
                self._save_raw(data)
                self._record(
                    session_key,
                    "session_waiting_user",
                    {
                        "session_id": session_id,
                        "state": WAITING_USER,
                        "reason": "approved_but_evidence_missing",
                        "last_reason": (
                            "approved_but_evidence_missing"
                        ),
                        "evidence_missing": True,
                        "approval_granted": True,
                        "intent": parsed.intent,
                    },
                )
                return self._public(data)
            data["last_reason"] = "approved_and_published"
            self._evaluate_policy(data, session_key)
            self._publish_and_apply(
                data,
                session_id=session_key,
                now_min=resolved_now_min,
                now_ts=resolved_now_ts,
                scene="resume",
                requires_review=False,
                approved=True,
            )
            return self._public(data)

        data["state"] = WAITING_USER
        data["last_reason"] = (
            "unrecognized_reply_requires_clarification"
        )
        self._save_raw(data)
        return self._public(data)

    def inject_event(
        self,
        session_id,
        event_dict,
        *,
        now_min=None,
        now_ts=None,
    ) -> dict:
        data = self._load_raw(str(session_id))
        if not isinstance(event_dict, dict):
            raise ValueError("event_dict must be a dict")
        event = dict(event_dict)
        kind = str(event.get("kind", "reschedule"))
        resolved_now_min = (
            int(data["now_min"])
            if now_min is None
            else int(now_min)
        )
        resolved_now_ts = (
            data.get("now_ts")
            if now_ts is None
            else float(now_ts)
        )
        data["now_min"] = resolved_now_min
        data["now_ts"] = resolved_now_ts
        busy = list(data.get("busy") or [])
        start = event.get("start", event.get("start_min"))
        end = event.get("end", event.get("end_min"))
        if start is not None and end is not None:
            start_i, end_i = int(start), int(end)
            if start_i < end_i:
                busy.append([start_i, end_i])
        for interval in event.get("busy", ()) or ():
            if (
                isinstance(interval, (list, tuple))
                and len(interval) == 2
            ):
                a, b = int(interval[0]), int(interval[1])
                if a < b:
                    busy.append([a, b])
        data["busy"] = busy
        if kind in ("slot_taken", "contention", "reschedule"):
            self.bocpd.observe_contention(1, 0)
        elif kind in ("slot_survived", "quiet_tick"):
            self.bocpd.observe_contention(0, 1)
        elif kind == "reply_timeout":
            self.bocpd.observe_reply(0, 1)
        elif kind == "fact_invalidated":
            self.bocpd.observe_invalidation(1, 0)
            if data.get("hold_token"):
                self._release_hold(data)
        self._save_bocpd()
        if data["state"] in (REVOKED, COMMITTED):
            return self._public(data)
        if data["state"] == WAITING_USER:
            decision = self._evaluate_policy(data, str(session_id))
            if kind != "fact_invalidated":
                self._apply_policy_hold(data, str(session_id), decision)
            elif (
                decision is not None
                and decision.get("action") == "RELEASE"
                and data.get("hold_token")
            ):
                self._release_hold(data)
            self._save_raw(data)
            self._record(
                str(session_id),
                "session_event",
                {
                    "session_id": session_id,
                    "kind": kind,
                    "busy": busy,
                    "state": data["state"],
                },
            )
            return self._public(data)

        previous = None
        if data.get("rev") is not None:
            previous = Alarm(
                data["job"],
                int(data["rev"]),
                int(data["alert_at"]),
                int(data["limit"]),
            )
        self._publish_and_apply(
            data,
            session_id=str(session_id),
            now_min=resolved_now_min,
            now_ts=resolved_now_ts,
            previous=previous,
            scene=kind,
        )
        self._record(
            str(session_id),
            "session_event",
            {
                "session_id": session_id,
                "kind": kind,
                "busy": busy,
                "state": data["state"],
                "rev": data.get("rev"),
                "alert_at": data.get("alert_at"),
            },
        )
        return self._public(data)

    def retract_session_memory(
        self,
        session_id,
        episode_id,
        reason: str = "retracted",
        now_ts=None,
    ) -> dict:
        data = self._load_raw(str(session_id))
        self.bocpd.observe_invalidation(1, 0)
        self._save_bocpd()
        kernel_result = self.kernel.retract_memory(
            str(episode_id),
            reason=reason,
            now_ts=now_ts,
        )
        invalidated = kernel_result.get("invalidated", [])
        invalidated_jobs = {
            item.get("job")
            for item in invalidated
            if isinstance(item, dict)
        }
        deps = data.get("memory_deps")
        dependent = (
            str(episode_id) in _extract_episode_ids(deps)
            or data["job"] in invalidated_jobs
        )
        revoked = False
        hold_rolled_back = False
        if dependent:
            hold_rolled_back = self._release_hold(data)
            data["state"] = REVOKED
            data["approval_granted"] = False
            revoked = True
            self._save_raw(data)
            self._record(
                str(session_id),
                "session_revoked",
                {
                    "session_id": session_id,
                    "state": REVOKED,
                    "episode_id": str(episode_id),
                    "reason": reason,
                    "invalidated": invalidated,
                    "hold_rolled_back": bool(
                        hold_rolled_back
                    ),
                    "holds_rolled_back": int(
                        bool(hold_rolled_back)
                    ),
                },
            )
        else:
            self._record(
                str(session_id),
                "memory_retracted_elsewhere",
                {
                    "session_id": session_id,
                    "episode_id": str(episode_id),
                    "reason": reason,
                },
            )
        public = self._public(data)
        public["retraction"] = _json_safe(kernel_result)
        public["invalidated"] = _json_safe(invalidated)
        public["revoked"] = revoked
        public["hold_rolled_back"] = bool(hold_rolled_back)
        public["holds_rolled_back"] = int(
            bool(hold_rolled_back)
        )
        return public

    def tick_session(
        self,
        session_id,
        at_min,
        *,
        fail_worker=None,
        now_ts=None,
    ) -> dict:
        data = self._load_raw(str(session_id))
        old_state = data["state"]
        if old_state in (REVOKED, WAITING_USER):
            results: list[dict[str, Any]] = []
        else:
            results = self.kernel.tick(
                int(at_min),
                fail_worker=fail_worker,
                now_ts=now_ts,
            )
        receipts = self._receipts(data["job"])
        if old_state == REVOKED:
            new_state = REVOKED
        elif old_state == WAITING_USER:
            new_state = WAITING_USER
        elif old_state == COMMITTED:
            new_state = COMMITTED
        elif receipts and old_state in (
            WAITING_TIMER,
            RESUMED,
        ):
            new_state = COMMITTED
        else:
            new_state = old_state
        transitioned = new_state != old_state
        data["state"] = new_state
        self._save_raw(data)
        self._record(
            str(session_id),
            "session_tick",
            {
                "session_id": session_id,
                "at_min": int(at_min),
                "fail_worker": fail_worker,
                "state": new_state,
                "executed_count": len(receipts),
                "tick_results": _json_safe(results),
                "last_intent": data.get("last_intent"),
                "last_reason": data.get("last_reason"),
            },
        )
        if transitioned and new_state == COMMITTED:
            self.bocpd.observe_contention(0, 1)
            self.bocpd.observe_invalidation(0, 1)
            self._save_bocpd()
            self._record(
                str(session_id),
                "session_committed",
                {
                    "session_id": session_id,
                    "state": COMMITTED,
                    "rev": data.get("rev"),
                    "receipts": receipts,
                },
            )
        public = self._public(data)
        public["tick_results"] = _json_safe(results)
        public["executed_count"] = len(receipts)
        return public

    def get_session(self, session_id) -> dict:
        data = self._load_raw(str(session_id))
        return self._public(data)

    def get_trace(self, session_id):
        path = self._trace_path(str(session_id))
        if not path.is_file():
            return []
        return read_trace(path)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.kernel.close()
        finally:
            self._traces.clear()

    def __enter__(self) -> "SessionManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    "SessionState",
    "CREATED",
    "RUNNING",
    "WAITING_USER",
    "WAITING_TIMER",
    "RESUMED",
    "COMMITTED",
    "REVOKED",
    "FAILED",
    "SessionManager",
]
