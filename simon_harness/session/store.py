"""Durable SQLite session lifecycle manager with restart recovery."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from contextlib import closing, contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

from ..planner import Case, Goal
from ..runtime import Alarm, HarnessKernel
from ..trace.recorder import TraceRecorder, format_trace, read_trace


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


class SessionManager:
    """Durable interactions over HarnessKernel and per-session trace files."""

    def __init__(self, root_dir) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.kernel_root = self.root / "kernel"
        self.sessions_db = self.root / "sessions.sqlite"
        self.db_path = self.sessions_db
        self.traces_dir = self.root / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.kernel = HarnessKernel(self.kernel_root)
        self._traces: dict[str, TraceRecorder] = {}
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with closing(sqlite3.connect(self.sessions_db)) as conn:
            try:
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
                            plan_json TEXT
                        );
                        CREATE TABLE IF NOT EXISTS meta(
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        );
                        """
                    )
            finally:
                pass

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.sessions_db)) as conn:
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                pass

    @staticmethod
    def _case_for_busy(busy) -> Case:
        goals = (
            Goal("primary", 300, 10, 20, 30, 100, 5),
            Goal("followup", 360, 10, 15, 25, 60, 4),
        )
        intervals = []
        for item in busy or ():
            if isinstance(item, (list, tuple)) and len(item) == 2:
                intervals.append((int(item[0]), int(item[1])))
        return Case(goals, tuple(intervals), 0)

    def _load_raw(self, session_id: str) -> dict[str, Any]:
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown session: {session_id}")
        data = dict(row)
        data["requires_review"] = bool(data["requires_review"])
        data["evidence_missing"] = bool(data["evidence_missing"])
        data["memory_deps"] = json.loads(
            data.pop("memory_deps_json") or "null"
        )
        data["busy"] = json.loads(data.pop("busy_json") or "[]")
        data["plan"] = json.loads(data.pop("plan_json") or "null")
        data["limit"] = data.pop("limit_min")
        return data

    def _save_raw(self, data: dict[str, Any]) -> None:
        with self._db() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions(
                    session_id, prompt, mode, state, now_min, now_ts,
                    requires_review, evidence_missing, memory_deps_json,
                    resource_slot, job, rev, alert_at, target, limit_min,
                    busy_json, last_reply, plan_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["session_id"],
                    data["prompt"],
                    data["mode"],
                    str(data["state"]),
                    int(data["now_min"]),
                    data["now_ts"],
                    int(bool(data["requires_review"])),
                    int(bool(data["evidence_missing"])),
                    json.dumps(
                        data["memory_deps"],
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
                ),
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

    def _public(self, data: dict[str, Any]) -> dict[str, Any]:
        receipts = self._receipts(data["job"])
        state = _state(data["state"])
        published = bool(
            data.get("rev") is not None
            and data["state"]
            not in (WAITING_USER, FAILED, CREATED, RUNNING)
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
            else None
        )
        return {
            "session_id": data["session_id"],
            "prompt": data["prompt"],
            "mode": data["mode"],
            "state": state,
            "status": state,
            "now_min": data["now_min"],
            "now_ts": data.get("now_ts"),
            "requires_review": bool(data.get("requires_review")),
            "evidence_missing": bool(data.get("evidence_missing")),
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
        }

    def _publish(
        self,
        data: dict[str, Any],
        *,
        now_min: int,
        now_ts,
        previous: Alarm | None = None,
        scene: str = "routine",
    ) -> dict[str, Any]:
        case = self._case_for_busy(data.get("busy") or ())
        return self.kernel.submit_plan(
            data["job"],
            case,
            int(now_min),
            scene=scene,
            domain="general",
            budget=64,
            requires_review=False,
            approved=True,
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
            alert_at = int(result.get("alert_at", result.get("target", 0)))
            data["alert_at"] = alert_at
            data["target"] = alert_at
            data["limit"] = alert_at
            data["state"] = WAITING_TIMER
        elif result.get("status") == "memory_invalid":
            data["state"] = REVOKED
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

    def start_session(
        self,
        prompt,
        *,
        session_id=None,
        mode: str = "mock",
        now_min: int = 0,
        now_ts=None,
        requires_review: bool = False,
        memory_deps=None,
        evidence_missing: bool = False,
        resource_slot: str = "slot-1030",
    ) -> dict:
        if mode not in ("mock", "live"):
            raise ValueError("mode must be 'mock' or 'live'")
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
                raise ValueError(f"session already exists: {session_id}")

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

        data = {
            "session_id": session_id,
            "prompt": str(prompt),
            "mode": mode,
            "state": RUNNING,
            "now_min": int(now_min),
            "now_ts": None if now_ts is None else float(now_ts),
            "requires_review": bool(requires_review),
            "evidence_missing": bool(evidence_missing),
            "memory_deps": memory_deps,
            "resource_slot": resource_slot,
            "job": f"session-{session_id}",
            "rev": None,
            "alert_at": None,
            "target": None,
            "limit": None,
            "busy": [],
            "last_reply": None,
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
                "state": RUNNING,
                "resource_slot": resource_slot,
                "evidence_missing": bool(evidence_missing),
                "requires_review": bool(requires_review),
            },
        )
        if evidence_missing or requires_review:
            data["state"] = WAITING_USER
            self._save_raw(data)
            reason = (
                "evidence_missing" if evidence_missing else "review_required"
            )
            self._record(
                session_id,
                "session_waiting_user",
                {
                    "session_id": session_id,
                    "state": WAITING_USER,
                    "reason": reason,
                },
            )
            return self._public(data)

        result = self._publish(
            data,
            now_min=data["now_min"],
            now_ts=data["now_ts"],
        )
        self._apply_plan_result(data, result, session_id=session_id)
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
        return self._public(data)

    def reply_session(
        self,
        session_id,
        reply_text,
        *,
        now_min=None,
        now_ts=None,
    ) -> dict:
        data = self._load_raw(str(session_id))
        if data["state"] != WAITING_USER:
            return self._public(data)
        resolved_now_min = (
            int(data["now_min"]) if now_min is None else int(now_min)
        )
        resolved_now_ts = (
            data.get("now_ts") if now_ts is None else float(now_ts)
        )
        data["now_min"] = resolved_now_min
        data["now_ts"] = resolved_now_ts
        data["last_reply"] = str(reply_text)
        data["state"] = RESUMED
        self._save_raw(data)
        self._record(
            str(session_id),
            "session_replied",
            {
                "session_id": session_id,
                "reply": str(reply_text),
                "now_min": resolved_now_min,
                "state": RESUMED,
            },
        )
        try:
            result = self._publish(
                data,
                now_min=resolved_now_min,
                now_ts=resolved_now_ts,
                scene="resume",
            )
        except Exception as exc:
            data["state"] = FAILED
            data["plan"] = {
                "status": "error",
                "error": str(exc) or type(exc).__name__,
            }
            self._save_raw(data)
            self._record(
                str(session_id),
                "session_failed",
                {
                    "session_id": session_id,
                    "state": FAILED,
                    "error": str(exc) or type(exc).__name__,
                },
            )
            return self._public(data)
        self._apply_plan_result(
            data, result, session_id=str(session_id)
        )
        self._save_raw(data)
        if data["state"] == WAITING_TIMER:
            self._record(
                str(session_id),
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
            int(data["now_min"]) if now_min is None else int(now_min)
        )
        resolved_now_ts = (
            data.get("now_ts") if now_ts is None else float(now_ts)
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
        if data["state"] == WAITING_USER:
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
        try:
            result = self._publish(
                data,
                now_min=resolved_now_min,
                now_ts=resolved_now_ts,
                previous=previous,
                scene=kind,
            )
        except Exception as exc:
            data["state"] = FAILED
            data["plan"] = {
                "status": "error",
                "error": str(exc) or type(exc).__name__,
            }
            self._save_raw(data)
            self._record(
                str(session_id),
                "session_failed",
                {
                    "session_id": session_id,
                    "state": FAILED,
                    "error": str(exc) or type(exc).__name__,
                },
            )
            return self._public(data)
        self._apply_plan_result(
            data, result, session_id=str(session_id)
        )
        self._save_raw(data)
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
        if data["state"] == WAITING_TIMER:
            self._record(
                str(session_id),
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
        return self._public(data)

    def retract_session_memory(
        self,
        session_id,
        episode_id,
        reason: str = "retracted",
        now_ts=None,
    ) -> dict:
        data = self._load_raw(str(session_id))
        kernel_result = self.kernel.retract_memory(
            str(episode_id),
            reason=reason,
            now_ts=now_ts,
        )
        invalidated = kernel_result.get("invalidated", [])
        invalidated_jobs = {
            item.get("job") for item in invalidated if isinstance(item, dict)
        }
        deps = data.get("memory_deps")
        dependent = (
            str(episode_id) in _extract_episode_ids(deps)
            or data["job"] in invalidated_jobs
        )
        revoked = False
        if dependent:
            data["state"] = REVOKED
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
        results = self.kernel.tick(
            int(at_min),
            fail_worker=fail_worker,
            now_ts=now_ts,
        )
        receipts = self._receipts(data["job"])
        old_state = data["state"]
        if old_state == REVOKED:
            new_state = REVOKED
        elif old_state == COMMITTED:
            new_state = COMMITTED
        elif receipts and old_state in (WAITING_TIMER, RESUMED):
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
            },
        )
        if transitioned and new_state == COMMITTED:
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
