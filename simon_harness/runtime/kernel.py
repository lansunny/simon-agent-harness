"""Unified four-layer event-sourced harness kernel."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ..memory import ContextBudgeter, ExperienceWiki
from ..planner import (
    Plan,
    guard,
    select_safe_voi as planner_select_safe_voi,
)
from ..verify import (
    check_slot_against_spec,
    solve_spec,
    validate_spec,
    verify as verify_proposal,
)
from .handoff import (
    Alarm,
    ConflictError,
    LocalPair,
    db,
    effects,
    invalidate_by_memory,
    publish_reminder,
)
from .resilience import BudgetMeter, CircuitBreaker

KERNEL_SCHEMA = """
CREATE TABLE IF NOT EXISTS event_log(
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE,
    kind TEXT NOT NULL,
    at REAL,
    payload_json TEXT,
    result_json TEXT
);
CREATE TABLE IF NOT EXISTS consumed_events(
    event_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    result_json TEXT
);
CREATE TABLE IF NOT EXISTS intents(
    job TEXT NOT NULL,
    rev INTEGER NOT NULL,
    status TEXT NOT NULL,
    alert_at INTEGER NOT NULL,
    guard_status TEXT NOT NULL,
    exact INTEGER NOT NULL,
    expanded INTEGER NOT NULL,
    witness_json TEXT,
    memory_deps_json TEXT NOT NULL,
    previous_json TEXT,
    scene TEXT,
    domain TEXT,
    result_json TEXT,
    created_at REAL,
    updated_at REAL,
    PRIMARY KEY(job, rev)
);
"""


def _json_default(value: Any) -> Any:
    if isinstance(value, Plan):
        return {
            "__plan__": True,
            "approvals": list(value.approvals),
            "executions": list(value.executions),
            "local": sorted(value.local),
        }
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if hasattr(value, "__dataclass_fields__"):
        try:
            return dataclasses.asdict(value)
        except Exception:
            pass
    return str(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )


def _restore_plans(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get("__plan__"):
            return Plan(
                tuple(value.get("approvals", ())),
                tuple(value.get("executions", ())),
                frozenset(value.get("local", ())),
            )
        return {key: _restore_plans(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_plans(item) for item in value]
    return value


def _plan_marker(plan: Plan | None) -> Any:
    if plan is None:
        return None
    return {
        "__plan__": True,
        "approvals": list(plan.approvals),
        "executions": list(plan.executions),
        "local": sorted(plan.local),
    }


def _decode_plan_marker(value: Any) -> Plan | None:
    if not isinstance(value, dict) or not value.get("__plan__"):
        return None
    return Plan(
        tuple(value.get("approvals", ())),
        tuple(value.get("executions", ())),
        frozenset(value.get("local", ())),
    )


def _previous_dict(previous: Alarm | None) -> dict[str, Any] | None:
    if previous is None:
        return None
    if isinstance(previous, Alarm):
        return {
            "job": previous.job,
            "rev": previous.rev,
            "target": previous.target,
            "limit": previous.limit,
            "memory_deps": previous.memory_deps,
        }
    if isinstance(previous, dict):
        return previous
    raise ValueError("previous must be an Alarm, dict, or None")


def _alarm_from_previous(data: Any) -> Alarm | None:
    if not data:
        return None
    if isinstance(data, Alarm):
        return data
    if isinstance(data, dict):
        return Alarm(
            data["job"],
            int(data["rev"]),
            int(data["target"]),
            int(data["limit"]),
            data.get("memory_deps", ()),
        )
    raise ValueError("invalid previous alarm payload")


class HarnessKernel:
    """Event-sourced integration of memory, verify, planner, and runtime."""

    def __init__(self, root_dir: Any, *, context_budget: int = 512) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.root / "memory.sqlite"
        self.kernel_path = self.root / "kernel.sqlite"
        self.wiki = ExperienceWiki(str(self.memory_path))
        self.budgeter = ContextBudgeter(context_budget)
        self.context_budget = context_budget
        self.pair = LocalPair(self.root)
        self.sink = self.pair.sink
        self.breaker = CircuitBreaker()
        self.meter = BudgetMeter()
        self._closed = False
        with db(self.kernel_path) as conn:
            conn.executescript(KERNEL_SCHEMA)

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    @property
    def last_seq(self) -> int:
        with db(self.kernel_path) as conn:
            row = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM event_log").fetchone()
        return int(row[0])

    def consumed_event_ids(self) -> list[str]:
        with db(self.kernel_path) as conn:
            rows = conn.execute(
                "SELECT event_id FROM consumed_events ORDER BY seq"
            ).fetchall()
        return [row[0] for row in rows]

    def _lookup_event(self, event_id: str | None) -> Any | None:
        if event_id is None:
            return None
        with db(self.kernel_path) as conn:
            row = conn.execute(
                "SELECT result_json FROM consumed_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return _restore_plans(json.loads(row[0]))

    def _log_event(
        self,
        event_id: str | None,
        kind: str,
        at: Any,
        payload: Any,
        result: Any,
    ) -> int:
        payload_json = _json_dumps(payload)
        result_json = _json_dumps(result)
        with db(self.kernel_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                "INSERT INTO event_log(event_id, kind, at, payload_json, result_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (event_id, kind, at, payload_json, result_json),
            )
            seq = int(cursor.lastrowid)
            if event_id is not None:
                conn.execute(
                    "INSERT OR REPLACE INTO consumed_events(event_id, seq, kind, result_json) "
                    "VALUES (?, ?, ?, ?)",
                    (event_id, seq, kind, result_json),
                )
            return seq

    def _memory_validator(self, now_ts: float | None):
        def validate(deps: Any) -> tuple[bool, list[str]]:
            if not deps:
                return True, []
            try:
                ok, reasons = self.wiki.validate_dependencies(deps, now_ts=now_ts)
                return bool(ok), list(reasons)
            except Exception as exc:
                return False, [f"memory_validator_error:{exc}"]

        return validate

    def _next_rev(self, job: str) -> int:
        with db(self.kernel_path) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(rev), 0) FROM intents WHERE job = ?",
                (job,),
            ).fetchone()
        max_rev = int(row[0]) if row else 0
        with db(self.sink) as conn:
            current = conn.execute(
                "SELECT rev FROM current WHERE job = ?", (job,)
            ).fetchone()
        if current is not None:
            max_rev = max(max_rev, int(current[0]))
        return max_rev + 1

    def _intent_row(self, job: str, rev: int):
        with db(self.kernel_path) as conn:
            return conn.execute(
                "SELECT job, rev, status, alert_at, guard_status, exact, expanded, "
                "witness_json, memory_deps_json, previous_json, scene, domain, result_json "
                "FROM intents WHERE job = ? AND rev = ?",
                (job, int(rev)),
            ).fetchone()

    def _save_intent(
        self,
        *,
        job: str,
        rev: int,
        status: str,
        alert_at: int,
        guard_status: str,
        exact: bool,
        expanded: int,
        witness: Plan | None,
        memory_deps_json: str,
        previous_json: str | None,
        scene: str,
        domain: str,
        result: Any,
        now_ts: float | None = None,
    ) -> None:
        stamp = float(now_ts) if now_ts is not None else time.time()
        with db(self.kernel_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT created_at FROM intents WHERE job = ? AND rev = ?",
                (job, int(rev)),
            ).fetchone()
            created = existing[0] if existing is not None else stamp
            conn.execute(
                "INSERT OR REPLACE INTO intents("
                "job, rev, status, alert_at, guard_status, exact, expanded, "
                "witness_json, memory_deps_json, previous_json, scene, domain, "
                "result_json, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job,
                    int(rev),
                    status,
                    int(alert_at),
                    guard_status,
                    int(bool(exact)),
                    int(expanded),
                    _json_dumps(_plan_marker(witness)),
                    memory_deps_json,
                    previous_json,
                    scene,
                    domain,
                    _json_dumps(result),
                    created,
                    stamp,
                ),
            )

    def _sink_matches_previous(
        self, job: str, previous: Alarm | None
    ) -> tuple[bool, str]:
        with db(self.sink) as conn:
            current = conn.execute(
                "SELECT rev, target, lim, active FROM current WHERE job = ?",
                (job,),
            ).fetchone()
            delivered = conn.execute(
                "SELECT 1 FROM effects WHERE job = ? LIMIT 1", (job,)
            ).fetchone()
        if delivered is not None:
            return False, "effect already delivered"
        if previous is None:
            if current is not None:
                return False, "job already has a current alarm"
            return True, ""
        if current is None:
            return False, "missing predecessor current alarm"
        if int(current[3]) != 1:
            return False, "current alarm has been revoked"
        if (
            int(current[0]) != previous.rev
            or int(current[1]) != previous.target
            or int(current[2]) != previous.limit
        ):
            return False, "previous does not match active current alarm"
        return True, ""

    # ------------------------------------------------------------------
    # Kernel operations
    # ------------------------------------------------------------------
    def submit_plan(
        self,
        job: str,
        case: Any,
        now_min: int,
        *,
        scene: str = "routine",
        domain: str = "general",
        budget: int = 64,
        requires_review: bool = False,
        approved: bool = False,
        memory_deps: Any = None,
        scope: Any = None,
        previous: Alarm | None = None,
        now_ts: float | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("HarnessKernel is closed")
        if scope is not None:
            scope.check()
        deps_payload = memory_deps if memory_deps is not None else []
        request_payload = {
            "job": str(job),
            "now_min": now_min,
            "scene": scene,
            "domain": domain,
            "budget": budget,
            "requires_review": bool(requires_review),
            "approved": bool(approved),
            "memory_deps": deps_payload,
            "previous": _previous_dict(previous),
            "case": dataclasses.asdict(case)
            if dataclasses.is_dataclass(case)
            else case,
            "now_ts": now_ts,
        }
        if event_id is None:
            digest = hashlib.sha256(
                _json_dumps(request_payload).encode("utf-8")
            ).hexdigest()[:32]
            event_id = f"submit:{job}:{digest}"
        cached = self._lookup_event(event_id)
        if cached is not None:
            if isinstance(cached, dict):
                cached = dict(cached)
                cached["duplicate"] = True
            return cached

        if memory_deps is not None:
            memory_ok, memory_reasons = self.wiki.validate_dependencies(
                memory_deps, now_ts=now_ts
            )
            if not memory_ok:
                result = {
                    "job": job,
                    "rev": None,
                    "status": "memory_invalid",
                    "reasons": list(memory_reasons),
                    "published": False,
                    "requires_review": bool(requires_review),
                    "approved": False,
                    "memory_valid": False,
                    "duplicate": False,
                }
                self._log_event(
                    event_id,
                    "submit",
                    now_min,
                    request_payload,
                    result,
                )
                return result

        advice = guard(case, now_min, budget)
        alert_at = int(advice.alert_at)
        guard_status = str(advice.status)
        exact = bool(advice.exact)
        expanded = int(advice.expanded)
        witness = advice.witness
        rev = self._next_rev(job)
        memory_deps_json = _json_dumps(deps_payload)
        previous_payload = _previous_dict(previous)
        previous_json = (
            _json_dumps(previous_payload)
            if previous_payload is not None
            else None
        )

        if requires_review and not approved:
            result = {
                "job": job,
                "rev": rev,
                "status": "awaiting_review",
                "guard_status": guard_status,
                "alert_at": alert_at,
                "target": alert_at,
                "exact": exact,
                "expanded": expanded,
                "published": False,
                "requires_review": True,
                "approved": False,
                "memory_valid": True,
                "duplicate": False,
                "witness": witness,
            }
            self._save_intent(
                job=job,
                rev=rev,
                status="awaiting_review",
                alert_at=alert_at,
                guard_status=guard_status,
                exact=exact,
                expanded=expanded,
                witness=witness,
                memory_deps_json=memory_deps_json,
                previous_json=previous_json,
                scene=scene,
                domain=domain,
                result=result,
                now_ts=now_ts,
            )
            self._log_event(
                event_id, "submit", now_min, request_payload, result
            )
            return result

        alarm = Alarm(
            job,
            rev,
            alert_at,
            alert_at,
            memory_deps=memory_deps if memory_deps is not None else (),
        )
        acks = self.pair.arm(alarm)
        try:
            publish_reminder(
                self.sink,
                alarm,
                previous=previous,
                memory_validator=self._memory_validator(now_ts),
            )
        except ConflictError as exc:
            message = str(exc)
            if "memory dependencies invalid" in message:
                result = {
                    "job": job,
                    "rev": rev,
                    "status": "memory_invalid",
                    "guard_status": guard_status,
                    "alert_at": alert_at,
                    "reasons": [message],
                    "published": False,
                    "requires_review": bool(requires_review),
                    "approved": False,
                    "memory_valid": False,
                    "duplicate": False,
                    "witness": witness,
                }
                self._log_event(
                    event_id, "submit", now_min, request_payload, result
                )
                return result
            raise

        result = {
            "job": job,
            "rev": rev,
            "status": guard_status,
            "guard_status": guard_status,
            "alert_at": alert_at,
            "target": alert_at,
            "exact": exact,
            "expanded": expanded,
            "published": True,
            "requires_review": bool(requires_review),
            "approved": bool(approved or not requires_review),
            "memory_valid": True,
            "duplicate": False,
            "acks": acks,
            "witness": witness,
        }
        self._save_intent(
            job=job,
            rev=rev,
            status="published",
            alert_at=alert_at,
            guard_status=guard_status,
            exact=exact,
            expanded=expanded,
            witness=witness,
            memory_deps_json=memory_deps_json,
            previous_json=previous_json,
            scene=scene,
            domain=domain,
            result=result,
            now_ts=now_ts,
        )
        self._log_event(event_id, "submit", now_min, request_payload, result)
        return result

    def approve_plan(
        self,
        job: str,
        rev: int,
        now_ts: float | None = None,
        *,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("HarnessKernel is closed")
        if event_id is None:
            payload = {"job": job, "rev": int(rev), "now_ts": now_ts}
            digest = hashlib.sha256(
                _json_dumps(payload).encode("utf-8")
            ).hexdigest()[:32]
            event_id = f"approve:{job}:{rev}:{digest}"
        cached = self._lookup_event(event_id)
        if cached is not None:
            if isinstance(cached, dict):
                cached = dict(cached)
                cached["duplicate"] = True
            return cached

        row = self._intent_row(job, rev)
        if row is None:
            return {
                "job": job,
                "rev": int(rev),
                "status": "missing",
                "published": False,
                "approved": False,
                "duplicate": False,
            }
        (
            job_value,
            rev_value,
            status_value,
            alert_at,
            guard_status,
            exact,
            expanded,
            witness_json,
            memory_deps_json,
            previous_json,
            scene,
            domain,
            result_json,
        ) = row
        if status_value != "awaiting_review":
            if result_json:
                result = _restore_plans(json.loads(result_json))
                if isinstance(result, dict):
                    result = dict(result)
                    result["duplicate"] = status_value in (
                        "published",
                        "memory_invalid",
                        "stale_revision",
                    )
                return result
            return {
                "job": job,
                "rev": int(rev),
                "status": status_value,
                "published": status_value == "published",
                "approved": status_value == "published",
                "duplicate": True,
            }

        memory_deps = (
            _restore_plans(json.loads(memory_deps_json))
            if memory_deps_json
            else []
        )
        witness = (
            _decode_plan_marker(json.loads(witness_json))
            if witness_json
            else None
        )
        previous = _alarm_from_previous(
            json.loads(previous_json) if previous_json else None
        )
        memory_ok, memory_reasons = self.wiki.validate_dependencies(
            memory_deps, now_ts=now_ts
        )
        if not memory_ok:
            result = {
                "job": job,
                "rev": int(rev),
                "status": "memory_invalid",
                "reasons": list(memory_reasons),
                "published": False,
                "approved": False,
                "memory_valid": False,
                "duplicate": False,
                "alert_at": int(alert_at),
            }
            self._save_intent(
                job=job,
                rev=int(rev),
                status="memory_invalid",
                alert_at=int(alert_at),
                guard_status=str(guard_status),
                exact=bool(exact),
                expanded=int(expanded),
                witness=witness,
                memory_deps_json=memory_deps_json,
                previous_json=previous_json,
                scene=scene or "",
                domain=domain or "",
                result=result,
                now_ts=now_ts,
            )
            self._log_event(
                event_id,
                "approve",
                now_ts if now_ts is not None else 0,
                {"job": job, "rev": int(rev)},
                result,
            )
            return result

        sink_ok, sink_reason = self._sink_matches_previous(job, previous)
        if not sink_ok:
            result = {
                "job": job,
                "rev": int(rev),
                "status": "stale_revision",
                "reasons": [sink_reason],
                "published": False,
                "approved": False,
                "duplicate": False,
                "alert_at": int(alert_at),
            }
            self._save_intent(
                job=job,
                rev=int(rev),
                status="stale_revision",
                alert_at=int(alert_at),
                guard_status=str(guard_status),
                exact=bool(exact),
                expanded=int(expanded),
                witness=witness,
                memory_deps_json=memory_deps_json,
                previous_json=previous_json,
                scene=scene or "",
                domain=domain or "",
                result=result,
                now_ts=now_ts,
            )
            self._log_event(
                event_id,
                "approve",
                now_ts if now_ts is not None else 0,
                {"job": job, "rev": int(rev)},
                result,
            )
            return result

        alarm = Alarm(
            job,
            int(rev),
            int(alert_at),
            int(alert_at),
            memory_deps=memory_deps if memory_deps else (),
        )
        acks = self.pair.arm(alarm)
        try:
            publish_reminder(
                self.sink,
                alarm,
                previous=previous,
                memory_validator=self._memory_validator(now_ts),
            )
        except ConflictError as exc:
            message = str(exc)
            if "memory dependencies invalid" in message:
                result = {
                    "job": job,
                    "rev": int(rev),
                    "status": "memory_invalid",
                    "reasons": [message],
                    "published": False,
                    "approved": False,
                    "memory_valid": False,
                    "duplicate": False,
                    "alert_at": int(alert_at),
                }
                status = "memory_invalid"
            else:
                result = {
                    "job": job,
                    "rev": int(rev),
                    "status": "stale_revision",
                    "reasons": [message],
                    "published": False,
                    "approved": False,
                    "duplicate": False,
                    "alert_at": int(alert_at),
                }
                status = "stale_revision"
            self._save_intent(
                job=job,
                rev=int(rev),
                status=status,
                alert_at=int(alert_at),
                guard_status=str(guard_status),
                exact=bool(exact),
                expanded=int(expanded),
                witness=witness,
                memory_deps_json=memory_deps_json,
                previous_json=previous_json,
                scene=scene or "",
                domain=domain or "",
                result=result,
                now_ts=now_ts,
            )
            self._log_event(
                event_id,
                "approve",
                now_ts if now_ts is not None else 0,
                {"job": job, "rev": int(rev)},
                result,
            )
            return result

        result = {
            "job": job,
            "rev": int(rev),
            "status": str(guard_status),
            "guard_status": str(guard_status),
            "alert_at": int(alert_at),
            "target": int(alert_at),
            "exact": bool(exact),
            "expanded": int(expanded),
            "published": True,
            "requires_review": True,
            "approved": True,
            "memory_valid": True,
            "duplicate": False,
            "acks": acks,
            "witness": witness,
        }
        self._save_intent(
            job=job,
            rev=int(rev),
            status="published",
            alert_at=int(alert_at),
            guard_status=str(guard_status),
            exact=bool(exact),
            expanded=int(expanded),
            witness=witness,
            memory_deps_json=memory_deps_json,
            previous_json=previous_json,
            scene=scene or "",
            domain=domain or "",
            result=result,
            now_ts=now_ts,
        )
        self._log_event(
            event_id,
            "approve",
            now_ts if now_ts is not None else 0,
            {"job": job, "rev": int(rev)},
            result,
        )
        return result

    def retract_memory(
        self,
        episode_id: str,
        reason: str = "retracted",
        now_ts: float | None = None,
        *,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("HarnessKernel is closed")
        if event_id is not None:
            cached = self._lookup_event(event_id)
            if cached is not None:
                if isinstance(cached, dict):
                    cached = dict(cached)
                    cached["duplicate"] = True
                return cached
        retracted = self.wiki.retract_episode(
            episode_id, reason=reason, now_ts=now_ts
        )
        invalidated = invalidate_by_memory(
            self.sink,
            {episode_id},
            memory_validator=self._memory_validator(now_ts),
        )
        result = dict(retracted)
        result["invalidated"] = invalidated
        result["invalidated_count"] = len(invalidated)
        result["duplicate"] = bool(retracted.get("already_retracted"))
        self._log_event(
            event_id,
            "retract_memory",
            now_ts if now_ts is not None else 0,
            {"episode_id": episode_id, "reason": reason},
            result,
        )
        return result

    def tick(
        self,
        now_min: int,
        *,
        fail_worker: Any = None,
        now_ts: float | None = None,
        event_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("HarnessKernel is closed")
        if event_id is not None:
            cached = self._lookup_event(event_id)
            if cached is not None:
                return cached
        results = self.pair.tick(
            now_min,
            fail_worker=fail_worker,
            memory_validator=self._memory_validator(now_ts),
        )
        self._log_event(
            event_id,
            "tick",
            now_min,
            {"fail_worker": fail_worker},
            results,
        )
        return results

    def record_feedback(
        self,
        episode_id: str,
        scene: str,
        domain: str,
        method_text: str,
        outcome: str,
        feedback_text: str = "",
        observed_avail: float | None = None,
        observed_reply: float | None = None,
        ts: float | None = None,
        dream_now: bool = True,
        *,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("HarnessKernel is closed")
        payload = {
            "episode_id": episode_id,
            "scene": scene,
            "domain": domain,
            "method_text": method_text,
            "outcome": outcome,
            "feedback_text": feedback_text,
            "observed_avail": observed_avail,
            "observed_reply": observed_reply,
            "ts": ts,
            "dream_now": bool(dream_now),
        }
        if event_id is None:
            digest = hashlib.sha256(
                _json_dumps(payload).encode("utf-8")
            ).hexdigest()[:32]
            event_id = f"feedback:{episode_id}:{digest}"
        cached = self._lookup_event(event_id)
        if cached is not None:
            if isinstance(cached, dict):
                cached = dict(cached)
                cached["duplicate"] = True
            return cached

        recorded = self.wiki.record_episode(
            episode_id,
            scene,
            domain,
            method_text,
            outcome,
            feedback_text=feedback_text,
            observed_avail=observed_avail,
            observed_reply=observed_reply,
            ts=ts,
        )
        dream_result = (
            self.wiki.dream(now_ts=ts) if dream_now else None
        )
        result = dict(recorded)
        dream_summary = (
            dataclasses.asdict(dream_result)
            if dream_result is not None
            else None
        )
        result["dream"] = dream_summary
        result["dream_result"] = dream_summary
        result["dreamed"] = bool(dream_now)
        result["duplicate"] = bool(recorded.get("duplicate", False))
        self._log_event(
            event_id,
            "feedback",
            ts if ts is not None else 0,
            payload,
            result,
        )
        return result

    def estimate_priors(
        self,
        scene: str,
        domain: str | None = None,
        now_ts: float | None = None,
        **kwargs: Any,
    ):
        return self.wiki.estimate_priors(
            scene, domain=domain, now_ts=now_ts, **kwargs
        )

    # ------------------------------------------------------------------
    # Cross-layer helpers
    # ------------------------------------------------------------------
    def assemble_context(self, items):
        return self.budgeter.assemble(items)

    def solve_spec(self, spec):
        return solve_spec(spec)

    def validate_spec(self, spec):
        return validate_spec(spec)

    def check_slot(self, slot_str, spec):
        return check_slot_against_spec(slot_str, spec)

    def verify_proposal(self, tool, proposal, retry=None, fallback=True):
        return verify_proposal(tool, proposal, retry=retry, fallback=fallback)

    def select_safe_voi(self, case, est_p=None, est_reply=None):
        return planner_select_safe_voi(case, est_p=est_p, est_reply=est_reply)

    def effects(self, job: str) -> list[tuple]:
        return effects(self.sink, job)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.wiki.close()
        finally:
            self.pair.close()

    def __enter__(self) -> "HarnessKernel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = ["HarnessKernel"]
