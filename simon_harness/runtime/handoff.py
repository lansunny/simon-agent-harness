"""Split-SQLite dual-worker timer and guarded versioned receipt sink.

All SQLite connections are opened and closed inside short-lived helpers so
Windows temporary directories never keep leaked handles.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


class ConflictError(ValueError):
    """Raised when a reminder revision conflicts with guarded sink state."""


@dataclass(frozen=True)
class Alarm:
    job: str
    rev: int
    target: int
    limit: int
    memory_deps: Any = ()

    def __post_init__(self) -> None:
        if not isinstance(self.job, str) or not self.job:
            raise ValueError("invalid alarm job")
        if type(self.rev) is not int or self.rev < 1:
            raise ValueError("invalid alarm revision")
        if type(self.target) is not int or type(self.limit) is not int:
            raise ValueError("invalid alarm times")
        if self.target > self.limit:
            raise ValueError("invalid alarm")


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if hasattr(value, "__dataclass_fields__"):
        try:
            import dataclasses

            return dataclasses.asdict(value)
        except Exception:
            pass
    return str(value)


def _encode_deps(deps: Any) -> str:
    return json.dumps(
        deps,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )


def _decode_deps(text: Any) -> Any:
    if not text:
        return []
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return []


@contextmanager
def db(path: Any, timeout: float = 5.0):
    """Open one short-lived SQLite connection, commit/rollback, ALWAYS close."""
    target = str(path)
    if target != ":memory:":
        parent = Path(target).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=timeout)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


SINK_SCHEMA = """
CREATE TABLE IF NOT EXISTS current(
    job TEXT PRIMARY KEY,
    rev INTEGER NOT NULL,
    target INTEGER NOT NULL,
    lim INTEGER NOT NULL,
    active INTEGER NOT NULL,
    memory_deps_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS effects(
    job TEXT,
    rev INTEGER,
    owner TEXT,
    at INTEGER,
    stale INTEGER
);
CREATE TABLE IF NOT EXISTS events(
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT,
    rev INTEGER,
    kind TEXT,
    detail TEXT,
    at INTEGER
);
"""

WORKER_SCHEMA = """
CREATE TABLE IF NOT EXISTS timers(
    owner TEXT NOT NULL,
    job TEXT NOT NULL,
    rev INTEGER NOT NULL,
    target INTEGER NOT NULL,
    lim INTEGER NOT NULL,
    result TEXT NOT NULL DEFAULT 'pending',
    memory_deps_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY(owner, job, rev)
);
"""


def ensure_sink(path: Any) -> None:
    with db(path) as conn:
        conn.executescript(SINK_SCHEMA)


def ensure_worker(path: Any) -> None:
    with db(path) as conn:
        conn.executescript(WORKER_SCHEMA)


setup_sink = ensure_sink
setup_worker = ensure_worker


def _run_memory_validator(validator, deps: Any) -> tuple[bool, list[str]]:
    if validator is None:
        return True, []
    try:
        result = validator(deps)
    except Exception as exc:
        return False, [f"memory_validator_error:{exc}"]
    if isinstance(result, tuple):
        if not result:
            return False, ["memory_invalid"]
        ok = bool(result[0])
        reasons = result[1] if len(result) > 1 else []
    elif isinstance(result, dict):
        ok = bool(result.get("ok"))
        reasons = result.get("reasons", [])
    else:
        ok = bool(result)
        reasons = []
    if reasons is None:
        reasons = []
    elif isinstance(reasons, str):
        reasons = [reasons]
    else:
        try:
            reasons = [str(reason) for reason in reasons]
        except TypeError:
            reasons = [str(reasons)]
    if not ok and not reasons:
        reasons = ["memory_invalid"]
    return ok, reasons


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
                    if isinstance(nested, (dict, list, tuple, set, frozenset)):
                        visit(nested)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                if isinstance(item, str):
                    found.add(item)
                elif isinstance(item, (dict, list, tuple, set, frozenset)):
                    visit(item)
        elif isinstance(value, str):
            found.add(value)

    visit(deps)
    return found


def check_reminder(conn, alarm: Alarm, previous: Alarm | None = None) -> None:
    """Check successor rules inside the caller's current write transaction."""
    current = conn.execute(
        "SELECT rev, target, lim, active FROM current WHERE job = ?",
        (alarm.job,),
    ).fetchone()
    if previous is None:
        if current is not None:
            raise ConflictError("job already has a current alarm; predecessor required")
    else:
        if not isinstance(previous, Alarm) or previous.job != alarm.job:
            raise ConflictError("invalid previous revision")
        if previous.rev >= alarm.rev:
            raise ConflictError("new revision must be greater than previous")
        if current is None:
            raise ConflictError("missing predecessor current alarm")
        if int(current[3]) != 1:
            raise ConflictError("current alarm has been revoked")
        if (
            int(current[0]) != previous.rev
            or int(current[1]) != previous.target
            or int(current[2]) != previous.limit
        ):
            raise ConflictError("previous does not match active current alarm")
    if current is not None:
        if int(current[3]) != 1:
            raise ConflictError("current alarm has been revoked")
        if int(current[0]) >= alarm.rev:
            raise ConflictError("revision must be newer than current alarm")
    if conn.execute(
        "SELECT 1 FROM effects WHERE job = ? LIMIT 1", (alarm.job,)
    ).fetchone():
        raise ConflictError("reminder effect already delivered")


def publish_reminder(
    sink: Any,
    alarm: Alarm,
    previous: Alarm | None = None,
    *,
    memory_validator=None,
) -> dict[str, Any]:
    """Atomically activate a new revision and append an audit event."""
    ensure_sink(sink)
    deps_json = _encode_deps(alarm.memory_deps)
    with db(sink) as conn:
        conn.execute("BEGIN IMMEDIATE")
        check_reminder(conn, alarm, previous)
        if memory_validator is not None and alarm.memory_deps:
            ok, reasons = _run_memory_validator(
                memory_validator, alarm.memory_deps
            )
            if not ok:
                raise ConflictError(
                    "memory dependencies invalid: " + "; ".join(reasons)
                )
        conn.execute(
            "INSERT OR REPLACE INTO current(job, rev, target, lim, active, memory_deps_json) "
            "VALUES (?, ?, ?, ?, 1, ?)",
            (
                alarm.job,
                alarm.rev,
                alarm.target,
                alarm.limit,
                deps_json,
            ),
        )
        conn.execute(
            "INSERT INTO events(job, rev, kind, detail, at) VALUES (?, ?, ?, ?, ?)",
            (
                alarm.job,
                alarm.rev,
                "publish",
                deps_json,
                alarm.target,
            ),
        )
    return {
        "job": alarm.job,
        "rev": alarm.rev,
        "target": alarm.target,
        "limit": alarm.limit,
        "active": True,
    }


def revoke_reminder(
    sink: Any,
    job: str,
    expected_rev: int | None = None,
    reason: str = "revoked",
) -> bool:
    """Atomically mark the active current revision inactive."""
    ensure_sink(sink)
    with db(sink) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT rev, target, lim, active FROM current WHERE job = ?",
            (job,),
        ).fetchone()
        if row is None or int(row[3]) != 1:
            return False
        if expected_rev is not None and int(row[0]) != int(expected_rev):
            return False
        conn.execute(
            "UPDATE current SET active = 0 WHERE job = ? AND rev = ? AND active = 1",
            (job, int(row[0])),
        )
        conn.execute(
            "INSERT INTO events(job, rev, kind, detail, at) VALUES (?, ?, ?, ?, ?)",
            (job, int(row[0]), "revoke", str(reason), int(row[1])),
        )
        return True


def invalidate_by_memory(
    sink: Any,
    retracted_episode_ids: Iterable[str],
    memory_validator=None,
) -> list[dict[str, Any]]:
    """Revoke every active alarm tied to retracted or invalid memory."""
    ensure_sink(sink)
    if isinstance(retracted_episode_ids, str):
        retracted = {retracted_episode_ids}
    else:
        retracted = {
            str(episode_id) for episode_id in (retracted_episode_ids or ())
        }
    invalidated: list[dict[str, Any]] = []
    with db(sink) as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            "SELECT job, rev, target, lim, active, memory_deps_json "
            "FROM current WHERE active = 1 ORDER BY job, rev"
        ).fetchall()
        for job, rev, target, lim, active, deps_json in rows:
            deps = _decode_deps(deps_json)
            reasons: list[str] = []
            referenced = _extract_episode_ids(deps)
            for episode_id in sorted(referenced & retracted):
                reasons.append(f"retracted:{episode_id}")
            if memory_validator is not None:
                ok, validator_reasons = _run_memory_validator(
                    memory_validator, deps
                )
                if not ok:
                    for validator_reason in validator_reasons:
                        reason = str(validator_reason)
                        if reason not in reasons:
                            reasons.append(reason)
                    if not validator_reasons:
                        reasons.append("memory_invalid")
            if not reasons:
                continue
            conn.execute(
                "UPDATE current SET active = 0 WHERE job = ? AND rev = ? AND active = 1",
                (job, int(rev)),
            )
            conn.execute(
                "INSERT INTO events(job, rev, kind, detail, at) VALUES (?, ?, ?, ?, ?)",
                (
                    job,
                    int(rev),
                    "invalidate",
                    "; ".join(reasons),
                    int(target),
                ),
            )
            invalidated.append(
                {
                    "job": job,
                    "rev": int(rev),
                    "reasons": reasons,
                }
            )
    return invalidated


def fire_reminder(
    sink: Any,
    job: str,
    rev: int,
    owner: str,
    at: int,
    *,
    memory_validator=None,
) -> dict[str, Any]:
    """Fire exactly one guarded effect for an active current revision."""
    ensure_sink(sink)
    with db(sink) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT rev, target, lim, active, memory_deps_json "
            "FROM current WHERE job = ?",
            (job,),
        ).fetchone()
        if row is None:
            return {"executed": False, "reason": "missing"}
        current_rev, target, lim, active, deps_json = row
        if int(active) != 1:
            return {"executed": False, "reason": "revoked"}
        if int(current_rev) != int(rev):
            return {"executed": False, "reason": "stale_revision"}
        if memory_validator is not None:
            deps = _decode_deps(deps_json)
            ok, reasons = _run_memory_validator(memory_validator, deps)
            if not ok:
                return {
                    "executed": False,
                    "reason": "memory_invalid",
                    "reasons": reasons,
                }
        if conn.execute(
            "SELECT 1 FROM effects WHERE job = ? LIMIT 1", (job,)
        ).fetchone():
            return {"executed": False, "reason": "duplicate"}
        if at > int(lim):
            return {"executed": False, "reason": "expired"}
        conn.execute(
            "INSERT INTO effects(job, rev, owner, at, stale) VALUES (?, ?, ?, ?, 0)",
            (job, int(rev), owner, int(at)),
        )
        conn.execute(
            "INSERT INTO events(job, rev, kind, detail, at) VALUES (?, ?, ?, ?, ?)",
            (
                job,
                int(rev),
                "fire",
                f"owner={owner}",
                int(at),
            ),
        )
        return {
            "executed": True,
            "job": job,
            "rev": int(rev),
            "owner": owner,
            "at": at,
        }


def effects(sink: Any, job: str) -> list[tuple]:
    """Return all committed local receipt rows ordered by insertion."""
    ensure_sink(sink)
    with db(sink) as conn:
        return conn.execute(
            "SELECT rev, owner, at, stale FROM effects WHERE job = ? ORDER BY rowid",
            (job,),
        ).fetchall()


class WorkerStore:
    """One independent local worker timer database."""

    def __init__(self, path: Any, owner: str | None = None) -> None:
        self.path = Path(path)
        if owner is None:
            stem = self.path.stem.lower()
            if "a" in stem:
                owner = "A"
            elif "b" in stem:
                owner = "B"
            else:
                owner = "A"
        self.owner = str(owner)
        ensure_worker(self.path)

    def arm(self, alarm: Alarm) -> bool:
        ensure_worker(self.path)
        deps_json = _encode_deps(alarm.memory_deps)
        with db(self.path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT target, lim, result FROM timers "
                "WHERE owner = ? AND job = ? AND rev = ?",
                (self.owner, alarm.job, alarm.rev),
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO timers(owner, job, rev, target, lim, result, memory_deps_json) "
                    "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                    (
                        self.owner,
                        alarm.job,
                        alarm.rev,
                        alarm.target,
                        alarm.limit,
                        deps_json,
                    ),
                )
            elif tuple(existing) != (alarm.target, alarm.limit, "pending"):
                raise ValueError("timer conflicts or already closed")
        return True

    def due(self, now_min: int) -> list[Alarm]:
        ensure_worker(self.path)
        with db(self.path) as conn:
            rows = conn.execute(
                "SELECT job, rev, target, lim, memory_deps_json FROM timers "
                "WHERE owner = ? AND result = 'pending' AND target <= ? "
                "ORDER BY target, job, rev",
                (self.owner, now_min),
            ).fetchall()
        return [
            Alarm(
                job,
                int(rev),
                int(target),
                int(lim),
                memory_deps=_decode_deps(deps_json),
            )
            for job, rev, target, lim, deps_json in rows
        ]

    def complete(self, alarm: Alarm, result: str = "done") -> bool:
        ensure_worker(self.path)
        with db(self.path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                "UPDATE timers SET result = ? "
                "WHERE owner = ? AND job = ? AND rev = ?",
                (str(result), self.owner, alarm.job, alarm.rev),
            )
            return cursor.rowcount > 0


_SCOPES = {
    "one_worker": ("A_exit", "B_exit"),
    "one_worker_or_timer": ("A_exit", "B_exit", "A_file", "B_file"),
    "include_receiver": (
        "A_exit",
        "B_exit",
        "A_file",
        "B_file",
        "receiver",
    ),
    "all": (
        "A_exit",
        "B_exit",
        "A_file",
        "B_file",
        "receiver",
        "both_exit",
    ),
}

_BLOCKERS = {
    "A": {"A_exit", "A_file", "receiver", "both_exit"},
    "B": {"B_exit", "B_file", "receiver", "both_exit"},
}


def uncovered_scope(
    acks: dict[str, Any], scope: str = "one_worker_or_timer"
) -> tuple[str, ...]:
    """Return declared failure events not covered by the acknowledged workers."""
    if scope not in _SCOPES:
        raise ValueError("unsupported failure scope")
    live = [
        owner
        for owner in ("A", "B")
        if bool(acks.get(owner))
    ]
    missing = set(_SCOPES[scope])
    for owner in live:
        missing.intersection_update(_BLOCKERS[owner])
    return tuple(event for event in _SCOPES[scope] if event in missing)


def _normalize_workers(value: Any) -> set[str]:
    if value is None or value is False:
        return set()
    if value is True:
        return {"A", "B"}
    if isinstance(value, str):
        return {value}
    try:
        return {str(worker) for worker in value}
    except TypeError:
        return {str(value)}


class LocalPair:
    """Fast deterministic in-process dual-worker timer pair."""

    def __init__(self, root_dir: Any, *, sink: Any | None = None) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sink = Path(sink) if sink is not None else self.root / "sink.sqlite"
        self.files = {
            "A": self.root / "worker_a.sqlite",
            "B": self.root / "worker_b.sqlite",
        }
        ensure_sink(self.sink)
        self.workers = {
            "A": WorkerStore(self.files["A"], "A"),
            "B": WorkerStore(self.files["B"], "B"),
        }
        self.worker_a = self.workers["A"]
        self.worker_b = self.workers["B"]

    def arm(
        self,
        alarm: Alarm,
        fail_workers: Iterable[str] = (),
    ) -> dict[str, bool]:
        failed = _normalize_workers(fail_workers)
        acks: dict[str, bool] = {}
        for owner in ("A", "B"):
            if owner in failed:
                acks[owner] = False
                continue
            self.workers[owner].arm(alarm)
            acks[owner] = True
        return acks

    def uncovered_scope(
        self,
        acks: dict[str, Any],
        scope: str = "one_worker_or_timer",
    ) -> tuple[str, ...]:
        return uncovered_scope(acks, scope)

    def _tick_worker(
        self,
        owner: str,
        now_min: int,
        memory_validator=None,
    ) -> list[dict[str, Any]]:
        store = self.workers[owner]
        results: list[dict[str, Any]] = []
        for alarm in store.due(now_min):
            result = fire_reminder(
                self.sink,
                alarm.job,
                alarm.rev,
                owner,
                now_min,
                memory_validator=memory_validator,
            )
            results.append(result)
            label = (
                "fired"
                if result.get("executed")
                else str(result.get("reason", "attempted"))
            )
            store.complete(alarm, label)
        return results

    def tick(
        self,
        now_min: int,
        *,
        fail_worker: Any = None,
        memory_validator=None,
    ) -> list[dict[str, Any]]:
        failed = _normalize_workers(fail_worker)
        results: list[dict[str, Any]] = []
        executed_by_a = False
        if "A" not in failed:
            try:
                a_results = self._tick_worker("A", now_min, memory_validator)
            except Exception:
                a_results = []
            results.extend(a_results)
            executed_by_a = any(
                result.get("executed") for result in a_results
            )
        if "A" in failed or not executed_by_a:
            if "B" not in failed:
                b_results = self._tick_worker("B", now_min, memory_validator)
                results.extend(b_results)
        return results

    def effects(self, job: str) -> list[tuple]:
        return effects(self.sink, job)

    def close(self) -> None:
        # Connections are per-operation and already closed.
        return None

    def __enter__(self) -> "LocalPair":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def switch_order_experiment(
    sink: Any,
    root_dir: Any,
    order: str,
    fail_at_switch: bool = False,
) -> dict[str, Any]:
    """Deterministic reschedule race comparison.

    ``pre_register``/``stage_first`` arms both worker stores before switching
    the sink, yielding 0/8 missed.  ``switch_first``/``activate_first``
    publishes before arming and yields 3/8 missed.
    """
    normalized = str(order).strip().lower().replace("-", "_")
    if normalized in (
        "pre_register",
        "stage_first",
        "pre_register_before_switch",
    ):
        pre_register = True
    elif normalized in (
        "switch_first",
        "activate_first",
        "publish_first",
    ):
        pre_register = False
    else:
        raise ValueError(f"unknown switch order: {order!r}")
    pair = LocalPair(root_dir, sink=sink)
    rows: list[dict[str, Any]] = []
    for cut in range(4):
        for down in (False, True):
            index = len(rows)
            job = f"switch-{normalized}-{index}"
            t = index * 100
            old = Alarm(job, 1, t + 50, t + 50)
            new = Alarm(job, 2, t + 60, t + 60)
            publish_reminder(pair.sink, old)
            pair.arm(old)
            if pre_register:
                operations = ("A", "B", "publish")
            else:
                operations = ("publish", "A", "B")
            for step in operations[:cut]:
                if step == "publish":
                    publish_reminder(pair.sink, new, previous=old)
                else:
                    pair.workers[step].arm(new)
            if down:
                pair.tick(t + 50, fail_worker="A")
                pair.tick(t + 60, fail_worker="A")
                pair.tick(t + 65)
            else:
                pair.tick(t + 50)
                pair.tick(t + 60)
            log = effects(pair.sink, job)
            rows.append(
                {
                    "order": normalized,
                    "cut": cut,
                    "fail_at_switch": bool(down),
                    "executed": len(log),
                    "rev": int(log[0][0]) if log else None,
                    "owner": log[0][1] if log else None,
                    "missed": int(not log),
                }
            )
    missed = sum(row["missed"] for row in rows)
    return {
        "order": normalized,
        "fail_at_switch": bool(fail_at_switch),
        "total": len(rows),
        "missed": missed,
        "executed": len(rows) - missed,
        "rows": rows,
    }


__all__ = [
    "ConflictError",
    "Alarm",
    "db",
    "ensure_sink",
    "ensure_worker",
    "setup_sink",
    "setup_worker",
    "check_reminder",
    "publish_reminder",
    "revoke_reminder",
    "invalidate_by_memory",
    "fire_reminder",
    "effects",
    "WorkerStore",
    "LocalPair",
    "uncovered_scope",
    "switch_order_experiment",
]
