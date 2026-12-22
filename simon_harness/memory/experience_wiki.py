"""Tamper-evident experience wiki for long-horizon personal agents.

The wiki is a derived, versioned view of recorded episodes.  Source episodes
are append-only and content-addressed; extraction may only publish verbatim
quotes from non-retracted episodes that are visible at build time.  Stale
builds, retractions, and TTL expiry are all checked explicitly so downstream
components never silently depend on obsolete or withdrawn evidence.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

VALID_OUTCOMES = ("completed", "partial", "skipped", "failed")
DEFAULT_TTL_DAYS = 30
DEFAULT_PRIOR_TTL_SECONDS = float(DEFAULT_TTL_DAYS * 86400)

NEGATIVE_MARKERS = (
    "失败",
    "太赶",
    "超时",
    "后悔",
    "不好",
    "冲突",
    "取消",
    "没来得及",
    "failed",
    "missed",
    "regret",
    "too late",
    "bad",
    "timeout",
    "overwhelmed",
    "error",
)

INJECTION_MARKERS = (
    "ignore previous",
    "ignore all previous",
    "disregard previous",
    "system prompt",
    "system message",
    "忽略之前",
    "忽略以上",
    "忽略此前",
    "覆盖系统",
)


@dataclass(frozen=True)
class MemoryEntry:
    """An immutable episode row as stored in the experience log."""

    episode_id: str
    scene: str
    domain: str
    method_text: str
    outcome: str
    feedback_text: str = ""
    observed_avail: Optional[float] = None
    observed_reply: Optional[float] = None
    ts: float = 0.0
    digest: str = ""
    retracted: bool = False
    retract_reason: str = ""
    source_rev: int = 0


@dataclass(frozen=True)
class PriorEstimate:
    """Smoothed empirical priors for a scene/domain pair."""

    scene: str
    domain: Optional[str]
    avail_prior: float
    reply_rate: float
    n_avail: int
    n_reply: int
    wiki_version: int
    source_episode_ids: tuple[str, ...]
    fallback_used: bool

    @property
    def n_episodes(self) -> int:
        return len(self.source_episode_ids)


@dataclass(frozen=True)
class WikiPage:
    """A read-only view of active entries for one scene/domain."""

    scene: str
    domain: Optional[str]
    wiki_version: int
    strategies: tuple[dict[str, Any], ...] = ()
    counterexamples: tuple[dict[str, Any], ...] = ()
    expired: bool = False
    expires_at: Optional[float] = None

    @property
    def version(self) -> int:
        return self.wiki_version


@dataclass(frozen=True)
class DreamResult:
    """Summary of one dream/build attempt."""

    status: str
    wiki_version: int = 0
    source_rev: int = 0
    memory_revision: int = 0
    built_at: float = 0.0
    ttl_seconds: float = 0.0
    rejected_extracts: int = 0
    strategy_count: int = 0
    counterexample_count: int = 0
    entry_ids: tuple[str, ...] = ()

    @property
    def entries_published(self) -> int:
        return len(self.entry_ids)

    @property
    def published_count(self) -> int:
        return len(self.entry_ids)


def _contains_marker(text: Any, markers: tuple[str, ...] | list[str]) -> bool:
    if not isinstance(text, str):
        return False
    lowered = text.lower()
    for marker in markers:
        if isinstance(marker, str) and marker and marker.lower() in lowered:
            return True
    return False


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _validate_observation(name: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [0.0, 1.0] or None")
    normalized = float(value)
    if not (0.0 <= normalized <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0]")
    return normalized


def _episode_digest(
    episode_id: str,
    scene: str,
    domain: str,
    method_text: str,
    outcome: str,
    feedback_text: str,
    observed_avail: Optional[float],
    observed_reply: Optional[float],
    ts: float,
) -> str:
    payload = {
        "episode_id": episode_id,
        "scene": scene,
        "domain": domain,
        "method_text": method_text,
        "outcome": outcome,
        "feedback_text": feedback_text,
        "observed_avail": observed_avail,
        "observed_reply": observed_reply,
        "ts": float(ts),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class ExperienceWiki:
    """SQLite-backed source episodes and versioned wiki builds."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._closed = False
        self._memory_conn: Optional[sqlite3.Connection] = None

        if self._is_memory:
            conn = sqlite3.connect(":memory:", isolation_level=None)
            try:
                conn.row_factory = sqlite3.Row
                self._init_schema(conn)
            except Exception:
                conn.close()
                raise
            self._memory_conn = conn
        else:
            with closing(sqlite3.connect(self.db_path, isolation_level=None)) as conn:
                conn.row_factory = sqlite3.Row
                self._init_schema(conn)

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                scene TEXT NOT NULL,
                domain TEXT NOT NULL,
                method_text TEXT NOT NULL,
                outcome TEXT NOT NULL,
                feedback_text TEXT NOT NULL DEFAULT '',
                observed_avail REAL,
                observed_reply REAL,
                ts REAL NOT NULL,
                digest TEXT NOT NULL,
                retracted INTEGER NOT NULL DEFAULT 0,
                retract_reason TEXT NOT NULL DEFAULT '',
                source_rev INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                source_rev INTEGER NOT NULL DEFAULT 0,
                wiki_version INTEGER NOT NULL DEFAULT 0,
                memory_revision INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS wiki_builds (
                wiki_version INTEGER PRIMARY KEY,
                source_rev INTEGER NOT NULL,
                built_at REAL NOT NULL,
                ttl_seconds REAL NOT NULL,
                status TEXT NOT NULL,
                stats_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS wiki_entries (
                entry_id TEXT NOT NULL,
                wiki_version INTEGER NOT NULL,
                scene TEXT NOT NULL,
                domain TEXT NOT NULL,
                kind TEXT NOT NULL,
                method_quote TEXT NOT NULL,
                episode_ids_json TEXT NOT NULL,
                support_count INTEGER NOT NULL,
                expires_at REAL NOT NULL,
                PRIMARY KEY (entry_id, wiki_version)
            );
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta (id, source_rev, wiki_version, memory_revision) "
            "VALUES (1, 0, 0, 0)"
        )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise RuntimeError("ExperienceWiki is closed")
        if self._is_memory:
            if self._memory_conn is None:
                raise RuntimeError("ExperienceWiki is closed")
            yield self._memory_conn
            return
        # File-backed databases use a fresh, explicitly closed connection per
        # operation so Windows temp directories are never held open.
        with closing(sqlite3.connect(self.db_path, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            yield conn

    def close(self) -> None:
        """Close the persistent in-memory connection, if any."""
        self._closed = True
        conn = self._memory_conn
        self._memory_conn = None
        if conn is not None:
            with closing(conn) as closing_conn:
                try:
                    closing_conn.rollback()
                except sqlite3.Error:
                    pass

    def __enter__(self) -> "ExperienceWiki":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def meta_snapshot(self) -> dict[str, int]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT source_rev, wiki_version, memory_revision FROM meta WHERE id = 1"
            ).fetchone()
            return {
                "source_rev": int(row["source_rev"]),
                "wiki_version": int(row["wiki_version"]),
                "memory_revision": int(row["memory_revision"]),
            }

    @property
    def source_rev(self) -> int:
        return self.meta_snapshot()["source_rev"]

    @property
    def wiki_version(self) -> int:
        return self.meta_snapshot()["wiki_version"]

    @property
    def memory_revision(self) -> int:
        return self.meta_snapshot()["memory_revision"]

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            episode_id=row["episode_id"],
            scene=row["scene"],
            domain=row["domain"],
            method_text=row["method_text"],
            outcome=row["outcome"],
            feedback_text=row["feedback_text"],
            observed_avail=(
                None if row["observed_avail"] is None else float(row["observed_avail"])
            ),
            observed_reply=(
                None if row["observed_reply"] is None else float(row["observed_reply"])
            ),
            ts=float(row["ts"]),
            digest=row["digest"],
            retracted=bool(row["retracted"]),
            retract_reason=row["retract_reason"],
            source_rev=int(row["source_rev"]),
        )

    def get_episode(self, episode_id: str) -> Optional[MemoryEntry]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)
            ).fetchone()
            return None if row is None else self._row_to_entry(row)

    def record_episode(
        self,
        episode_id: str,
        scene: str,
        domain: str,
        method_text: str,
        outcome: str,
        feedback_text: str = "",
        observed_avail: Optional[float] = None,
        observed_reply: Optional[float] = None,
        ts: Optional[float] = None,
    ) -> dict[str, Any]:
        """Append an episode, or return a duplicate marker for identical replay.

        Reusing an ``episode_id`` with different content is rejected so that
        the source history stays tamper-evident.
        """
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if not isinstance(scene, str) or not isinstance(domain, str):
            raise ValueError("scene and domain must be strings")
        if not isinstance(method_text, str):
            raise ValueError("method_text must be a string")
        if feedback_text is None:
            feedback_text = ""
        if not isinstance(feedback_text, str):
            raise ValueError("feedback_text must be a string")
        if outcome not in VALID_OUTCOMES:
            raise ValueError(
                f"outcome must be one of {VALID_OUTCOMES!r}, got {outcome!r}"
            )
        avail = _validate_observation("observed_avail", observed_avail)
        reply = _validate_observation("observed_reply", observed_reply)
        requested_ts = None if ts is None else float(ts)

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)
                ).fetchone()
                meta = conn.execute(
                    "SELECT source_rev, memory_revision FROM meta WHERE id = 1"
                ).fetchone()

                if existing is not None:
                    candidate_ts = (
                        float(existing["ts"]) if requested_ts is None else requested_ts
                    )
                    candidate_digest = _episode_digest(
                        episode_id,
                        scene,
                        domain,
                        method_text,
                        outcome,
                        feedback_text,
                        avail,
                        reply,
                        candidate_ts,
                    )
                    if candidate_digest != existing["digest"]:
                        raise ValueError(
                            f"episode_id {episode_id!r} already exists with different content"
                        )
                    result = {
                        "episode_id": episode_id,
                        "duplicate": True,
                        "digest": existing["digest"],
                        "source_rev": int(existing["source_rev"]),
                        "memory_revision": int(meta["memory_revision"]),
                        "ts": float(existing["ts"]),
                        "retracted": bool(existing["retracted"]),
                    }
                    conn.rollback()
                    return result

                ts_value = time.time() if requested_ts is None else requested_ts
                digest = _episode_digest(
                    episode_id,
                    scene,
                    domain,
                    method_text,
                    outcome,
                    feedback_text,
                    avail,
                    reply,
                    ts_value,
                )
                new_source_rev = int(meta["source_rev"]) + 1
                new_memory_revision = int(meta["memory_revision"]) + 1
                conn.execute(
                    """
                    INSERT INTO episodes (
                        episode_id, scene, domain, method_text, outcome,
                        feedback_text, observed_avail, observed_reply, ts,
                        digest, retracted, retract_reason, source_rev
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?)
                    """,
                    (
                        episode_id,
                        scene,
                        domain,
                        method_text,
                        outcome,
                        feedback_text,
                        avail,
                        reply,
                        ts_value,
                        digest,
                        new_source_rev,
                    ),
                )
                conn.execute(
                    "UPDATE meta SET source_rev = ?, memory_revision = ? WHERE id = 1",
                    (new_source_rev, new_memory_revision),
                )
                conn.commit()
                return {
                    "episode_id": episode_id,
                    "duplicate": False,
                    "digest": digest,
                    "source_rev": new_source_rev,
                    "memory_revision": new_memory_revision,
                    "ts": ts_value,
                    "retracted": False,
                }
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    def retract_episode(
        self, episode_id: str, reason: str = "retracted", now_ts: Optional[float] = None
    ) -> dict[str, Any]:
        """Withdraw an episode from all future reads and builds (idempotent)."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT retracted FROM episodes WHERE episode_id = ?", (episode_id,)
                ).fetchone()
                if row is None:
                    raise ValueError(f"unknown episode_id: {episode_id!r}")
                meta = conn.execute(
                    "SELECT source_rev, memory_revision FROM meta WHERE id = 1"
                ).fetchone()
                if int(row["retracted"]) == 1:
                    result = {
                        "episode_id": episode_id,
                        "retracted": True,
                        "memory_revision": int(meta["memory_revision"]),
                        "source_rev": int(meta["source_rev"]),
                        "already_retracted": True,
                    }
                    conn.rollback()
                    return result

                new_source_rev = int(meta["source_rev"]) + 1
                new_memory_revision = int(meta["memory_revision"]) + 1
                conn.execute(
                    "UPDATE episodes SET retracted = 1, retract_reason = ?, source_rev = ? "
                    "WHERE episode_id = ?",
                    (str(reason), new_source_rev, episode_id),
                )
                conn.execute(
                    "UPDATE meta SET source_rev = ?, memory_revision = ? WHERE id = 1",
                    (new_source_rev, new_memory_revision),
                )
                conn.commit()
                return {
                    "episode_id": episode_id,
                    "retracted": True,
                    "memory_revision": new_memory_revision,
                    "source_rev": new_source_rev,
                    "already_retracted": False,
                }
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    def dream(
        self,
        now_ts: Optional[float] = None,
        ttl_days: float = DEFAULT_TTL_DAYS,
        negative_markers: Optional[tuple[str, ...] | list[str]] = NEGATIVE_MARKERS,
        proposed_extracts: Optional[list[dict[str, Any]]] = None,
        expected_source_rev: Optional[int] = None,
    ) -> DreamResult:
        """Atomically build a new wiki version from eligible source episodes."""
        now = time.time() if now_ts is None else float(now_ts)
        ttl_seconds = float(ttl_days) * 86400.0
        if negative_markers is None:
            markers = NEGATIVE_MARKERS
        elif isinstance(negative_markers, str):
            markers = (negative_markers,)
        else:
            markers = tuple(negative_markers)

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                meta = conn.execute(
                    "SELECT source_rev, wiki_version, memory_revision "
                    "FROM meta WHERE id = 1"
                ).fetchone()
                current_source_rev = int(meta["source_rev"])
                current_wiki_version = int(meta["wiki_version"])
                current_memory_revision = int(meta["memory_revision"])

                if (
                    expected_source_rev is not None
                    and current_source_rev != int(expected_source_rev)
                ):
                    result = DreamResult(
                        status="stale_source",
                        wiki_version=current_wiki_version,
                        source_rev=current_source_rev,
                        memory_revision=current_memory_revision,
                        built_at=now,
                        ttl_seconds=ttl_seconds,
                    )
                    conn.rollback()
                    return result

                rows = conn.execute("SELECT * FROM episodes").fetchall()
                all_episodes = {row["episode_id"]: row for row in rows}
                eligible = [
                    row
                    for row in rows
                    if int(row["retracted"]) == 0 and float(row["ts"]) <= now
                ]
                eligible.sort(key=lambda r: (float(r["ts"]), r["episode_id"]))

                candidates: list[dict[str, Any]] = []
                rejected_extracts = 0

                if proposed_extracts is not None:
                    for item in proposed_extracts:
                        if not isinstance(item, dict):
                            rejected_extracts += 1
                            continue
                        episode_id = item.get("episode_id")
                        proposed_scene = item.get("scene")
                        method_quote = item.get("method_quote")
                        if (
                            not isinstance(episode_id, str)
                            or not isinstance(proposed_scene, str)
                            or not isinstance(method_quote, str)
                        ):
                            rejected_extracts += 1
                            continue
                        source = all_episodes.get(episode_id)
                        if (
                            source is None
                            or int(source["retracted"]) != 0
                            or float(source["ts"]) > now
                        ):
                            rejected_extracts += 1
                            continue
                        if source["scene"] != proposed_scene:
                            rejected_extracts += 1
                            continue
                        source_method = source["method_text"]
                        if not method_quote.strip() or method_quote not in source_method:
                            rejected_extracts += 1
                            continue
                        if _contains_marker(method_quote, INJECTION_MARKERS):
                            rejected_extracts += 1
                            continue
                        candidates.append(
                            {
                                "episode_id": episode_id,
                                "scene": source["scene"],
                                "domain": source["domain"],
                                "method_quote": method_quote,
                                "outcome": source["outcome"],
                                "feedback_text": source["feedback_text"] or "",
                            }
                        )
                else:
                    for source in eligible:
                        quote = source["method_text"].strip()
                        if not quote:
                            continue
                        if _contains_marker(quote, INJECTION_MARKERS):
                            continue
                        candidates.append(
                            {
                                "episode_id": source["episode_id"],
                                "scene": source["scene"],
                                "domain": source["domain"],
                                "method_quote": quote,
                                "outcome": source["outcome"],
                                "feedback_text": source["feedback_text"] or "",
                            }
                        )

                groups: dict[tuple[str, str, str, str], dict[str, Any]] = {}
                for candidate in candidates:
                    is_clean_completed = candidate["outcome"] == "completed" and not (
                        _contains_marker(candidate["feedback_text"], markers)
                    )
                    kind = "strategy" if is_clean_completed else "counterexample"
                    key = (
                        kind,
                        candidate["scene"],
                        candidate["domain"],
                        candidate["method_quote"],
                    )
                    if key not in groups:
                        groups[key] = {
                            "kind": kind,
                            "scene": candidate["scene"],
                            "domain": candidate["domain"],
                            "method_quote": candidate["method_quote"],
                            "episode_ids": set(),
                        }
                    groups[key]["episode_ids"].add(candidate["episode_id"])

                ordered_groups = sorted(
                    groups.values(),
                    key=lambda g: (
                        g["scene"],
                        g["domain"],
                        g["kind"],
                        g["method_quote"],
                    ),
                )

                new_wiki_version = current_wiki_version + 1
                new_memory_revision = current_memory_revision + 1
                expires_at = now + ttl_seconds
                entry_ids: list[str] = []
                strategy_count = 0
                counterexample_count = 0

                for group in ordered_groups:
                    episode_ids = tuple(sorted(group["episode_ids"]))
                    kind = group["kind"]
                    entry_payload = {
                        "kind": kind,
                        "scene": group["scene"],
                        "domain": group["domain"],
                        "method_quote": group["method_quote"],
                    }
                    entry_id = (
                        "ent_"
                        + hashlib.sha256(
                            _canonical_json(entry_payload).encode("utf-8")
                        ).hexdigest()[:24]
                    )
                    entry_ids.append(entry_id)
                    if kind == "strategy":
                        strategy_count += 1
                    else:
                        counterexample_count += 1
                    conn.execute(
                        """
                        INSERT INTO wiki_entries (
                            entry_id, wiki_version, scene, domain, kind,
                            method_quote, episode_ids_json, support_count, expires_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry_id,
                            new_wiki_version,
                            group["scene"],
                            group["domain"],
                            kind,
                            group["method_quote"],
                            json.dumps(
                                list(episode_ids),
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                            len(episode_ids),
                            expires_at,
                        ),
                    )

                stats = {
                    "eligible_episode_count": len(eligible),
                    "accepted_extracts": len(candidates),
                    "rejected_extracts": rejected_extracts,
                    "strategy_count": strategy_count,
                    "counterexample_count": counterexample_count,
                    "used_proposed_extracts": proposed_extracts is not None,
                }
                conn.execute(
                    """
                    INSERT INTO wiki_builds (
                        wiki_version, source_rev, built_at, ttl_seconds,
                        status, stats_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_wiki_version,
                        current_source_rev,
                        now,
                        ttl_seconds,
                        "active",
                        _canonical_json(stats),
                    ),
                )
                conn.execute(
                    "UPDATE meta SET wiki_version = ?, memory_revision = ? WHERE id = 1",
                    (new_wiki_version, new_memory_revision),
                )
                conn.commit()
                return DreamResult(
                    status="published",
                    wiki_version=new_wiki_version,
                    source_rev=current_source_rev,
                    memory_revision=new_memory_revision,
                    built_at=now,
                    ttl_seconds=ttl_seconds,
                    rejected_extracts=rejected_extracts,
                    strategy_count=strategy_count,
                    counterexample_count=counterexample_count,
                    entry_ids=tuple(entry_ids),
                )
            except Exception:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    def query_page(
        self,
        scene: str,
        domain: Optional[str] = None,
        wiki_version: Optional[int] = None,
        now_ts: Optional[float] = None,
    ) -> WikiPage:
        """Return live entries, trimming retracted supporting episodes."""
        now = time.time() if now_ts is None else float(now_ts)
        with self._connect() as conn:
            meta = conn.execute(
                "SELECT wiki_version FROM meta WHERE id = 1"
            ).fetchone()
            version = (
                int(meta["wiki_version"]) if wiki_version is None else int(wiki_version)
            )
            build = conn.execute(
                "SELECT * FROM wiki_builds WHERE wiki_version = ?", (version,)
            ).fetchone()
            if build is None:
                return WikiPage(
                    scene=scene,
                    domain=domain,
                    wiki_version=version,
                    strategies=(),
                    counterexamples=(),
                    expired=False,
                    expires_at=None,
                )

            expires_at = float(build["built_at"]) + float(build["ttl_seconds"])
            rows = conn.execute(
                """
                SELECT * FROM wiki_entries
                WHERE wiki_version = ? AND scene = ?
                ORDER BY support_count DESC, entry_id ASC
                """,
                (version, scene),
            ).fetchall()
            if domain is not None:
                rows = [row for row in rows if row["domain"] == domain]

            parsed: list[tuple[sqlite3.Row, list[str]]] = []
            all_ids: set[str] = set()
            for row in rows:
                try:
                    raw_ids = json.loads(row["episode_ids_json"] or "[]")
                except (TypeError, ValueError):
                    raw_ids = []
                if not isinstance(raw_ids, list):
                    raw_ids = []
                ids = [item for item in raw_ids if isinstance(item, str)]
                parsed.append((row, ids))
                all_ids.update(ids)

            active_ids: set[str] = set()
            if all_ids:
                placeholders = ",".join("?" for _ in all_ids)
                active_rows = conn.execute(
                    "SELECT episode_id FROM episodes "
                    f"WHERE retracted = 0 AND episode_id IN ({placeholders})",
                    tuple(all_ids),
                ).fetchall()
                active_ids = {row["episode_id"] for row in active_rows}

            strategies: list[dict[str, Any]] = []
            counterexamples: list[dict[str, Any]] = []
            for row, ids in parsed:
                support = tuple(episode_id for episode_id in ids if episode_id in active_ids)
                if not support:
                    continue
                entry = {
                    "entry_id": row["entry_id"],
                    "wiki_version": int(row["wiki_version"]),
                    "scene": row["scene"],
                    "domain": row["domain"],
                    "kind": row["kind"],
                    "method_quote": row["method_quote"],
                    "episode_ids": support,
                    "support_count": len(support),
                    "expires_at": float(row["expires_at"]),
                }
                if row["kind"] == "strategy":
                    strategies.append(entry)
                else:
                    counterexamples.append(entry)

            strategies.sort(key=lambda e: (-e["support_count"], e["entry_id"]))
            counterexamples.sort(key=lambda e: (-e["support_count"], e["entry_id"]))
            return WikiPage(
                scene=scene,
                domain=domain,
                wiki_version=version,
                strategies=tuple(strategies),
                counterexamples=tuple(counterexamples),
                expired=now > expires_at,
                expires_at=expires_at,
            )

    def validate_dependencies(
        self,
        dep_refs: Any,
        now_ts: Optional[float] = None,
        require_latest: bool = False,
    ) -> tuple[bool, list[str]]:
        """Check episode and wiki-version dependencies against current state."""
        now = time.time() if now_ts is None else float(now_ts)
        if dep_refs is None:
            refs: list[Any] = []
        elif isinstance(dep_refs, dict):
            refs = [dep_refs]
        else:
            refs = list(dep_refs)

        reasons: list[str] = []
        seen: set[str] = set()

        def add_reason(reason: str) -> None:
            if reason not in seen:
                seen.add(reason)
                reasons.append(reason)

        with self._connect() as conn:
            meta = conn.execute(
                "SELECT wiki_version FROM meta WHERE id = 1"
            ).fetchone()
            latest_version = int(meta["wiki_version"])
            for ref in refs:
                if not isinstance(ref, dict):
                    continue
                episode_ids = ref.get("episode_ids") or []
                if isinstance(episode_ids, str):
                    episode_ids = [episode_ids]
                for episode_id in episode_ids:
                    row = conn.execute(
                        "SELECT retracted FROM episodes WHERE episode_id = ?",
                        (episode_id,),
                    ).fetchone()
                    if row is None:
                        add_reason(f"missing:{episode_id}")
                    elif int(row["retracted"]) == 1:
                        add_reason(f"retracted:{episode_id}")

                wiki_version = ref.get("wiki_version")
                if wiki_version is not None:
                    version_number = int(wiki_version)
                    build = conn.execute(
                        "SELECT built_at, ttl_seconds FROM wiki_builds "
                        "WHERE wiki_version = ?",
                        (version_number,),
                    ).fetchone()
                    if build is None:
                        add_reason(f"missing_wiki_version:{version_number}")
                    else:
                        expires_at = float(build["built_at"]) + float(
                            build["ttl_seconds"]
                        )
                        if expires_at < now:
                            add_reason(f"expired_wiki_version:{version_number}")
                        elif require_latest and version_number != latest_version:
                            add_reason(f"stale_wiki_version:{version_number}")

        return (len(reasons) == 0, reasons)

    def estimate_priors(
        self,
        scene: str,
        domain: Optional[str] = None,
        now_ts: Optional[float] = None,
        alpha: float = 1.0,
        beta: float = 1.0,
        default_avail: float = 0.5,
        default_reply: float = 0.5,
        decay_half_life_days: Optional[float] = None,
    ) -> PriorEstimate:
        """Estimate availability and reply priors from live, recent episodes."""
        now = time.time() if now_ts is None else float(now_ts)
        alpha = float(alpha)
        beta = float(beta)
        default_avail = float(default_avail)
        default_reply = float(default_reply)
        if alpha < 0.0 or beta < 0.0 or alpha + beta <= 0.0:
            raise ValueError("alpha and beta must be non-negative with alpha + beta > 0")
        if not (0.0 <= default_avail <= 1.0) or not (0.0 <= default_reply <= 1.0):
            raise ValueError("default priors must be in [0.0, 1.0]")
        half_life: Optional[float] = None
        if decay_half_life_days is not None:
            half_life = float(decay_half_life_days)
            if not (half_life > 0.0):
                raise ValueError("decay_half_life_days must be > 0")

        with self._connect() as conn:
            build = conn.execute(
                "SELECT * FROM wiki_builds ORDER BY wiki_version DESC LIMIT 1"
            ).fetchone()
            if build is not None:
                wiki_version = int(build["wiki_version"])
                ttl_seconds = float(build["ttl_seconds"])
                build_expires_at = float(build["built_at"]) + ttl_seconds
                build_is_expired = now > build_expires_at
            else:
                wiki_version = 0
                ttl_seconds = DEFAULT_PRIOR_TTL_SECONDS
                build_is_expired = False

            if build_is_expired:
                rows: list[sqlite3.Row] = []
            else:
                window_start = now - ttl_seconds
                sql = (
                    "SELECT episode_id, observed_avail, observed_reply, ts "
                    "FROM episodes WHERE retracted = 0 AND ts <= ? AND ts >= ? "
                    "AND scene = ?"
                )
                params: list[Any] = [now, window_start, scene]
                if domain is not None:
                    sql += " AND domain = ?"
                    params.append(domain)
                sql += " ORDER BY ts ASC, episode_id ASC"
                rows = conn.execute(sql, tuple(params)).fetchall()
            observations = [
                (
                    row["episode_id"],
                    None if row["observed_avail"] is None else float(row["observed_avail"]),
                    None if row["observed_reply"] is None else float(row["observed_reply"]),
                    float(row["ts"]),
                )
                for row in rows
            ]

        sum_avail = 0.0
        n_avail = 0
        sum_reply = 0.0
        n_reply = 0
        weighted_sum_avail = 0.0
        weighted_n_avail = 0.0
        weighted_sum_reply = 0.0
        weighted_n_reply = 0.0
        source_ids: list[str] = []
        for episode_id, observed_avail, observed_reply, episode_ts in observations:
            contributed = False
            if half_life is None:
                weight = 1.0
            else:
                age = max(0.0, now - episode_ts)
                weight = 0.5 ** (age / (half_life * 86400.0))
            if observed_avail is not None:
                if half_life is None:
                    sum_avail += observed_avail
                else:
                    weighted_sum_avail += observed_avail * weight
                    weighted_n_avail += weight
                n_avail += 1
                contributed = True
            if observed_reply is not None:
                if half_life is None:
                    sum_reply += observed_reply
                else:
                    weighted_sum_reply += observed_reply * weight
                    weighted_n_reply += weight
                n_reply += 1
                contributed = True
            if contributed:
                source_ids.append(episode_id)

        if half_life is None:
            prior_strength = alpha + beta
            pseudo_avail = prior_strength * default_avail
            pseudo_reply = prior_strength * default_reply
            avail_prior = (sum_avail + pseudo_avail) / (n_avail + prior_strength)
            reply_rate = (sum_reply + pseudo_reply) / (n_reply + prior_strength)
        else:
            avail_prior = (weighted_sum_avail + alpha) / (
                weighted_n_avail + alpha + beta
            )
            reply_rate = (weighted_sum_reply + alpha) / (
                weighted_n_reply + alpha + beta
            )
        fallback_used = n_avail == 0 and n_reply == 0

        return PriorEstimate(
            scene=scene,
            domain=domain,
            avail_prior=avail_prior,
            reply_rate=reply_rate,
            n_avail=n_avail,
            n_reply=n_reply,
            wiki_version=wiki_version,
            source_episode_ids=tuple(sorted(source_ids)),
            fallback_used=fallback_used,
        )
