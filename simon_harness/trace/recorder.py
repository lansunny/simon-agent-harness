"""Thread-safe JSONL trace recorder and human-readable formatter."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TraceEvent:
    seq: int
    event_type: str
    session_id: str
    agent_id: str
    payload: Any
    ts: float | None = None


def _json_default(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        try:
            import dataclasses

            return dataclasses.asdict(value)
        except Exception:
            pass
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return str(value)


class TraceRecorder:
    """Append-only trace recorder safe for parallel agent workers."""

    def __init__(
        self,
        path=None,
        *,
        session_id: str = "default",
        deterministic: bool = True,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.session_id = session_id
        self.deterministic = bool(deterministic)
        self._events: list[TraceEvent] = []
        self._seq = 0
        self._lock = threading.Lock()
        if self.path is not None:
            parent = self.path.parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _event_to_dict(event: TraceEvent) -> dict[str, Any]:
        data: dict[str, Any] = {
            "seq": event.seq,
            "event_type": event.event_type,
            "session_id": event.session_id,
            "agent_id": event.agent_id,
            "payload": event.payload,
        }
        if event.ts is not None:
            data["ts"] = event.ts
        return data

    def record(
        self,
        event_type: str,
        payload: Any,
        *,
        agent_id: str = "harness",
    ) -> TraceEvent:
        with self._lock:
            self._seq += 1
            event = TraceEvent(
                seq=self._seq,
                event_type=str(event_type),
                session_id=self.session_id,
                agent_id=str(agent_id),
                payload=payload,
                ts=None if self.deterministic else time.time(),
            )
            self._events.append(event)
            if self.path is not None:
                line = json.dumps(
                    self._event_to_dict(event),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=_json_default,
                )
                with self.path.open(
                    "a", encoding="utf-8", newline="\n"
                ) as stream:
                    stream.write(line + "\n")
            return event

    def events(self) -> list[TraceEvent]:
        with self._lock:
            return list(self._events)


def read_trace(path) -> list[TraceEvent]:
    source = Path(path)
    if not source.is_file():
        return []
    events = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            events.append(
                TraceEvent(
                    seq=int(row["seq"]),
                    event_type=str(row["event_type"]),
                    session_id=str(row.get("session_id", "default")),
                    agent_id=str(row.get("agent_id", "harness")),
                    payload=row.get("payload"),
                    ts=row.get("ts"),
                )
            )
    return events


def _payload_summary(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        text = payload
    else:
        try:
            text = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=_json_default,
            )
        except Exception:
            text = str(payload)
    if len(text) > 160:
        text = text[:157] + "..."
    return text


def format_trace(events) -> str:
    lines = []
    for event in events:
        if isinstance(event, TraceEvent):
            seq, event_type = event.seq, event.event_type
            agent_id, payload = event.agent_id, event.payload
        else:
            seq = event.get("seq", 0)
            event_type = event.get("event_type", "")
            agent_id = event.get("agent_id", "harness")
            payload = event.get("payload")
        summary = _payload_summary(payload)
        line = f"[{seq}] {event_type} ({agent_id})"
        if summary:
            line += f": {summary}"
        lines.append(line)
    return "\n".join(lines)


__all__ = ["TraceEvent", "TraceRecorder", "read_trace", "format_trace"]
