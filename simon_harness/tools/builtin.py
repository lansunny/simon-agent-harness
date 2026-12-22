"""Offline sandbox tools for the scheduling and release domains."""

from __future__ import annotations

import copy
import re
from typing import Any

from .registry import SideEffectLevel, ToolRegistry, ToolSpec


_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})")
_DAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _parse_time(value: str) -> float | None:
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", value or "")
    if not match:
        return None
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60.0 + minute


def _slot_interval(value: Any):
    """Best-effort (day, start_min, end_min) extraction for collision checks."""
    if isinstance(value, dict):
        if "start" in value and "end" in value:
            start_raw, end_raw = value["start"], value["end"]
            day = value.get("day")
        elif "start_min" in value and "end_min" in value:
            start_raw, end_raw = value["start_min"], value["end_min"]
            day = value.get("day")
        else:
            return None
        if isinstance(start_raw, (int, float)) and isinstance(
            end_raw, (int, float)
        ):
            return (str(day).lower() if day else None, float(start_raw), float(end_raw))
        if isinstance(start_raw, str) and isinstance(end_raw, str):
            start = _parse_time(start_raw)
            end = _parse_time(end_raw)
            if start is not None and end is not None:
                return (
                    str(day).lower() if day else None,
                    start,
                    end,
                )
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        left, right = value
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return (None, float(left), float(right))
        if isinstance(left, str) and isinstance(right, str):
            start, end = _parse_time(left), _parse_time(right)
            if start is not None and end is not None:
                return (None, start, end)
        return None
    if isinstance(value, str):
        text = value.strip()
        tokens = _TIME_RE.findall(text)
        if len(tokens) >= 2:
            start = _parse_time(f"{tokens[0][0]}:{tokens[0][1]}")
            end = _parse_time(f"{tokens[1][0]}:{tokens[1][1]}")
            if start is not None and end is not None:
                lowered = text.lower()
                day = next((name for name in _DAY_NAMES if name in lowered), None)
                return (day, start, end)
    return None


def _overlaps(left: Any, right: Any) -> bool:
    if left == right:
        return True
    if isinstance(left, str) and isinstance(right, str):
        if left.strip() == right.strip():
            return True
    a, b = _slot_interval(left), _slot_interval(right)
    if a is None or b is None:
        return False
    day_a, start_a, end_a = a
    day_b, start_b, end_b = b
    if day_a and day_b and day_a != day_b:
        return False
    return start_a < end_b and start_b < end_a


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            if isinstance(item, bool):
                if item:
                    items.append(key)
            elif isinstance(item, (list, set, frozenset)):
                items.extend(item)
            elif isinstance(item, tuple):
                if len(item) == 2 and all(
                    isinstance(part, (str, int, float)) for part in item
                ):
                    items.append(item)
                else:
                    items.extend(item)
            else:
                items.append(item)
                if key not in str(item):
                    items.append(key)
        return items
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    return [value]


class SandboxEnv:
    """Clean offline state for two independent tool domains."""

    def __init__(
        self,
        calendar_busy=None,
        release_checks=None,
        *,
        held_slots=None,
        booked_slots=None,
        staged_drafts=None,
        published_releases=None,
    ) -> None:
        self.calendar_busy = (
            copy.deepcopy(calendar_busy)
            if calendar_busy is not None
            else []
        )
        self.held_slots: dict[str, Any] = (
            dict(held_slots) if held_slots is not None else {}
        )
        self.booked_slots: list[Any] = (
            list(booked_slots) if booked_slots is not None else []
        )
        self.release_checks: dict[str, dict[str, Any]] = (
            copy.deepcopy(release_checks)
            if release_checks is not None
            else {}
        )
        self.staged_drafts: dict[str, Any] = (
            dict(staged_drafts) if staged_drafts is not None else {}
        )
        self.published_releases: list[Any] = (
            list(published_releases)
            if published_releases is not None
            else []
        )

    # ------------------------------------------------------------------
    # Scheduling domain
    # ------------------------------------------------------------------
    @staticmethod
    def _arg(args: dict[str, Any], *names: str) -> Any:
        if not isinstance(args, dict):
            return None
        for name in names:
            if name in args:
                return args[name]
        return None

    def _busy_items(self) -> list[Any]:
        return _as_list(self.calendar_busy)

    def _slot_conflict(self, slot: Any, include_held: bool = True) -> bool:
        for busy in self._busy_items():
            if _overlaps(slot, busy):
                return True
        for booked in self.booked_slots:
            if _overlaps(slot, booked):
                return True
        if include_held:
            for held in self.held_slots.values():
                if _overlaps(slot, held):
                    return True
        return False

    def read_calendar(self, args=None, agent_id: str = "agent", hold_token=None):
        return {
            "calendar_busy": copy.deepcopy(self.calendar_busy),
            "held_slots": copy.deepcopy(self.held_slots),
            "booked_slots": copy.deepcopy(self.booked_slots),
        }

    def hold_slot(
        self,
        args=None,
        agent_id: str = "agent",
        hold_token: str | None = None,
    ):
        args = {} if args is None else args
        slot = self._arg(args, "slot", "time", "candidate")
        if slot is None:
            raise ValueError("slot is required")
        if hold_token is None:
            raise ValueError("hold_token is required")
        if self._slot_conflict(slot):
            raise ValueError("slot collision")
        self.held_slots[hold_token] = copy.deepcopy(slot)
        return {"hold_token": hold_token, "slot": copy.deepcopy(slot)}

    def rollback_hold_slot(
        self,
        payload=None,
        agent_id: str = "agent",
        hold_token: str | None = None,
    ):
        token = hold_token
        if token is None and isinstance(payload, dict):
            token = payload.get("hold_token")
        if token is None:
            return False
        self.held_slots.pop(token, None)
        return True

    def book_slot(
        self,
        args=None,
        agent_id: str = "agent",
        hold_token: str | None = None,
    ):
        args = {} if args is None else args
        slot = self._arg(args, "slot", "time", "candidate")
        if slot is None:
            raise ValueError("slot is required")
        if self._slot_conflict(slot):
            raise ValueError("slot collision")
        committed = copy.deepcopy(slot)
        self.booked_slots.append(committed)
        return {
            "booked": True,
            "slot": copy.deepcopy(committed),
            "booked_slots": copy.deepcopy(self.booked_slots),
        }

    # ------------------------------------------------------------------
    # Release domain
    # ------------------------------------------------------------------
    def inspect_release_checks(
        self, args=None, agent_id: str = "agent", hold_token=None
    ):
        args = {} if args is None else args
        artifact = self._arg(args, "artifact", "name", "release", "id")
        if artifact is not None:
            if artifact not in self.release_checks:
                raise KeyError(f"unknown artifact: {artifact}")
            return copy.deepcopy(self.release_checks[artifact])
        return copy.deepcopy(self.release_checks)

    def stage_release_draft(
        self,
        args=None,
        agent_id: str = "agent",
        hold_token: str | None = None,
    ):
        args = {} if args is None else args
        if hold_token is None:
            raise ValueError("hold_token is required")
        if "draft" in args:
            draft = copy.deepcopy(args["draft"])
        elif "content" in args:
            draft = copy.deepcopy(args["content"])
        else:
            draft = copy.deepcopy(args)
        self.staged_drafts[hold_token] = draft
        return {"hold_token": hold_token, "draft": copy.deepcopy(draft)}

    def rollback_stage_release_draft(
        self,
        payload=None,
        agent_id: str = "agent",
        hold_token: str | None = None,
    ):
        token = hold_token
        if token is None and isinstance(payload, dict):
            token = payload.get("hold_token")
        if token is None:
            return False
        self.staged_drafts.pop(token, None)
        return True

    def publish_release(
        self,
        args=None,
        agent_id: str = "agent",
        hold_token: str | None = None,
    ):
        args = {} if args is None else args
        artifact = self._arg(args, "artifact", "name", "release", "id")
        if artifact is None:
            raise ValueError("artifact is required")
        for published in self.published_releases:
            if isinstance(published, dict):
                existing = published.get("artifact")
            else:
                existing = published
            if existing == artifact:
                raise ValueError("duplicate release")
        if artifact in self.release_checks:
            checks = self.release_checks[artifact]
            if not isinstance(checks, dict) or not (
                checks.get("tests_ok") and checks.get("review_ok")
            ):
                raise ValueError("release checks not passed")
        draft = args.get("draft", args.get("content"))
        if draft is None:
            # A staged draft for this artifact, if any, is used as fallback.
            for value in self.staged_drafts.values():
                if isinstance(value, dict) and value.get("artifact") == artifact:
                    draft = value.get("draft", value.get("content"))
                    break
        release = {"artifact": artifact, "draft": copy.deepcopy(draft)}
        self.published_releases.append(release)
        return copy.deepcopy(release)


def build_default_registry(env: SandboxEnv | None = None):
    environment = env if env is not None else SandboxEnv()
    registry = ToolRegistry()
    specs = (
        ToolSpec(
            name="read_calendar",
            description="Read the offline calendar busy/held/booked state.",
            side_effect=SideEffectLevel.READ_ONLY,
            handler=environment.read_calendar,
            domain="scheduling",
            schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="hold_slot",
            description="Temporarily hold a scheduling slot (reversible).",
            side_effect=SideEffectLevel.REVERSIBLE_HOLD,
            handler=environment.hold_slot,
            rollback_handler=environment.rollback_hold_slot,
            domain="scheduling",
            schema={
                "type": "object",
                "properties": {"slot": {"type": "string"}},
                "required": ["slot"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="book_slot",
            description="Irreversibly commit a scheduling slot.",
            side_effect=SideEffectLevel.IRREVERSIBLE_COMMIT,
            handler=environment.book_slot,
            domain="scheduling",
            schema={
                "type": "object",
                "properties": {"slot": {"type": "string"}},
                "required": ["slot"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="inspect_release_checks",
            description="Inspect release test/review checks.",
            side_effect=SideEffectLevel.READ_ONLY,
            handler=environment.inspect_release_checks,
            domain="release",
            schema={
                "type": "object",
                "properties": {"artifact": {"type": "string"}},
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="stage_release_draft",
            description="Stage a release draft in a reversible hold.",
            side_effect=SideEffectLevel.REVERSIBLE_HOLD,
            handler=environment.stage_release_draft,
            rollback_handler=environment.rollback_stage_release_draft,
            domain="release",
            schema={
                "type": "object",
                "properties": {
                    "artifact": {"type": "string"},
                    "draft": {"type": "string"},
                },
                "required": ["artifact", "draft"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="publish_release",
            description="Irreversibly publish a checked release.",
            side_effect=SideEffectLevel.IRREVERSIBLE_COMMIT,
            handler=environment.publish_release,
            domain="release",
            schema={
                "type": "object",
                "properties": {
                    "artifact": {"type": "string"},
                    "draft": {"type": "string"},
                },
                "required": ["artifact"],
                "additionalProperties": False,
            },
        ),
    )
    for spec in specs:
        registry.register(spec)
    return registry, environment


__all__ = ["SandboxEnv", "build_default_registry"]
