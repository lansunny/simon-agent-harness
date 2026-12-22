"""Strict neuro-symbolic scheduling core.

The module separates three concerns:
1. strict symbolic parsing/validation of a scheduling specification;
2. deterministic solving with an auditable earliest-slot certificate; and
3. bounded proposal verification with optional one-shot repair/fallback.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
VALID_DURATIONS = (30, 60, 90)
REQUIRED_SPEC_KEYS = (
    "weekday",
    "work_start",
    "work_end",
    "duration_min",
    "busy_intervals",
    "avoid_intervals",
    "earliest_required",
)

_DAY_PATTERN = "|".join(WEEKDAYS)
_SLOT_TIME = r"(?:(?:[01]\d|2[0-3]):(?:00|30)|24:00)"
SLOT_RE = re.compile(rf"^({_DAY_PATTERN}), ({_SLOT_TIME}) - ({_SLOT_TIME})$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")


def parse_time(value: Any) -> int:
    """Parse strict 24-hour HH:MM on a 30-minute grid, 00:00 through 24:00."""
    if not isinstance(value, str) or not _TIME_RE.fullmatch(value):
        raise ValueError(
            f"invalid time {value!r}: expected strict 24-hour HH:MM on a 30-minute grid"
        )
    if value == "24:00":
        return 1440
    hour = int(value[:2])
    minute = int(value[3:])
    if hour > 23 or minute not in (0, 30):
        raise ValueError(
            f"invalid time {value!r}: expected strict 24-hour HH:MM on a 30-minute grid"
        )
    return hour * 60 + minute


def format_time(minutes: int) -> str:
    if minutes == 1440:
        return "24:00"
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def format_slot(weekday: str, start_min: int, end_min: int) -> str:
    return f"{weekday}, {format_time(start_min)} - {format_time(end_min)}"


def merge_intervals(intervals: Any) -> list[tuple[int, int]]:
    ordered = sorted(intervals)
    merged: list[list[int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    return [(start, end) for start, end in merged]


def strip_code_fences(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", stripped)
        if stripped.endswith("```"):
            stripped = stripped[:-3]
        stripped = stripped.strip()
    return stripped


def parse_json_spec(text: Any) -> tuple[Any | None, str]:
    """Strip optional markdown fences and parse JSON, returning (obj, issue)."""
    raw = strip_code_fences(text)
    if not raw:
        return None, (
            "Empty response; expected a JSON object with the required scheduling fields."
        )
    try:
        parsed = json.loads(raw)
    except Exception as exc:  # json.JSONDecodeError is a ValueError subclass
        message = getattr(exc, "msg", str(exc))
        return None, f"Invalid JSON: {message}"
    return parsed, ""


def _parse_intervals(raw: Any, field: str):
    parsed = []
    for idx, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None, (
                f"{field}[{idx}] must be a two-element [start, end] interval "
                "of HH:MM strings."
            )
        start_s, end_s = item
        try:
            start = parse_time(start_s)
        except ValueError as exc:
            return None, f"{field}[{idx}][0]: {exc}."
        try:
            end = parse_time(end_s)
        except ValueError as exc:
            return None, f"{field}[{idx}][1]: {exc}."
        if not start < end:
            return None, (
                f"{field}[{idx}] must have start < end "
                f"(got {start_s} to {end_s})."
            )
        parsed.append((start, end))
    return parsed, ""


def _validate_structure(spec: Any):
    if not isinstance(spec, dict):
        return None, (
            "Spec must be a JSON object with the required scheduling fields."
        )
    missing = [key for key in REQUIRED_SPEC_KEYS if key not in spec]
    if missing:
        return None, "Missing required key(s): " + ", ".join(missing) + "."
    weekday = spec["weekday"]
    if not isinstance(weekday, str) or weekday not in WEEKDAYS:
        return None, (
            "weekday must be one of Monday, Tuesday, Wednesday, Thursday, Friday."
        )
    try:
        work_start = parse_time(spec["work_start"])
    except ValueError as exc:
        return None, f"work_start: {exc}."
    try:
        work_end = parse_time(spec["work_end"])
    except ValueError as exc:
        return None, f"work_end: {exc}."
    if not work_start < work_end:
        return None, "work_start must be earlier than work_end."
    duration = spec["duration_min"]
    if type(duration) is not int or duration not in VALID_DURATIONS:
        return None, "duration_min must be an integer in {30, 60, 90}."
    earliest = spec["earliest_required"]
    if type(earliest) is not bool:
        return None, "earliest_required must be a boolean (true or false)."
    normalized_intervals = {}
    for field in ("busy_intervals", "avoid_intervals"):
        raw = spec[field]
        if not isinstance(raw, (list, tuple)):
            return None, (
                f'{field} must be a list of ["HH:MM", "HH:MM"] intervals.'
            )
        parsed, issue = _parse_intervals(raw, field)
        if issue:
            return None, issue
        normalized_intervals[field] = [[start_s, end_s] for start_s, end_s in raw]
    normalized = {
        "weekday": weekday,
        "work_start": spec["work_start"],
        "work_end": spec["work_end"],
        "duration_min": duration,
        "busy_intervals": normalized_intervals["busy_intervals"],
        "avoid_intervals": normalized_intervals["avoid_intervals"],
        "earliest_required": earliest,
    }
    return normalized, ""


def _feasible_slots(normalized: dict[str, Any]) -> list[tuple[int, int]]:
    work_start = parse_time(normalized["work_start"])
    work_end = parse_time(normalized["work_end"])
    duration = normalized["duration_min"]
    blocked = []
    for field in ("busy_intervals", "avoid_intervals"):
        for start_s, end_s in normalized[field]:
            blocked.append((parse_time(start_s), parse_time(end_s)))
    blocked = merge_intervals(blocked)
    slots = []
    t = work_start
    while t + duration <= work_end:
        end = t + duration
        if not any(b_start < end and t < b_end for b_start, b_end in blocked):
            slots.append((t, end))
        t += 30
    return slots


def validate_spec(spec: Any) -> tuple[dict[str, Any] | None, str]:
    """Return (normalized_spec, "") if valid, else (None, issue_string)."""
    normalized, issue = _validate_structure(spec)
    if issue:
        return None, issue
    if not _feasible_slots(normalized):
        return None, (
            "No feasible slot on the 30-minute grid: busy_intervals and "
            "avoid_intervals block every placement of the requested duration "
            "within work hours."
        )
    return normalized, ""


def solve_spec(spec: Any) -> dict[str, Any]:
    """Solve a valid spec and return all feasible slots plus a certificate."""
    normalized, issue = _validate_structure(spec)
    if issue:
        raise ValueError(issue)
    slots = _feasible_slots(normalized)
    if not slots:
        raise ValueError(
            "No feasible slot on the 30-minute grid: busy_intervals and "
            "avoid_intervals block every placement of the requested duration "
            "within work hours."
        )
    work_start = parse_time(normalized["work_start"])
    weekday = normalized["weekday"]
    duration = normalized["duration_min"]
    busy = [
        (parse_time(s), parse_time(e)) for s, e in normalized["busy_intervals"]
    ]
    avoid = [
        (parse_time(s), parse_time(e)) for s, e in normalized["avoid_intervals"]
    ]
    first_start, first_end = slots[0]
    earliest_slot = format_slot(weekday, first_start, first_end)

    if normalized["earliest_required"]:
        blocked_entries = []
        t = work_start
        while t < first_start:
            end = t + duration
            reasons = []
            blocked_by = []
            for kind, intervals in (("busy", busy), ("avoid", avoid)):
                for b_start, b_end in intervals:
                    if b_start < end and t < b_end:
                        reasons.append(
                            f"{kind} {format_time(b_start)}-{format_time(b_end)}"
                        )
                        blocked_by.append(
                            {
                                "kind": kind,
                                "start": format_time(b_start),
                                "end": format_time(b_end),
                                "start_min": b_start,
                                "end_min": b_end,
                            }
                        )
            if not reasons:
                reasons.append("not a feasible 30-minute-grid placement")
            blocked_entries.append(
                {
                    "start_min": t,
                    "end_min": end,
                    "slot": format_slot(weekday, t, end),
                    "range": f"{format_time(t)}-{format_time(end)}",
                    "reasons": reasons,
                    "blocked_by": blocked_by,
                }
            )
            t += 30
        if blocked_entries:
            summary = (
                "All earlier slots are blocked: "
                + "; ".join(
                    f"{entry['range']} blocked by " + ", ".join(entry["reasons"])
                    for entry in blocked_entries
                )
                + f". Earliest feasible slot is {earliest_slot}."
            )
        else:
            summary = (
                "All earlier slots are blocked: no earlier grid starts exist. "
                f"Earliest feasible slot is {earliest_slot}."
            )
        certificate = {
            "kind": "earliest",
            "earliest_required": True,
            "selected_slot": earliest_slot,
            "selected_start_min": first_start,
            "selected_end_min": first_end,
            "feasible_count": len(slots),
            "all_earlier_blocked": True,
            "blocked_earlier": blocked_entries,
            "blocked_slots": blocked_entries,
            "summary": summary,
        }
    else:
        summary = (
            f"First feasible slot selected ({earliest_slot}); "
            "earliest_required=false."
        )
        certificate = {
            "kind": "arbitrary_feasible",
            "earliest_required": False,
            "selected_slot": earliest_slot,
            "selected_start_min": first_start,
            "selected_end_min": first_end,
            "feasible_count": len(slots),
            "all_earlier_blocked": False,
            "blocked_earlier": [],
            "blocked_slots": [],
            "summary": summary,
        }
    return {
        "weekday": weekday,
        "duration_min": duration,
        "feasible_slots": slots,
        "earliest_slot": earliest_slot,
        "start_min": first_start,
        "end_min": first_end,
        "certificate": certificate,
    }


def check_slot_against_spec(slot_str: Any, spec: Any) -> dict[str, Any]:
    """Check one predicted slot string against a scheduling spec."""
    result = {
        "format_ok": False,
        "legal_feasible": False,
        "strict_target_match": False,
        "reason": "",
    }
    if not isinstance(slot_str, str):
        result["reason"] = "answer is not a string"
        return result
    text = slot_str.strip()
    match = SLOT_RE.fullmatch(text)
    if not match:
        result["reason"] = (
            "format must be exactly one 'Weekday, HH:MM - HH:MM' slot with "
            "no extra text, negation, or multiple candidates"
        )
        return result
    result["format_ok"] = True
    weekday, start_s, end_s = match.groups()
    try:
        start = parse_time(start_s)
        end = parse_time(end_s)
    except Exception:
        result["reason"] = "invalid time in slot"
        return result
    normalized, issue = validate_spec(spec)
    if normalized is None:
        result["reason"] = f"invalid ground-truth spec: {issue}"
        return result
    work_start = parse_time(normalized["work_start"])
    work_end = parse_time(normalized["work_end"])
    duration = normalized["duration_min"]
    if weekday != normalized["weekday"]:
        result["reason"] = f"wrong weekday: expected {normalized['weekday']}"
        return result
    if end - start != duration:
        result["reason"] = f"wrong duration: expected {duration} minutes"
        return result
    if start < work_start or end > work_end:
        result["reason"] = (
            f"outside work hours {normalized['work_start']} - "
            f"{normalized['work_end']}"
        )
        return result
    merged_by_kind = {}
    for field in ("busy_intervals", "avoid_intervals"):
        merged_by_kind[field] = merge_intervals(
            [(parse_time(s), parse_time(e)) for s, e in normalized[field]]
        )
    for field in ("busy_intervals", "avoid_intervals"):
        for b_start, b_end in merged_by_kind[field]:
            if b_start < end and start < b_end:
                label = "busy" if field == "busy_intervals" else "avoid"
                result["reason"] = (
                    f"overlaps {label} interval "
                    f"{format_time(b_start)} - {format_time(b_end)}"
                )
                return result
    result["legal_feasible"] = True
    if normalized["earliest_required"]:
        earliest_start = _feasible_slots(normalized)[0][0]
        if start != earliest_start:
            result["reason"] = (
                "not the earliest feasible slot; required earliest start is "
                f"{format_time(earliest_start)}"
            )
            return result
    result["strict_target_match"] = True
    result["reason"] = ""
    return result


class Tool(Protocol):
    def issue(self, answer: str) -> str: ...

    def repair(self, answer: str) -> str: ...


@dataclass(frozen=True)
class Decision:
    value: str
    reason: str
    source: str


def verify(tool: Tool, proposal: Any, retry=None, fallback: bool = True) -> Decision:
    """Verify a proposal with optional one retry and solver fallback."""
    reason = tool.issue(proposal)
    if not reason:
        return Decision(proposal, "", "initial")
    if retry is not None:
        proposal = retry(proposal, reason)
        reason = tool.issue(proposal)
        if not reason:
            return Decision(proposal, "", "retry")
    if fallback:
        repaired = tool.repair(proposal)
        if repaired and not tool.issue(repaired):
            return Decision(repaired, reason, "solver")
    return Decision("", reason, "abstain")


__all__ = [
    "WEEKDAYS",
    "VALID_DURATIONS",
    "SLOT_RE",
    "parse_time",
    "format_time",
    "format_slot",
    "merge_intervals",
    "strip_code_fences",
    "parse_json_spec",
    "validate_spec",
    "solve_spec",
    "check_slot_against_spec",
    "Tool",
    "Decision",
    "verify",
]
