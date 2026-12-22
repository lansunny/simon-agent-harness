"""Legacy fixed Natural Plan English template parser and baseline adapter.

This module intentionally keeps the original template parsing semantics so
existing Natural Plan baseline scores remain comparable.  It is a baseline
adapter, not the general neuro-symbolic parser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .neuro_symbolic import SLOT_RE

DAY = r"Monday|Tuesday|Wednesday|Thursday|Friday"
_PROMPT_TIME = r"(?:[01]?\d|2[0-3]):(?:00|30)"


def minutes(value: str) -> int:
    hour, minute = map(int, value.split(":"))
    return hour * 60 + minute


def stamp(m: int) -> str:
    return f"{m // 60:02}:{m % 60:02}"


def format_slot(day: str, t: int, length: int) -> str:
    return f"{day}, {stamp(t)} - {stamp(t + length)}"


@dataclass(frozen=True)
class TemplateCalendarTool:
    days: tuple[str, ...]
    duration: int
    busy: tuple[tuple[str, int, int], ...]
    restrictions: tuple[tuple[str, int, int], ...]
    earliest: bool

    def conflict(self, day: str, start: int, end: int) -> str:
        if (
            day not in self.days
            or start < 540
            or end > 1020
            or end - start != self.duration
        ):
            return "Outside the requested days, working hours or duration."
        for source, windows in (
            ("Existing event", self.busy),
            ("Preference exclusion", self.restrictions),
        ):
            for d, left, right in windows:
                if day == d and left < end and start < right:
                    return (
                        f"{source} on {day} from {stamp(left)} to "
                        f"{stamp(right)} conflicts."
                    )
        return ""

    def candidates(self):
        for day in self.days:
            for t in range(540, 1021 - self.duration, 30):
                if not self.conflict(day, t, t + self.duration):
                    yield format_slot(day, t, self.duration)

    def issue(self, answer) -> str:
        match = SLOT_RE.fullmatch(answer.strip()) if isinstance(answer, str) else None
        if not match:
            return "Use exactly Weekday, HH:MM - HH:MM on a half-hour grid."
        day, start_s, end_s = match.groups()
        reason = self.conflict(day, minutes(start_s), minutes(end_s))
        if reason:
            return reason
        if (
            self.earliest
            and next(self.candidates(), None)
            != format_slot(day, minutes(start_s), self.duration)
        ):
            return "An earlier valid time exists. The request requires the earliest time."
        return ""

    def repair(self, answer) -> str:
        if self.issue(answer):
            return next(self.candidates(), "")
        return answer.strip() if isinstance(answer, str) else ""


# Backwards-compatible name from the original reference adapter.
Calendar = TemplateCalendarTool


def parse_template(prompt) -> TemplateCalendarTool:
    """Parse the fixed Natural Plan English template.

    The extraction logic mirrors the original ``calendar_tool.parse`` exactly
    for valid template prompts.  Invalid/colloquial prompts raise ValueError.
    """
    if not isinstance(prompt, str):
        raise ValueError("template prompt must be a string")
    try:
        head, rest = prompt.rsplit("TASK:", 1)[1].split(
            "Here are the existing schedules", 1
        )
        days = tuple(re.findall(DAY, head.split("9:00 to 17:00 on ")[1]))
        length = {
            "half an hour": 30,
            "one hour": 60,
        }[re.search(r"(half an hour|one hour) between", head)[0].split(" between")[0]]
        body, prefs = rest.split("Find a time", 1)[0].split("\n\n", 1)
        busy = []
        for line in body.splitlines():
            day = None
            for m in re.finditer(
                rf"({DAY}) during|({_PROMPT_TIME}) to ({_PROMPT_TIME})", line
            ):
                if m[1]:
                    day = m[1]
                else:
                    if not day:
                        raise ValueError("time without weekday")
                    busy.append((day, minutes(m[2]), minutes(m[3])))
        excluded = []
        for m in re.finditer(
            rf"({DAY})(?: (before|after) ({_PROMPT_TIME}))?", prefs
        ):
            left, right = 540, 1020
            if m[2] == "before":
                right = minutes(m[3])
            if m[2] == "after":
                left = minutes(m[3])
            excluded.append((m[1], left, right))
        return TemplateCalendarTool(
            days,
            length,
            tuple(busy),
            tuple(excluded),
            bool(re.search("earli?est|earlist", prefs)),
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            "prompt is not a valid fixed Natural Plan English template"
        ) from exc


parse = parse_template

__all__ = [
    "DAY",
    "TemplateCalendarTool",
    "Calendar",
    "parse_template",
    "parse",
    "minutes",
    "stamp",
    "format_slot",
    "SLOT_RE",
]
