"""Deterministic bilingual task and reply parsing for durable sessions.

The local parser is conservative and explainable: it never invents approval,
never treats a cancellation as approval, and requires explicit clock-time
receipts for evidence updates.  An optional live path calls a supplied or
configured OpenAI-compatible client and validates its JSON response against a
strict deterministic schema.  Local fallback happens only when explicitly
requested with ``fallback_to_local=True``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


_CLOCK_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_RANGE_RE = re.compile(
    r"(?<!\d)(\d{1,2}):(\d{2})\s*[-~—–至到]\s*(\d{1,2}):(\d{2})(?!\d)"
)
_CLAUSE_SPLIT_RE = re.compile(r"[，,；;。\.\n]+")
_VALID_INTENTS = {
    "empty",
    "cancel",
    "defer",
    "approve",
    "provide_evidence",
    "update_constraint",
    "unknown",
}


@dataclass(frozen=True)
class ParsedTask:
    title: str
    goals: tuple[dict, ...]
    duration_min: int
    deadline_min: int
    earliest_required: bool
    work_start: str
    work_end: str
    requires_review: bool
    evidence_missing: bool
    requested_slot: str | None
    busy_intervals: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ParsedReply:
    intent: str
    raw_text: str
    yes_slots: tuple[str, ...] = ()
    no_slots: tuple[str, ...] = ()
    new_slot: str | None = None
    new_deadline_min: int | None = None
    approved: bool = False
    earliest_required: bool | None = None
    reason: str = ""


def _clock_parts(hour_s: str, minute_s: str) -> int | None:
    hour, minute = int(hour_s), int(minute_s)
    if hour == 24 and minute == 0:
        return 1440
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60 + minute


def _clock_text(hour_s: str, minute_s: str) -> str | None:
    minutes = _clock_parts(hour_s, minute_s)
    if minutes is None or minutes > 1439:
        return None
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _clock_matches(text: str) -> list[tuple[int, int, int, str]]:
    matches: list[tuple[int, int, int, str]] = []
    for match in _CLOCK_RE.finditer(text):
        minutes = _clock_parts(match.group(1), match.group(2))
        if minutes is None:
            continue
        matches.append(
            (
                match.start(),
                match.end(),
                minutes,
                f"{minutes // 60:02d}:{minutes % 60:02d}",
            )
        )
    return matches


def _inside_spans(
    start: int, end: int, spans: list[tuple[int, int]]
) -> bool:
    return any(
        span_start <= start and end <= span_end
        for span_start, span_end in spans
    )


def _parse_duration(text: str) -> int:
    patterns = (
        (
            r"(\d+(?:\.\d+)?)\s*(?:个)?小时",
            60.0,
        ),
        (
            r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)(?![A-Za-z])",
            60.0,
        ),
        (
            r"(\d+(?:\.\d+)?)\s*(?:分钟|分)",
            1.0,
        ),
        (
            r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|min)(?![A-Za-z])",
            1.0,
        ),
    )
    for pattern, factor in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = int(round(float(match.group(1)) * factor))
            if value > 0:
                return value
    lowered = text.lower()
    if "半小时" in lowered or "半个小时" in lowered:
        return 30
    if "一小时" in lowered or "一个小时" in lowered:
        return 60
    return 30


def _parse_work_window(text: str) -> tuple[str, str, list[tuple[int, int]]]:
    match = re.search(
        r"(?:工作|上班|office|work)\s*(?:时间|时段|hours?)?\s*[:：]?\s*"
        r"(\d{1,2}):(\d{2})\s*[-~—–至到]\s*(\d{1,2}):(\d{2})",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        start = _clock_text(match.group(1), match.group(2))
        end = _clock_text(match.group(3), match.group(4))
        if start and end and start < end:
            return start, end, [match.span()]
    return "09:00", "17:00", []


def _parse_busy_intervals(
    text: str,
) -> tuple[tuple[tuple[int, int], ...], list[tuple[int, int]]]:
    intervals: list[tuple[int, int]] = []
    spans: list[tuple[int, int]] = []
    busy_cue = re.compile(
        r"busy|occupied|blocked|忙|有会|冲突|不可用",
        flags=re.IGNORECASE,
    )
    busy_context = False
    offset = 0
    for clause_match in _CLAUSE_SPLIT_RE.finditer(text):
        clause_end = clause_match.start()
        clause = text[offset:clause_end]
        clause_start = offset
        offset = clause_match.end()
        if not clause.strip():
            continue
        cue = bool(busy_cue.search(clause)) or clause.strip().lower().startswith(
            "busy"
        )
        if cue:
            busy_context = True
        if not (cue or busy_context):
            continue
        ranges = list(_RANGE_RE.finditer(clause))
        if ranges:
            for match in ranges:
                start = _clock_parts(match.group(1), match.group(2))
                end = _clock_parts(match.group(3), match.group(4))
                if start is not None and end is not None and start < end:
                    intervals.append((start, end))
                    spans.append(
                        (
                            clause_start + match.start(),
                            clause_start + match.end(),
                        )
                    )
            continue
        clocks = list(_CLOCK_RE.finditer(clause))
        if cue and len(clocks) >= 2:
            start = _clock_parts(clocks[0].group(1), clocks[0].group(2))
            end = _clock_parts(clocks[1].group(1), clocks[1].group(2))
            if start is not None and end is not None and start < end:
                intervals.append((start, end))
                spans.append(
                    (
                        clause_start + clocks[0].start(),
                        clause_start + clocks[1].end(),
                    )
                )
    # Include the trailing clause after the final punctuation separator.
    tail = text[offset:]
    if tail.strip():
        cue = bool(busy_cue.search(tail)) or tail.strip().lower().startswith(
            "busy"
        )
        if cue or busy_context:
            ranges = list(_RANGE_RE.finditer(tail))
            if ranges:
                for match in ranges:
                    start = _clock_parts(match.group(1), match.group(2))
                    end = _clock_parts(match.group(3), match.group(4))
                    if start is not None and end is not None and start < end:
                        intervals.append((start, end))
                        spans.append(
                            (
                                offset + match.start(),
                                offset + match.end(),
                            )
                        )
    unique = tuple(sorted(set(intervals)))
    return unique, spans


def _parse_deadline(
    text: str,
    excluded_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, list[tuple[int, int]], set[str]]:
    lowered = text.lower()
    patterns = (
        r"(?:截止|deadline|due|until)\s*(?:时间|时间点|是|为|到|:|：)?\s*"
        r"(\d{1,2}):(\d{2})",
        r"(\d{1,2}):(\d{2})\s*(?:之前|以前|前|截止|deadline|due)",
        r"(?:截止|deadline|due)\s*(?:时间|分钟|偏移|是|为|到|:|：)?\s*"
        r"(\d+)(?!\d)",
    )
    for index, pattern in enumerate(patterns):
        match = re.search(pattern, lowered, flags=re.IGNORECASE)
        if not match:
            continue
        if index < 2:
            minutes = _clock_parts(match.group(1), match.group(2))
            if minutes is None:
                continue
            clock = f"{minutes // 60:02d}:{minutes % 60:02d}"
            return minutes, [match.span()], {clock}
        return int(match.group(1)), [], set()
    clocks = _clock_matches(text)
    excluded = excluded_spans or []
    late = [
        item
        for item in clocks
        if item[2] >= 16 * 60
        and not _inside_spans(item[0], item[1], excluded)
    ]
    if late:
        _start, _end, minutes, clock = late[0]
        return minutes, [(late[0][0], late[0][1])], {clock}
    return 300, [], set()


def _parse_requested_slot(
    text: str,
    excluded_spans: list[tuple[int, int]],
    deadline_tokens: set[str],
) -> str | None:
    cue_patterns = (
        r"(?:约|安排|预约|订|slot|book|at|@)\s*(?:在|于|时间|:|：)?\s*"
        r"(\d{1,2}):(\d{2})",
        r"(\d{1,2}):(\d{2})\s*(?:开会|会议|面试|沟通|安排|开始)",
    )
    for pattern in cue_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            clock = _clock_text(match.group(1), match.group(2))
            if clock is None:
                continue
            if _inside_spans(match.start(), match.end(), excluded_spans):
                continue
            if clock in deadline_tokens:
                continue
            return clock
    for match in _CLOCK_RE.finditer(text):
        if _inside_spans(match.start(), match.end(), excluded_spans):
            continue
        clock = _clock_text(match.group(1), match.group(2))
        if clock is None or clock in deadline_tokens:
            continue
        return clock
    return None


def _extract_title(text: str) -> str:
    first = re.split(r"[，,；;。\n]", text.strip(), maxsplit=1)[0]
    title = first or text.strip()
    cleanup_patterns = (
        r"\d+(?:\.\d+)?\s*(?:个)?(?:分钟|分|小时)",
        r"\d+(?:\.\d+)?\s*(?:minutes?|mins?|min|hours?|hrs?|h)(?![A-Za-z])",
        r"(?:截止|deadline|due)\s*(?:时间|分钟|偏移|是|为|到|:|：)?\s*\d+(?::\d{2})?",
        r"(?:最早|尽快|earliest|asap)",
        r"(?:需要确认|需确认|需要审批|需审批|审核|confirm|confirmed|review|approval)",
        r"(\d{1,2}):(\d{2})",
        r"(?:工作|上班|office|work)\s*(?:时间|时段|hours?)?\s*[:：]?\s*\d{1,2}:\d{2}\s*[-~—–至到]\s*\d{1,2}:\d{2}",
    )
    for pattern in cleanup_patterns:
        title = re.sub(pattern, " ", title, flags=re.IGNORECASE)
    title = re.sub(r"\s+", " ", title).strip(" :：,，.。;；-")
    title = re.sub(
        r"^(?:请|帮我|麻烦|please)\s*", "", title, flags=re.IGNORECASE
    ).strip()
    if not title:
        title = text.strip()[:60] or "task"
    return title


def _local_parse_task(prompt: str) -> ParsedTask:
    text = str(prompt or "")
    lowered = text.lower()
    work_start, work_end, work_spans = _parse_work_window(text)
    busy_intervals, busy_spans = _parse_busy_intervals(text)
    deadline_min, deadline_spans, deadline_tokens = _parse_deadline(
        text, [*work_spans, *busy_spans]
    )
    duration_min = _parse_duration(text)
    earliest_required = bool(
        re.search(r"最早|尽快|earliest|asap", lowered)
    )
    requires_review = bool(
        re.search(
            r"需要确认|需确认|需要审批|需审批|审核|confirm|review|approval",
            lowered,
        )
    )
    evidence_missing = bool(
        earliest_required
        or re.search(
            r"证据缺失|缺少证据|证据不足|未确认时间|"
            r"evidence\s+missing|missing\s+evidence",
            lowered,
        )
    )
    excluded_spans = [
        *work_spans,
        *busy_spans,
        *deadline_spans,
    ]
    requested_slot = _parse_requested_slot(
        text, excluded_spans, deadline_tokens
    )
    title = _extract_title(text)
    goal = {
        "goal_id": title,
        "deadline": int(deadline_min),
        "review": 15 if requires_review else 5,
        "remote": max(5, min(60, int(duration_min))),
        "local": max(5, min(75, int(duration_min) + 10)),
        "miss": 100 if requires_review else 60,
        "quality": 5,
    }
    return ParsedTask(
        title=title,
        goals=(goal,),
        duration_min=int(duration_min),
        deadline_min=int(deadline_min),
        earliest_required=earliest_required,
        work_start=work_start,
        work_end=work_end,
        requires_review=requires_review,
        evidence_missing=evidence_missing,
        requested_slot=requested_slot,
        busy_intervals=busy_intervals,
    )


_CANCEL_CN = (
    "取消",
    "不要安排",
    "别安排",
    "不需要",
    "算了",
    "拒绝",
    "不同意",
    "不约",
    "撤销",
    "作废",
    "放弃",
)
_CANCEL_EN = (
    "cancel",
    "do not schedule",
    "don't schedule",
    "dont schedule",
    "reject",
    "abort",
    "never mind",
    "no thanks",
    "decline",
)
_DEFER_CN = (
    "我还没决定",
    "还没决定",
    "还没想好",
    "再想想",
    "再等等",
    "稍后决定",
    "暂不决定",
    "先等等",
    "不确定",
    "待定",
    "等会儿",
)
_DEFER_EN = (
    "not sure",
    "undecided",
    "haven't decided",
    "have not decided",
    "let me think",
    "later",
    "defer",
    "wait",
    "pending",
)
_APPROVE_CN = (
    "同意安排",
    "同意",
    "确认安排",
    "确认",
    "批准",
    "可以安排",
    "好的，安排",
    "好的,安排",
    "好的",
    "好吧",
    "没问题，安排",
    "没问题,安排",
    "没问题",
    "行",
    "好",
    "可以",
)
_APPROVE_EN = (
    "approve",
    "approved",
    "confirm",
    "confirmed",
    "go ahead",
    "proceed",
    "yes",
    "sounds good",
    "ok",
    "okay",
)


def _contains_en_word(text: str, phrase: str) -> bool:
    if " " in phrase or "'" in phrase:
        return phrase in text
    return (
        re.search(
            rf"(?<![A-Za-z]){re.escape(phrase)}(?![A-Za-z])",
            text,
        )
        is not None
    )


def _has_negative_cue(text: str) -> bool:
    lowered = text.lower()
    if "no problem" in lowered or "not a problem" in lowered:
        return False
    cn = ("不行", "没空", "有事", "冲突", "忙", "不可", "排除", "占")
    if any(phrase in text for phrase in cn):
        return True
    en_patterns = (
        r"(?<![A-Za-z])no(?![A-Za-z])",
        r"(?<![A-Za-z])busy(?![A-Za-z])",
        r"(?<![A-Za-z])unavailable(?![A-Za-z])",
        r"(?<![A-Za-z])conflict(?![A-Za-z])",
        r"(?<![A-Za-z])not\s+free(?![A-Za-z])",
    )
    return any(re.search(pattern, lowered) for pattern in en_patterns)


def _has_positive_cue(text: str) -> bool:
    lowered = text.lower()
    cn = ("可以", "行", "有空", "没问题")
    if any(phrase in text for phrase in cn):
        return True
    en_patterns = (
        r"(?<![A-Za-z])ok(?![A-Za-z])",
        r"(?<![A-Za-z])okay(?![A-Za-z])",
        r"(?<![A-Za-z])available(?![A-Za-z])",
        r"(?<![A-Za-z])free(?![A-Za-z])",
        r"(?<![A-Za-z])yes(?![A-Za-z])",
        r"(?<![A-Za-z])sounds good(?![A-Za-z])",
    )
    return any(re.search(pattern, lowered) for pattern in en_patterns)


def _extract_reply_deadline(text: str) -> int | None:
    lowered = text.lower()
    match = re.search(
        r"(?:截止|deadline|due)\s*"
        r"(?:改为|改成|改到|调整到|调整至|to|:|：)?\s*(\d+)(?!\d)",
        lowered,
    )
    if match:
        return int(match.group(1))
    match = re.search(
        r"(?:截止|deadline|due)\s*"
        r"(?:改为|改成|改到|调整到|调整至|to|:|：)?\s*"
        r"(\d{1,2}):(\d{2})",
        lowered,
    )
    if match:
        return _clock_parts(match.group(1), match.group(2))
    return None


def _local_parse_reply(reply_text: str) -> ParsedReply:
    raw = "" if reply_text is None else str(reply_text)
    text = raw.strip()
    if not text:
        return ParsedReply(
            intent="empty",
            raw_text=raw,
            approved=False,
            reason="empty reply",
        )
    lowered = text.lower()

    if any(phrase in text for phrase in _CANCEL_CN) or any(
        phrase in lowered
        if " " in phrase or "'" in phrase
        else _contains_en_word(lowered, phrase)
        for phrase in _CANCEL_EN
    ):
        return ParsedReply(
            intent="cancel",
            raw_text=raw,
            approved=False,
            reason="explicit cancellation",
        )

    if any(phrase in text for phrase in _DEFER_CN) or any(
        phrase in lowered
        if " " in phrase or "'" in phrase
        else _contains_en_word(lowered, phrase)
        for phrase in _DEFER_EN
    ):
        return ParsedReply(
            intent="defer",
            raw_text=raw,
            approved=False,
            reason="undecided or deferral",
        )

    yes_slots: list[str] = []
    no_slots: list[str] = []
    new_slot: str | None = None
    new_deadline_min = _extract_reply_deadline(text)
    earliest_required: bool | None = (
        True
        if re.search(r"最早|earliest", lowered)
        else None
    )
    update_requested = False

    for clause_match in re.finditer(
        r"[^，,；;。\.\n]+", text
    ):
        clause = clause_match.group(0).strip()
        if not clause:
            continue
        clause_lower = clause.lower()
        clocks = _clock_matches(clause)
        clock_values: list[str] = []
        for _start, _end, _minutes, clock in clocks:
            if clock not in clock_values:
                clock_values.append(clock)

        update_match = re.search(
            r"改到|改成|换成|调整到|调整至|"
            r"reschedule\s+to|move\s+to|change\s+to",
            clause_lower,
        )
        if re.search(r"最早|earliest", clause_lower):
            earliest_required = True
        if update_match and clock_values:
            # Prefer the first clock at or after the reschedule cue.
            after = [
                clock
                for start, _end, _minutes, clock in clocks
                if start >= update_match.start()
            ]
            new_slot = after[0] if after else clock_values[0]
            update_requested = True

        if not clock_values:
            continue

        negative = _has_negative_cue(clause)
        positive = _has_positive_cue(clause)
        if update_match and new_slot in clock_values:
            if positive and not negative:
                for clock in clock_values:
                    if clock not in yes_slots:
                        yes_slots.append(clock)
            continue
        if negative:
            for clock in clock_values:
                if clock not in no_slots:
                    no_slots.append(clock)
        elif positive:
            for clock in clock_values:
                if clock not in yes_slots:
                    yes_slots.append(clock)

    if update_requested and new_slot is not None:
        return ParsedReply(
            intent="update_constraint",
            raw_text=raw,
            yes_slots=tuple(yes_slots),
            no_slots=tuple(no_slots),
            new_slot=new_slot,
            new_deadline_min=new_deadline_min,
            approved=bool(yes_slots),
            earliest_required=earliest_required,
            reason=f"reschedule to {new_slot}",
        )
    if yes_slots or no_slots:
        return ParsedReply(
            intent="provide_evidence",
            raw_text=raw,
            yes_slots=tuple(yes_slots),
            no_slots=tuple(no_slots),
            new_deadline_min=new_deadline_min,
            approved=bool(yes_slots),
            earliest_required=earliest_required,
            reason=(
                "explicit slot evidence "
                f"yes={tuple(yes_slots)} no={tuple(no_slots)}"
            ),
        )
    if new_deadline_min is not None:
        return ParsedReply(
            intent="update_constraint",
            raw_text=raw,
            new_deadline_min=new_deadline_min,
            approved=False,
            earliest_required=earliest_required,
            reason=f"deadline updated to {new_deadline_min}",
        )

    def _approve_language(text_value: str, lowered_value: str) -> bool:
        if any(
            phrase in text_value
            for phrase in (
                "不可以",
                "不行",
                "不好",
                "未确认",
                "不确认",
                "不批准",
            )
        ):
            return False
        for phrase in _APPROVE_CN:
            if len(phrase) == 1:
                if text_value == phrase or re.search(
                    rf"(?:^|[，,。.；;\s]){re.escape(phrase)}"
                    rf"(?:$|[，,。.；;！!\s])",
                    text_value,
                ):
                    return True
            elif phrase in text_value:
                return True
        for phrase in _APPROVE_EN:
            if " " in phrase or "'" in phrase:
                if phrase in lowered_value:
                    return True
            elif _contains_en_word(lowered_value, phrase):
                return True
        return False

    if _approve_language(text, lowered):
        return ParsedReply(
            intent="approve",
            raw_text=raw,
            approved=True,
            earliest_required=earliest_required,
            reason="explicit approval",
        )
    return ParsedReply(
        intent="unknown",
        raw_text=raw,
        approved=False,
        earliest_required=earliest_required,
        reason="unrecognized reply",
    )


# ----------------------------------------------------------------------
# Optional live hook with strict deterministic schema validation
# ----------------------------------------------------------------------
def _extract_json_object(content: Any) -> dict:
    if not isinstance(content, str):
        raise ValueError("live response content must be a JSON string")
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except Exception as exc:
        raise ValueError("live response is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("live response must be a JSON object")
    return data


def _call_live_json(
    system_prompt: str,
    user_prompt: str,
    model_client: Any,
) -> dict:
    client = model_client
    if client is None:
        try:
            from ..agent import OpenAICompatibleClient

            client = OpenAICompatibleClient.from_simon_env()
        except Exception as exc:
            raise RuntimeError(
                f"live parsing requires a configured model client: {exc}"
            ) from exc
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        try:
            response = client.complete(
                messages,
                tools=None,
                response_format={"type": "json_object"},
            )
        except TypeError:
            response = client.complete(messages)
    except Exception as exc:
        raise RuntimeError(f"live model call failed: {exc}") from exc
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content")
    if content is None and isinstance(response, str):
        content = response
    return _extract_json_object(content)


def _validate_live_task(data: dict) -> ParsedTask:
    required = {
        "title",
        "goals",
        "duration_min",
        "deadline_min",
        "earliest_required",
        "work_start",
        "work_end",
        "requires_review",
        "evidence_missing",
        "requested_slot",
        "busy_intervals",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(
            "live task response missing fields: "
            + ", ".join(sorted(missing))
        )
    if not isinstance(data["title"], str) or not data["title"].strip():
        raise ValueError("live task title must be a non-empty string")
    if (
        not isinstance(data["duration_min"], int)
        or isinstance(data["duration_min"], bool)
        or data["duration_min"] <= 0
    ):
        raise ValueError("live task duration_min must be a positive int")
    if (
        not isinstance(data["deadline_min"], int)
        or isinstance(data["deadline_min"], bool)
        or data["deadline_min"] <= 0
    ):
        raise ValueError("live task deadline_min must be a positive int")
    for field in (
        "earliest_required",
        "requires_review",
        "evidence_missing",
    ):
        if not isinstance(data[field], bool):
            raise ValueError(f"live task {field} must be boolean")
    for field in ("work_start", "work_end"):
        value = data[field]
        if not isinstance(value, str) or not re.fullmatch(
            r"\d{1,2}:\d{2}", value
        ):
            raise ValueError(f"live task {field} must be HH:MM")
        minutes = _clock_parts(*value.split(":"))
        if minutes is None:
            raise ValueError(f"live task {field} is not a valid time")
    if data["work_start"] >= data["work_end"]:
        raise ValueError("live task work_start must precede work_end")
    goals_raw = data["goals"]
    if not isinstance(goals_raw, (list, tuple)) or not goals_raw:
        raise ValueError("live task goals must be a non-empty list")
    goal_keys = (
        "goal_id",
        "deadline",
        "review",
        "remote",
        "local",
        "miss",
        "quality",
    )
    goals: list[dict] = []
    for goal in goals_raw:
        if not isinstance(goal, dict):
            raise ValueError("live task goal must be an object")
        if any(key not in goal for key in goal_keys):
            raise ValueError("live task goal missing required keys")
        if not isinstance(goal["goal_id"], str) or not goal["goal_id"]:
            raise ValueError("live task goal_id must be a string")
        row: dict[str, Any] = {"goal_id": goal["goal_id"]}
        for key in goal_keys[1:]:
            value = goal[key]
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(
                    f"live task goal {key} must be a non-negative int"
                )
            row[key] = value
        goals.append(row)
    requested = data["requested_slot"]
    if requested is not None:
        if not isinstance(requested, str) or not re.fullmatch(
            r"\d{1,2}:\d{2}", requested
        ):
            raise ValueError(
                "live task requested_slot must be HH:MM or null"
            )
        minutes = _clock_parts(*requested.split(":"))
        if minutes is None or minutes > 1439:
            raise ValueError("live task requested_slot is invalid")
        requested = f"{minutes // 60:02d}:{minutes % 60:02d}"
    busy_raw = data["busy_intervals"]
    if not isinstance(busy_raw, (list, tuple)):
        raise ValueError("live task busy_intervals must be a list")
    busy: list[tuple[int, int]] = []
    for item in busy_raw:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                for value in item
            )
        ):
            raise ValueError(
                "live task busy_intervals entries must be integer pairs"
            )
        start, end = int(item[0]), int(item[1])
        if start < 0 or end <= start:
            raise ValueError(
                "live task busy interval must have 0 <= start < end"
            )
        busy.append((start, end))
    return ParsedTask(
        title=data["title"].strip(),
        goals=tuple(goals),
        duration_min=int(data["duration_min"]),
        deadline_min=int(data["deadline_min"]),
        earliest_required=bool(data["earliest_required"]),
        work_start=data["work_start"],
        work_end=data["work_end"],
        requires_review=bool(data["requires_review"]),
        evidence_missing=bool(data["evidence_missing"]),
        requested_slot=requested,
        busy_intervals=tuple(sorted(set(busy))),
    )


def _validate_live_reply(data: dict, raw_text: str) -> ParsedReply:
    required = {
        "intent",
        "raw_text",
        "yes_slots",
        "no_slots",
        "new_slot",
        "new_deadline_min",
        "approved",
        "earliest_required",
        "reason",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(
            "live reply response missing fields: "
            + ", ".join(sorted(missing))
        )
    intent = data["intent"]
    if intent not in _VALID_INTENTS:
        raise ValueError(f"invalid intent: {intent!r}")
    if not isinstance(data["raw_text"], str):
        raise ValueError("live reply raw_text must be a string")
    if not isinstance(data["approved"], bool):
        raise ValueError("live reply approved must be boolean")
    if not isinstance(data["reason"], str):
        raise ValueError("live reply reason must be a string")

    def slots_value(field: str) -> tuple[str, ...]:
        value = data[field]
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"live reply {field} must be a list")
        result: list[str] = []
        for item in value:
            if not isinstance(item, str) or not re.fullmatch(
                r"\d{1,2}:\d{2}", item
            ):
                raise ValueError(
                    f"live reply {field} entries must be HH:MM"
                )
            minutes = _clock_parts(*item.split(":"))
            if minutes is None or minutes > 1439:
                raise ValueError(f"invalid slot in {field}: {item!r}")
            result.append(
                f"{minutes // 60:02d}:{minutes % 60:02d}"
            )
        return tuple(result)

    yes_slots = slots_value("yes_slots")
    no_slots = slots_value("no_slots")
    new_slot = data["new_slot"]
    if new_slot is not None:
        if not isinstance(new_slot, str) or not re.fullmatch(
            r"\d{1,2}:\d{2}", new_slot
        ):
            raise ValueError("live reply new_slot must be HH:MM or null")
        minutes = _clock_parts(*new_slot.split(":"))
        if minutes is None or minutes > 1439:
            raise ValueError("live reply new_slot is invalid")
        new_slot = f"{minutes // 60:02d}:{minutes % 60:02d}"
    new_deadline = data["new_deadline_min"]
    if new_deadline is not None:
        if (
            not isinstance(new_deadline, int)
            or isinstance(new_deadline, bool)
            or new_deadline < 0
        ):
            raise ValueError(
                "live reply new_deadline_min must be non-negative int or null"
            )
    earliest = data["earliest_required"]
    if earliest is not None and not isinstance(earliest, bool):
        raise ValueError(
            "live reply earliest_required must be boolean or null"
        )
    if intent in {"cancel", "empty", "defer", "unknown"} and data["approved"]:
        raise ValueError(
            f"live reply intent {intent!r} cannot be approved"
        )
    if intent == "approve" and not data["approved"]:
        raise ValueError("live reply approve must have approved=true")
    return ParsedReply(
        intent=intent,
        raw_text=data["raw_text"],
        yes_slots=yes_slots,
        no_slots=no_slots,
        new_slot=new_slot,
        new_deadline_min=new_deadline,
        approved=bool(data["approved"]),
        earliest_required=earliest,
        reason=data["reason"],
    )


def parse_task_prompt(
    prompt: str,
    *,
    mode: str = "local",
    model_client: Any = None,
    fallback_to_local: bool = False,
) -> ParsedTask:
    if mode not in ("local", "live"):
        raise ValueError("mode must be 'local' or 'live'")
    if mode == "local":
        return _local_parse_task(prompt)
    system_prompt = (
        "Parse the scheduling task prompt into a strict JSON object with "
        "exactly these keys: title, goals, duration_min, deadline_min, "
        "earliest_required, work_start, work_end, requires_review, "
        "evidence_missing, requested_slot, busy_intervals. Each goal object "
        "has goal_id, deadline, review, remote, local, miss, quality."
    )
    try:
        data = _call_live_json(
            system_prompt, str(prompt or ""), model_client
        )
        return _validate_live_task(data)
    except Exception:
        if fallback_to_local:
            return _local_parse_task(prompt)
        raise


def parse_user_reply(
    reply_text: str,
    *,
    mode: str = "local",
    model_client: Any = None,
    fallback_to_local: bool = False,
) -> ParsedReply:
    if mode not in ("local", "live"):
        raise ValueError("mode must be 'local' or 'live'")
    if mode == "local":
        return _local_parse_reply(reply_text)
    raw = "" if reply_text is None else str(reply_text)
    system_prompt = (
        "Parse the scheduling user reply into a strict JSON object with "
        "exactly these keys: intent, raw_text, yes_slots, no_slots, "
        "new_slot, new_deadline_min, approved, earliest_required, reason. "
        "intent must be one of empty, cancel, defer, approve, "
        "provide_evidence, update_constraint, unknown."
    )
    try:
        data = _call_live_json(system_prompt, raw, model_client)
        return _validate_live_reply(data, raw)
    except Exception:
        if fallback_to_local:
            return _local_parse_reply(reply_text)
        raise


__all__ = [
    "ParsedTask",
    "ParsedReply",
    "parse_task_prompt",
    "parse_user_reply",
]
