"""Auditable evidence certificates for partial-observability scheduling.

An :class:`EvidenceState` records explicit yes/no slot receipts on one
schedule revision.  A positive answer is only certified when it is legal and
either (a) ``earliest_required`` is false, or (b) every strictly earlier
legal grid slot is ruled out by known busy constraints or explicit no
receipts.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
GRID_STEP = 30

_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_SLOT_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def _clock_to_minutes(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("invalid time value")
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        match = _TIME_RE.fullmatch(value.strip())
        if not match:
            raise ValueError(f"invalid clock time: {value!r}")
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour == 24 and minute == 0:
            return 1440
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"invalid clock time: {value!r}")
        return hour * 60 + minute
    raise ValueError(f"invalid time value: {value!r}")


def _minutes_to_clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _coerce_interval(item: Any) -> tuple[int, int]:
    if isinstance(item, dict):
        start_raw = item.get("start", item.get("start_min"))
        end_raw = item.get("end", item.get("end_min"))
        if start_raw is None or end_raw is None:
            raise ValueError(f"invalid interval: {item!r}")
        start, end = _clock_to_minutes(start_raw), _clock_to_minutes(end_raw)
    elif isinstance(item, str):
        tokens = _SLOT_TIME_RE.findall(item)
        if len(tokens) != 2:
            raise ValueError(f"invalid interval: {item!r}")
        start = int(tokens[0][0]) * 60 + int(tokens[0][1])
        end = int(tokens[1][0]) * 60 + int(tokens[1][1])
    elif isinstance(item, (list, tuple)) and len(item) == 2:
        start, end = _clock_to_minutes(item[0]), _clock_to_minutes(item[1])
    else:
        raise ValueError(f"invalid interval: {item!r}")
    if not start < end:
        raise ValueError(f"interval must have start < end: {item!r}")
    return int(start), int(end)


def _temporal_key(value: Any) -> tuple[int, int, str]:
    """Best-effort sortable key; earlier times sort first."""
    if isinstance(value, bool):
        return (1, 0, str(value))
    if isinstance(value, (int, float)):
        return (0, int(value), "")
    if isinstance(value, (list, tuple)) and value:
        for part in value:
            if isinstance(part, (int, float)) and not isinstance(part, bool):
                return (0, int(part), "")
        return (1, 0, str(value))
    if isinstance(value, dict):
        for key in ("start_min", "start", "time"):
            if key in value:
                try:
                    return (0, _clock_to_minutes(value[key]), "")
                except ValueError:
                    pass
    if isinstance(value, str):
        tokens = _SLOT_TIME_RE.findall(value)
        if tokens:
            hour, minute = int(tokens[0][0]), int(tokens[0][1])
            return (0, hour * 60 + minute, value)
        try:
            return (0, int(value), value)
        except ValueError:
            pass
    return (1, 0, str(value))


def _as_coverage(value: Any) -> set[int] | int:
    if isinstance(value, bool):
        return set()
    if isinstance(value, int):
        return value
    if isinstance(value, (set, frozenset, list, tuple)):
        return set(value)
    return set()


def _coverage_set(value: set[int] | int) -> set[int]:
    if isinstance(value, int):
        result = set()
        bit = 0
        while value:
            if value & 1:
                result.add(bit)
            value >>= 1
            bit += 1
        return result
    return set(value)


def select_first(
    candidates: Iterable[Any], earliest_required: bool = False
) -> Any | None:
    """Select the first candidate, or the earliest one when required."""
    values = list(candidates)
    if not values:
        return None
    if earliest_required:
        return min(values, key=_temporal_key)
    return values[0]


def select_prior(
    candidates: Iterable[Any],
    avail_rates: Any,
    earliest_required: bool = False,
) -> Any | None:
    """Select candidate with highest availability rate (earliest tie-break)."""
    values = list(candidates)
    if not values:
        return None
    if earliest_required:
        return min(values, key=_temporal_key)

    def rate_at(index: int, candidate: Any) -> float:
        if isinstance(avail_rates, dict):
            value = avail_rates.get(candidate)
            if value is None:
                value = avail_rates.get(str(candidate), 0.0)
            return float(value)
        if isinstance(avail_rates, (list, tuple)):
            return float(avail_rates[index]) if index < len(avail_rates) else 0.0
        return 0.0

    best_candidate = values[0]
    best_key = None
    for index, candidate in enumerate(values):
        temporal = _temporal_key(candidate)
        key = (-rate_at(index, candidate), temporal, index)
        if best_key is None or key < best_key:
            best_key = key
            best_candidate = candidate
    return best_candidate


def select_scene_cover(
    candidates: Iterable[Any],
    scenarios: Any,
    covered: Any = None,
    earliest_required: bool = False,
) -> Any | None:
    """Select the candidate covering the most not-yet-covered scenes."""
    values = list(candidates)
    if not values:
        return None
    if earliest_required:
        return min(values, key=_temporal_key)

    coverage_by_candidate: dict[int, Any] = {}
    if isinstance(scenarios, dict):
        keys_in_candidates = any(key in values for key in scenarios)
        if keys_in_candidates:
            for index, candidate in enumerate(values):
                value = scenarios.get(candidate)
                if value is None:
                    value = scenarios.get(index, scenarios.get(str(candidate), ()))
                coverage_by_candidate[index] = _as_coverage(value)
        else:
            # scenario -> collection of available candidates
            for index, candidate in enumerate(values):
                scene_ids = {
                    scene
                    for scene, available in scenarios.items()
                    if candidate in available
                    or str(candidate) in available
                }
                coverage_by_candidate[index] = scene_ids
    elif isinstance(scenarios, (list, tuple)):
        if (
            len(scenarios) == len(values)
            and scenarios
            and all(isinstance(item, int) and not isinstance(item, bool) for item in scenarios)
        ):
            # probe_bench style: aligned bitmask of available scenarios per slot
            for index, item in enumerate(scenarios):
                coverage_by_candidate[index] = _as_coverage(item)
        else:
            # list of scenes, each containing available candidates
            for index, candidate in enumerate(values):
                scene_ids = set()
                for scene_index, available in enumerate(scenarios):
                    if available is None:
                        continue
                    if isinstance(available, (set, frozenset, list, tuple)):
                        if candidate in available or str(candidate) in available:
                            scene_ids.add(scene_index)
                    elif isinstance(available, dict):
                        if available.get(candidate) or available.get(str(candidate)):
                            scene_ids.add(scene_index)
                    elif isinstance(available, str):
                        if str(candidate) in available:
                            scene_ids.add(scene_index)
                coverage_by_candidate[index] = scene_ids
    else:
        return values[0]

    covered_set = _coverage_set(_as_coverage(covered)) if covered is not None else set()
    if isinstance(covered, int):
        covered_set = _coverage_set(covered)

    best_index = 0
    best_key = None
    covered_is_mask = isinstance(covered, int) and covered is not None
    for index, candidate in enumerate(values):
        raw_coverage = coverage_by_candidate[index]
        if covered_is_mask and isinstance(raw_coverage, int):
            uncovered_count = int((raw_coverage & ~covered).bit_count())
            total_count = int(raw_coverage.bit_count())
        else:
            coverage = _coverage_set(raw_coverage)
            uncovered = coverage - covered_set
            uncovered_count = len(uncovered)
            total_count = len(coverage)
        temporal = _temporal_key(candidate)
        key = (-uncovered_count, -total_count, temporal, index)
        if best_key is None or key < best_key:
            best_key = key
            best_index = index
    return values[best_index]


class EvidenceState:
    """Explicit partial-observation receipts on a fixed schedule revision."""

    def __init__(
        self,
        work_start: Any = 540,
        work_end: Any = 1020,
        duration_min: int = 30,
        busy_intervals: Iterable[Any] = (),
        earliest_required: bool = False,
        step_min: int = GRID_STEP,
        yes: Iterable[Any] | None = None,
        no: Iterable[Any] | None = None,
        weekday: str | None = None,
        **kwargs: Any,
    ) -> None:
        if "work_window" in kwargs:
            window = kwargs.pop("work_window")
            if not isinstance(window, (list, tuple)) or len(window) != 2:
                raise ValueError("work_window must be a (start, end) pair")
            work_start, work_end = window
        if "duration" in kwargs:
            duration_min = kwargs.pop("duration")
        if "duration_minutes" in kwargs:
            duration_min = kwargs.pop("duration_minutes")
        if "step" in kwargs:
            step_min = kwargs.pop("step")
        if "grid_step" in kwargs:
            step_min = kwargs.pop("grid_step")
        if "busy" in kwargs:
            busy_intervals = kwargs.pop("busy")
        if "known_busy" in kwargs:
            busy_intervals = kwargs.pop("known_busy")
        if "earliest" in kwargs:
            earliest_required = kwargs.pop("earliest")
        if "workday" in kwargs:
            weekday = kwargs.pop("workday")
        if "yes_slots" in kwargs:
            yes = kwargs.pop("yes_slots")
        if "no_slots" in kwargs:
            no = kwargs.pop("no_slots")
        if kwargs:
            raise TypeError(f"unexpected argument(s): {', '.join(sorted(kwargs))}")

        self.work_start = _clock_to_minutes(work_start)
        self.work_end = _clock_to_minutes(work_end)
        self.duration_min = int(duration_min)
        self.duration = self.duration_min
        self.step_min = int(step_min)
        self.step = self.step_min
        if self.work_start >= self.work_end:
            raise ValueError("work_start must be earlier than work_end")
        if self.duration_min <= 0 or self.step_min <= 0:
            raise ValueError("duration and step must be positive")
        self.weekday = weekday
        self.earliest_required = bool(earliest_required)
        normalized_busy = sorted(
            {_coerce_interval(item) for item in (busy_intervals or ())}
        )
        self.busy_intervals = tuple(normalized_busy)
        self.busy = self.busy_intervals
        self.yes: set[int] = set()
        self.no: set[int] = set()
        for slot in yes or ():
            self.record_yes(slot)
        for slot in no or ():
            self.record_no(slot)

    # ------------------------------------------------------------------
    # Slot parsing and labels
    # ------------------------------------------------------------------
    def _parse_slot(self, slot: Any) -> tuple[int, int | None, str | None]:
        if isinstance(slot, bool):
            raise ValueError(f"invalid slot: {slot!r}")
        if isinstance(slot, (int, float)):
            return int(slot), None, None
        if isinstance(slot, dict):
            start_raw = slot.get("start_min", slot.get("start"))
            end_raw = slot.get("end_min", slot.get("end"))
            if start_raw is None:
                raise ValueError(f"invalid slot: {slot!r}")
            start = _clock_to_minutes(start_raw)
            end = None if end_raw is None else _clock_to_minutes(end_raw)
            return start, end, slot.get("weekday")
        if isinstance(slot, (list, tuple)):
            if len(slot) == 3 and isinstance(slot[0], str) and not _TIME_RE.fullmatch(slot[0].strip()):
                return (
                    _clock_to_minutes(slot[1]),
                    _clock_to_minutes(slot[2]),
                    slot[0],
                )
            if len(slot) == 2:
                return _clock_to_minutes(slot[0]), _clock_to_minutes(slot[1]), None
            if len(slot) == 1:
                return _clock_to_minutes(slot[0]), None, None
            raise ValueError(f"invalid slot: {slot!r}")
        if isinstance(slot, str):
            text = slot.strip()
            if not text:
                raise ValueError("empty slot")
            label_weekday = None
            match = re.match(r"^([A-Za-z]+)\s*,\s*(.+)$", text)
            if match:
                label_weekday = match.group(1)
                text = match.group(2).strip()
            tokens = _SLOT_TIME_RE.findall(text)
            if tokens:
                times = []
                for hour_s, minute_s in tokens[:2]:
                    hour, minute = int(hour_s), int(minute_s)
                    if hour == 24 and minute == 0:
                        times.append(1440)
                    elif 0 <= hour <= 23 and 0 <= minute <= 59:
                        times.append(hour * 60 + minute)
                    else:
                        raise ValueError(f"invalid slot: {slot!r}")
                if len(times) == 1:
                    return times[0], None, label_weekday
                return times[0], times[1], label_weekday
            if text.isdigit():
                return int(text), None, label_weekday
            raise ValueError(f"invalid slot: {slot!r}")
        raise ValueError(f"invalid slot: {slot!r}")

    def _coerce_start(self, slot: Any) -> int:
        start, end, label_weekday = self._parse_slot(slot)
        if label_weekday is not None:
            if self.weekday is None:
                self.weekday = label_weekday
            elif label_weekday != self.weekday:
                raise ValueError(
                    f"slot weekday {label_weekday!r} does not match {self.weekday!r}"
                )
        if end is not None and end - start != self.duration_min:
            raise ValueError(
                f"slot duration {end - start} does not match {self.duration_min}"
            )
        if not self._is_legal_start(start):
            raise ValueError(
                f"slot {slot!r} is not on the {self.step_min}-minute grid "
                "inside the working window"
            )
        return start

    def _is_legal_start(self, start: int) -> bool:
        return (
            self.work_start <= start
            and start + self.duration_min <= self.work_end
            and (start - self.work_start) % self.step_min == 0
        )

    def candidate_slots(self) -> tuple[int, ...]:
        return tuple(
            range(
                self.work_start,
                self.work_end - self.duration_min + 1,
                self.step_min,
            )
        )

    legal_slots = candidate_slots
    possible_slots = candidate_slots

    def format_slot(self, start: int) -> str:
        text = (
            f"{_minutes_to_clock(start)} - "
            f"{_minutes_to_clock(start + self.duration_min)}"
        )
        if self.weekday:
            return f"{self.weekday}, {text}"
        return text

    def slot_label(self, start: int) -> str:
        return self.format_slot(start)

    # ------------------------------------------------------------------
    # Observations and proof
    # ------------------------------------------------------------------
    def record_yes(self, slot: Any) -> None:
        start = self._coerce_start(slot)
        self.yes.add(start)
        self.no.discard(start)

    def record_no(self, slot: Any) -> None:
        start = self._coerce_start(slot)
        self.no.add(start)
        self.yes.discard(start)

    def _overlaps_busy(self, start: int) -> bool:
        end = start + self.duration_min
        return any(b_start < end and start < b_end for b_start, b_end in self.busy_intervals)

    def _ruled_out_start(self, start: int) -> bool:
        if not self._is_legal_start(start):
            return True
        if start in self.no:
            return True
        return self._overlaps_busy(start)

    def is_slot_ruled_out(self, slot: Any) -> bool:
        try:
            start = self._coerce_start(slot)
        except ValueError:
            return True
        return self._ruled_out_start(start)

    def has_certificate(self) -> tuple[bool, str | None, str]:
        valid_yes = sorted(
            start for start in self.yes if not self._ruled_out_start(start)
        )
        if not valid_yes:
            return False, None, "no explicitly confirmed legal slot"
        if not self.earliest_required:
            start = valid_yes[0]
            label = self.format_slot(start)
            return (
                True,
                label,
                f"confirmed feasible slot {label}; earliest_required=false",
            )
        target = valid_yes[0]
        for start in self.candidate_slots():
            if start >= target:
                break
            if not self._ruled_out_start(start):
                label = self.format_slot(start)
                return False, None, f"earlier legal slot {label} is not ruled out"
        label = self.format_slot(target)
        return (
            True,
            label,
            f"confirmed earliest feasible slot {label}: "
            "all earlier legal slots are ruled out",
        )

    # ------------------------------------------------------------------
    # Selector convenience methods
    # ------------------------------------------------------------------
    def select_first(
        self,
        candidates: Iterable[Any] | None = None,
        *,
        earliest_required: bool | None = None,
    ) -> Any | None:
        if candidates is None:
            candidates = self.candidate_slots()
        if earliest_required is None:
            earliest_required = self.earliest_required
        return select_first(candidates, earliest_required=earliest_required)

    def select_prior(
        self,
        candidates: Iterable[Any] | None,
        avail_rates: Any,
        *,
        earliest_required: bool | None = None,
    ) -> Any | None:
        if candidates is None:
            candidates = self.candidate_slots()
        if earliest_required is None:
            earliest_required = self.earliest_required
        return select_prior(
            candidates, avail_rates, earliest_required=earliest_required
        )

    def select_scene_cover(
        self,
        candidates: Iterable[Any] | None,
        scenarios: Any,
        covered: Any = None,
        *,
        earliest_required: bool | None = None,
    ) -> Any | None:
        if candidates is None:
            candidates = self.candidate_slots()
        if earliest_required is None:
            earliest_required = self.earliest_required
        return select_scene_cover(
            candidates,
            scenarios,
            covered,
            earliest_required=earliest_required,
        )


__all__ = [
    "WEEKDAYS",
    "GRID_STEP",
    "EvidenceState",
    "select_first",
    "select_prior",
    "select_scene_cover",
]
