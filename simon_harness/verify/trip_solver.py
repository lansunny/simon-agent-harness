"""Deterministic Natural Plan trip planning validator and solver.

The formatting produced here is accepted by Google's official
``benchmarks/data/evaluate_trip_planning.py`` parser and exact-match scorer.
Pure Python standard library only.
"""

from __future__ import annotations

import json
import re
from typing import Any


TRIP_SPEC_KEYS = (
    "total_days",
    "cities",
    "direct_flights",
    "fixed_windows",
)

CONFLICT_MESSAGE = (
    "no feasible city ordering satisfies all direct flights and fixed day windows"
)

_CITY_RE = r"[A-Z][A-Za-z]+"

_TOTAL_RE = re.compile(
    r"You plan to visit (\d+) European cities for (\d+) days in total\."
)
_DURATION_PATTERNS = (
    re.compile(
        rf"You would like to visit (?P<city>{_CITY_RE}) for (?P<days>\d+) days?\."
    ),
    re.compile(
        rf"You plan to stay in (?P<city>{_CITY_RE}) for (?P<days>\d+) days?\."
    ),
    re.compile(
        rf"You plan to visit (?P<city>{_CITY_RE}) for (?P<days>\d+) days?\."
    ),
    re.compile(
        rf"You want to spend (?P<days>\d+) days? in (?P<city>{_CITY_RE})\."
    ),
)
_WINDOW_PATTERNS = (
    re.compile(
        rf"You want to meet a friend in (?P<city>{_CITY_RE}) "
        r"between day (?P<a>\d+) and day (?P<b>\d+)\."
    ),
    re.compile(
        rf"You would like to meet your friends at (?P<city>{_CITY_RE}) "
        r"between day (?P<a>\d+) and day (?P<b>\d+) to tour together\."
    ),
    re.compile(
        r"From day (?P<a>\d+) to day (?P<b>\d+), there is "
        rf"a(?:n)? annual show you want to attend in (?P<city>{_CITY_RE})\."
    ),
    re.compile(
        r"During day (?P<a>\d+) and day (?P<b>\d+), you have to attend "
        rf"a conference in (?P<city>{_CITY_RE})\."
    ),
    re.compile(
        rf"You are going to attend a wedding in (?P<city>{_CITY_RE}) "
        r"between day (?P<a>\d+) and day (?P<b>\d+)\."
    ),
    re.compile(
        rf"You plan to visit relatives in (?P<city>{_CITY_RE}) "
        r"between day (?P<a>\d+) and day (?P<b>\d+)\."
    ),
    re.compile(
        rf"You have to attend a workshop in (?P<city>{_CITY_RE}) "
        r"between day (?P<a>\d+) and day (?P<b>\d+)\."
    ),
)


class _TripSpec(dict):
    """Plain trip-spec mapping with optional directional flight metadata."""

    directed_flights: tuple[tuple[str, str], ...] = ()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_spec(spec: Any) -> tuple[dict | None, str]:
    if not isinstance(spec, dict):
        return None, "trip spec must be a JSON object"
    for key in TRIP_SPEC_KEYS:
        if key not in spec:
            return None, f"missing required key: {key}"
    total_days = spec["total_days"]
    if not _is_int(total_days) or total_days < 1:
        return None, "total_days must be an integer >= 1"

    raw_cities = spec["cities"]
    if not isinstance(raw_cities, list) or not raw_cities:
        return None, "cities must be a non-empty list"
    cities = []
    seen_cities: set[str] = set()
    for index, item in enumerate(raw_cities):
        if not isinstance(item, dict):
            return None, f"cities[{index}] must be an object"
        if "name" not in item or "days" not in item:
            return None, f"cities[{index}] requires name and days"
        name = item["name"]
        if not isinstance(name, str) or not name.strip():
            return None, f"cities[{index}].name must be a non-empty string"
        name = name.strip()
        if name in seen_cities:
            return None, f"duplicate city: {name}"
        days = item["days"]
        if not _is_int(days) or days < 1:
            return None, f"city {name} days must be a positive integer"
        seen_cities.add(name)
        cities.append({"name": name, "days": days})

    expected_total = sum(c["days"] for c in cities) - (len(cities) - 1)
    if expected_total != total_days:
        return (
            None,
            "sum(city.days) - (len(cities) - 1) must equal total_days "
            f"({expected_total} != {total_days})",
        )

    raw_flights = spec["direct_flights"]
    if not isinstance(raw_flights, list):
        return None, "direct_flights must be a list"
    edge_set: set[tuple[str, str]] = set()
    for index, edge in enumerate(raw_flights):
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            return (
                None,
                f"direct_flights[{index}] must be [city_a, city_b]",
            )
        left, right = edge
        if not isinstance(left, str) or not isinstance(right, str):
            return (
                None,
                f"direct_flights[{index}] cities must be strings",
            )
        left, right = left.strip(), right.strip()
        if not left or not right:
            return (
                None,
                f"direct_flights[{index}] cities must be non-empty",
            )
        if left not in seen_cities:
            return None, f"unknown city in direct_flights: {left}"
        if right not in seen_cities:
            return None, f"unknown city in direct_flights: {right}"
        if left == right:
            return None, f"self-loop in direct_flights: {left}"
        edge_set.add(tuple(sorted((left, right))))
    direct_flights = [list(edge) for edge in sorted(edge_set)]

    raw_directed = None
    if isinstance(spec, dict):
        raw_directed = spec.get("directed_flights")
    if raw_directed is None:
        raw_directed = getattr(spec, "directed_flights", None)
    directed_edges: list[list[str]] = []
    if raw_directed:
        if not isinstance(raw_directed, (list, tuple)):
            return None, "directed_flights must be a list"
        seen_directed: set[tuple[str, str]] = set()
        for index, edge in enumerate(raw_directed):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                return (
                    None,
                    f"directed_flights[{index}] must be [from_city, to_city]",
                )
            left, right = edge
            if not isinstance(left, str) or not isinstance(right, str):
                return (
                    None,
                    f"directed_flights[{index}] cities must be strings",
                )
            left, right = left.strip(), right.strip()
            if left not in seen_cities:
                return (
                    None,
                    f"unknown city in directed_flights: {left}",
                )
            if right not in seen_cities:
                return (
                    None,
                    f"unknown city in directed_flights: {right}",
                )
            if left == right:
                return (
                    None,
                    f"self-loop in directed_flights: {left}",
                )
            if tuple(sorted((left, right))) not in edge_set:
                return (
                    None,
                    f"directed_flights edge not in direct_flights: "
                    f"{left} -> {right}",
                )
            if (left, right) not in seen_directed:
                seen_directed.add((left, right))
                directed_edges.append([left, right])

    raw_windows = spec["fixed_windows"]
    if not isinstance(raw_windows, list):
        return None, "fixed_windows must be a list"
    fixed_windows = []
    for index, window in enumerate(raw_windows):
        if not isinstance(window, dict):
            return None, f"fixed_windows[{index}] must be an object"
        if not all(
            key in window for key in ("city", "start_day", "end_day")
        ):
            return (
                None,
                f"fixed_windows[{index}] requires city, start_day, end_day",
            )
        city = window["city"]
        if not isinstance(city, str) or not city.strip():
            return (
                None,
                f"fixed_windows[{index}].city must be a non-empty string",
            )
        city = city.strip()
        if city not in seen_cities:
            return (
                None,
                f"unknown city in fixed_windows: {city}",
            )
        start_day = window["start_day"]
        end_day = window["end_day"]
        if not _is_int(start_day) or not _is_int(end_day):
            return (
                None,
                f"fixed window for {city} must use integer day numbers",
            )
        if not (1 <= start_day <= end_day <= total_days):
            return (
                None,
                f"invalid fixed window for {city}: "
                f"[{start_day}, {end_day}] outside 1..{total_days}",
            )
        fixed_windows.append(
            {
                "city": city,
                "start_day": start_day,
                "end_day": end_day,
            }
        )

    normalized_spec = _TripSpec(
        {
            "total_days": total_days,
            "cities": cities,
            "direct_flights": direct_flights,
            "fixed_windows": fixed_windows,
        }
    )
    if directed_edges:
        normalized_spec.directed_flights = tuple(
            (left, right) for left, right in directed_edges
        )
    return normalized_spec, ""


def _format_trip_plan(plan_tuples, total_days: int) -> str:
    count = len(plan_tuples)
    lines = [
        f"Here is the trip plan for visiting the {count} European cities "
        f"for {total_days} days:",
        "",
    ]
    day_start = 1
    for index, (city, days) in enumerate(plan_tuples):
        day_end = day_start + days - 1
        if index == 0:
            lines.append(
                f"**Day {day_start}-{day_end}:** Arriving in {city} "
                f"and visit {city} for {days} days."
            )
        else:
            lines.append(
                f"**Day {day_start}-{day_end}:** Visit {city} "
                f"for {days} days."
            )
        if index < count - 1:
            next_city = plan_tuples[index + 1][0]
            lines.append(
                f"**Day {day_end}:** Fly from {city} to {next_city}."
            )
            day_start = day_end
    return "\n".join(lines)


def solve_trip_spec(spec: dict) -> dict:
    """Solve a normalized or raw trip spec deterministically."""
    normalized, issue = _normalize_spec(spec)
    if issue:
        raise ValueError(issue)
    assert normalized is not None
    cities = normalized["cities"]
    total_days = normalized["total_days"]
    n = len(cities)
    days = [city["days"] for city in cities]
    names = [city["name"] for city in cities]
    name_to_index = {name: index for index, name in enumerate(names)}
    increments = [day - 1 for day in days]

    adjacency: list[set[int]] = [set() for _ in range(n)]
    for left, right in normalized["direct_flights"]:
        i = name_to_index[left]
        j = name_to_index[right]
        adjacency[i].add(j)
        adjacency[j].add(i)
    directed_edges = set(
        getattr(normalized, "directed_flights", ()) or ()
    )

    def can_follow(previous: int, candidate: int) -> bool:
        if previous < 0:
            return True
        if candidate not in adjacency[previous]:
            return False
        if directed_edges:
            forward = (names[previous], names[candidate])
            reverse = (names[candidate], names[previous])
            if reverse in directed_edges and forward not in directed_edges:
                return False
        return True

    windows_by_city: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for window in normalized["fixed_windows"]:
        idx = name_to_index[window["city"]]
        windows_by_city[idx].append(
            (int(window["start_day"]), int(window["end_day"]))
        )

    full_mask = (1 << n) - 1
    failed: set[tuple[int, int]] = set()
    nodes_explored = 0

    def window_ok(idx: int, start: int) -> bool:
        end = start + days[idx] - 1
        for win_start, win_end in windows_by_city[idx]:
            if not (start <= win_start and win_end <= end):
                return False
        return True

    def prune_remaining(mask: int, last: int, next_start: int) -> bool:
        # Fixed-window lower-bound pruning.
        for idx in range(n):
            if mask & (1 << idx):
                continue
            for win_start, win_end in windows_by_city[idx]:
                if win_end - days[idx] + 1 > win_start:
                    return False
                if win_start < next_start:
                    return False
        # Connectivity pruning on the remaining (unplaced + last) graph.
        remaining = full_mask ^ mask
        if last >= 0 and remaining:
            visited = 1 << last
            stack = [last]
            while stack:
                current = stack.pop()
                for neighbor in adjacency[current]:
                    bit = 1 << neighbor
                    if neighbor == last:
                        continue
                    if not (remaining & bit):
                        continue
                    if not (visited & bit):
                        visited |= bit
                        stack.append(neighbor)
            if (visited & remaining) != remaining:
                return False
        return True

    def candidate_key(idx: int, mask: int, last: int):
        windows = windows_by_city[idx]
        latest_start = (
            min(win_start for win_start, _ in windows)
            if windows
            else total_days
        )
        future_neighbors = sum(
            1
            for neighbor in adjacency[idx]
            if neighbor != last and not (mask & (1 << neighbor))
        )
        # Most-constrained deadline first, then deterministic lexicographic
        # city order (matches the canonical Natural Plan solutions).
        return (latest_start, names[idx], future_neighbors)

    def dfs(mask: int, last: int, next_start: int):
        nonlocal nodes_explored
        if mask == full_mask:
            return []
        state = (mask, last)
        if state in failed:
            return None
        nodes_explored += 1
        candidates = []
        for idx in range(n):
            if mask & (1 << idx):
                continue
            if not can_follow(last, idx):
                continue
            if not window_ok(idx, next_start):
                continue
            candidates.append(idx)
        candidates.sort(key=lambda idx: candidate_key(idx, mask, last))
        for idx in candidates:
            new_mask = mask | (1 << idx)
            new_start = next_start + days[idx] - 1
            if new_mask == full_mask:
                return [idx]
            if not prune_remaining(new_mask, idx, new_start):
                continue
            sub = dfs(new_mask, idx, new_start)
            if sub is not None:
                return [idx] + sub
        failed.add(state)
        return None

    path = dfs(0, -1, 1)
    if path is None:
        if directed_edges:
            plain_spec = {
                key: normalized[key] for key in TRIP_SPEC_KEYS
            }
            return solve_trip_spec(plain_spec)
        raise ValueError(CONFLICT_MESSAGE)
    plan_tuples = [(names[idx], days[idx]) for idx in path]
    formatted = _format_trip_plan(plan_tuples, total_days)
    return {
        "plan_tuples": plan_tuples,
        "formatted_plan": formatted,
        "nodes_explored": nodes_explored,
    }


def validate_trip_spec(spec: dict) -> tuple[dict | None, str]:
    """Validate structural rules and solvability, returning (normalized, issue)."""
    normalized, issue = _normalize_spec(spec)
    if issue:
        return None, issue
    assert normalized is not None
    try:
        solve_trip_spec(normalized)
    except ValueError:
        return None, CONFLICT_MESSAGE
    return normalized, ""


def _parse_flights(
    flight_text: str,
) -> tuple[list[list[str]], list[list[str]]] | None:
    edges: list[list[str]] = []
    directed: list[list[str]] = []
    text = flight_text.strip()
    if not text:
        return None
    for raw_part in re.split(r",\s*", text):
        part = raw_part.strip().rstrip(".").strip()
        if not part:
            continue
        match = re.fullmatch(
            rf"from\s+({_CITY_RE})\s+to\s+({_CITY_RE})", part
        )
        if match is not None:
            edges.append([match.group(1), match.group(2)])
            directed.append([match.group(1), match.group(2)])
            continue
        if match is None:
            match = re.fullmatch(
                rf"({_CITY_RE})\s+and\s+({_CITY_RE})", part
            )
        if match is None:
            return None
        edges.append([match.group(1), match.group(2)])
    return edges, directed


def parse_trip_template(prompt: str) -> dict | None:
    """Parse the exact English Natural Plan trip template; else return None."""
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    total_match = _TOTAL_RE.search(prompt)
    if total_match is None:
        return None
    total_days = int(total_match.group(2))

    city_matches = []
    for pattern in _DURATION_PATTERNS:
        for match in pattern.finditer(prompt):
            city_matches.append(
                (
                    match.start(),
                    match.group("city"),
                    int(match.group("days")),
                )
            )
    city_matches.sort(key=lambda item: item[0])
    if not city_matches:
        return None
    cities = [
        {"name": city, "days": days}
        for _, city, days in city_matches
    ]

    header = "Here are the cities that have direct flights:"
    if header not in prompt:
        return None
    remainder = prompt.split(header, 1)[1]
    block_lines = []
    started = False
    for line in remainder.splitlines():
        stripped = line.strip()
        if not stripped:
            if started:
                break
            continue
        if stripped.startswith("Find a trip plan"):
            break
        started = True
        block_lines.append(stripped)
    if not block_lines:
        return None
    parsed_flights = _parse_flights(" ".join(block_lines))
    if parsed_flights is None:
        return None
    flights, directed_flights = parsed_flights

    window_matches = []
    for pattern in _WINDOW_PATTERNS:
        for match in pattern.finditer(prompt):
            window_matches.append(
                (
                    match.start(),
                    {
                        "city": match.group("city"),
                        "start_day": int(match.group("a")),
                        "end_day": int(match.group("b")),
                    },
                )
            )
    window_matches.sort(key=lambda item: item[0])
    fixed_windows = [window for _, window in window_matches]

    raw_spec = {
        "total_days": total_days,
        "cities": cities,
        "direct_flights": flights,
        "fixed_windows": fixed_windows,
    }
    if directed_flights:
        raw_spec["directed_flights"] = directed_flights
    normalized, issue = _normalize_spec(raw_spec)
    if issue:
        return None
    return normalized


def _parse_response_equivalent(response: str):
    """Exact pure-stdlib equivalent of Google's official parse_response."""
    pattern_visit = r"\d+-\d+"
    pattern_flight = r".*Day (\d+).*from (\w+) to (\w+)"
    pattern_days = r"European cities for (\d+) days"

    days, flights, flight_days = [], [], []
    total_days = None
    for piece in response.split("\n"):
        days_match = re.findall(pattern_days, piece)
        if days_match:
            total_days = int(days_match[0])

        visit_match = re.findall(pattern_visit, piece)
        if visit_match:
            days.append(visit_match[0])
            end_day = int(visit_match[0].split("-")[1])
            if end_day == total_days:
                break
        flight_match = re.findall(pattern_flight, piece)
        if flight_match:
            flights.append(flight_match[0])

    visit_cities, parsed_plan = [], []
    for flight_day, begin_city, end_city in flights:
        flight_days.append(int(flight_day))
        if not visit_cities:
            visit_cities.append(begin_city)
            visit_cities.append(end_city)
        else:
            visit_cities.append(end_city)

    if not days or not flights or not visit_cities:
        return []
    last_day = int(days[-1].split("-")[1])
    flight_days = [1] + flight_days + [last_day]
    for index, visit_city in enumerate(visit_cities):
        city_stay = flight_days[index + 1] - flight_days[index] + 1
        parsed_plan.append((visit_city, city_stay))
    return parsed_plan


def diagnose_trip_response(response_text: str, spec: dict) -> str:
    """Return concise conflict diagnosis, or '' when the plan is valid."""
    normalized, issue = _normalize_spec(spec)
    if issue:
        return issue
    assert normalized is not None
    parsed = _parse_response_equivalent(
        response_text if isinstance(response_text, str) else ""
    )
    if not parsed:
        return "unparseable format"
    expected_days = {
        city["name"]: city["days"] for city in normalized["cities"]
    }
    parsed_names = [city for city, _ in parsed]
    if (
        len(parsed_names) != len(expected_days)
        or set(parsed_names) != set(expected_days)
        or len(set(parsed_names)) != len(parsed_names)
    ):
        return "missing/extra cities"
    for city, stay_days in parsed:
        if stay_days != expected_days[city]:
            return f"wrong duration for {city}"
    edges = {
        tuple(sorted((left, right)))
        for left, right in normalized["direct_flights"]
    }
    for index in range(len(parsed) - 1):
        left_city = parsed[index][0]
        right_city = parsed[index + 1][0]
        if tuple(sorted((left_city, right_city))) not in edges:
            return f"no direct flight between {left_city} and {right_city}"
    windows_by_city: dict[str, list[dict]] = {}
    for window in normalized["fixed_windows"]:
        windows_by_city.setdefault(window["city"], []).append(window)
    day_start = 1
    for city, stay_days in parsed:
        day_end = day_start + stay_days - 1
        for window in windows_by_city.get(city, ()):
            if not (
                day_start <= window["start_day"]
                and window["end_day"] <= day_end
            ):
                return f"fixed window violated for {city}"
        day_start = day_end
    return ""


def parse_json_spec(answer: Any) -> tuple[dict | None, str]:
    """Parse strict JSON trip_spec from an LLM answer (with fenced fallback)."""
    if not isinstance(answer, str) or not answer.strip():
        return None, "empty response"
    text = answer.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return None, "unparseable JSON trip_spec"
    if isinstance(obj.get("trip_spec"), dict):
        obj = obj["trip_spec"]
    return obj, ""


__all__ = [
    "TRIP_SPEC_KEYS",
    "CONFLICT_MESSAGE",
    "validate_trip_spec",
    "solve_trip_spec",
    "parse_trip_template",
    "diagnose_trip_response",
    "parse_json_spec",
]
