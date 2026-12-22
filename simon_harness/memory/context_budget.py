"""Bounded context assembly with strict priority tiers and token proxies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


class ContextBudgetError(ValueError):
    """Raised when mandatory Tier-0 items alone exceed the context budget."""


@dataclass(frozen=True)
class ContextItem:
    """One context fragment with a priority tier.

    Tier 0 is mandatory, Tier 1 is active state, Tier 2 is verified memory,
    and Tier 3 is optional history.
    """

    key: str
    text: str
    tier: int
    source_ref: str = ""

    def __post_init__(self) -> None:
        if self.tier not in (0, 1, 2, 3):
            raise ValueError("tier must be one of 0, 1, 2, 3")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3000 <= code <= 0x303F  # CJK symbols and punctuation
        or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul syllables
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        or 0xFF00 <= code <= 0xFFEF  # Fullwidth forms / CJK punctuation
        or 0x20000 <= code <= 0x2A6DF  # CJK Extension B
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
    )


def estimate_units(text: Any) -> int:
    """Deterministically approximate token units without external libraries.

    Each CJK character costs 1 unit.  Each contiguous ASCII run (word or
    token) costs ``ceil(len(run) / 4) + 1`` units.  Whitespace separates runs
    and costs nothing.  Other non-ASCII characters cost 1 unit each.
    """
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0

    units = 0
    ascii_run = 0

    def flush_ascii_run() -> None:
        nonlocal ascii_run, units
        if ascii_run:
            units += (ascii_run + 3) // 4 + 1
            ascii_run = 0

    for char in text:
        if _is_cjk(char):
            flush_ascii_run()
            units += 1
        elif char.isspace():
            flush_ascii_run()
        elif ord(char) < 128:
            ascii_run += 1
        else:
            flush_ascii_run()
            units += 1
    flush_ascii_run()
    return units


@dataclass
class AssembledContext:
    """Result of priority-tiered context assembly."""

    kept: list[ContextItem]
    dropped: list[ContextItem]
    used_units: int
    max_units: int
    truncated_keys: list[str]

    @property
    def kept_items(self) -> list[ContextItem]:
        return self.kept

    @property
    def dropped_items(self) -> list[ContextItem]:
        return self.dropped

    @property
    def kept_keys(self) -> list[str]:
        return [item.key for item in self.kept]

    @property
    def dropped_keys(self) -> list[str]:
        return [item.key for item in self.dropped]


class ContextBudgeter:
    """Assemble context by keeping low-tier items before optional ones."""

    def __init__(self, max_units: int) -> None:
        if isinstance(max_units, bool) or not isinstance(max_units, (int, float)):
            raise ValueError("max_units must be a non-negative number")
        if max_units < 0:
            raise ValueError("max_units must be non-negative")
        self.max_units = max_units

    def assemble(self, items: Iterable[ContextItem]) -> AssembledContext:
        item_list = list(items)
        tier_zero = [item for item in item_list if item.tier == 0]
        tier_zero_units = sum(estimate_units(item.text) for item in tier_zero)
        if tier_zero_units > self.max_units:
            raise ContextBudgetError(
                f"Tier 0 items require {tier_zero_units} units, "
                f"exceeding max_units={self.max_units}"
            )

        ordered = sorted(item_list, key=lambda item: item.tier)
        kept: list[ContextItem] = []
        dropped: list[ContextItem] = []
        used_units = 0
        for item in ordered:
            units = estimate_units(item.text)
            if item.tier == 0:
                kept.append(item)
                used_units += units
            elif used_units + units <= self.max_units:
                kept.append(item)
                used_units += units
            else:
                dropped.append(item)

        return AssembledContext(
            kept=kept,
            dropped=dropped,
            used_units=used_units,
            max_units=self.max_units,
            truncated_keys=[item.key for item in dropped],
        )


def bound_tool_result(
    text: Any, max_units: int, source_ref: str = ""
) -> dict[str, Any]:
    """Truncate a tool result to at most ``max_units`` estimated units."""
    if isinstance(max_units, bool) or not isinstance(max_units, (int, float)):
        raise ValueError("max_units must be a non-negative number")
    if max_units < 0:
        raise ValueError("max_units must be non-negative")
    if text is None:
        normalized = ""
    elif isinstance(text, str):
        normalized = text
    else:
        normalized = str(text)

    original_units = estimate_units(normalized)
    if original_units <= max_units:
        return {
            "text": normalized,
            "truncated": False,
            "source_ref": source_ref,
            "original_units": original_units,
            "kept_units": original_units,
        }

    low = 0
    high = len(normalized)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_units(normalized[:mid]) <= max_units:
            low = mid
        else:
            high = mid - 1
    kept_text = normalized[:low]
    kept_units = estimate_units(kept_text)
    return {
        "text": kept_text,
        "truncated": True,
        "source_ref": source_ref,
        "original_units": original_units,
        "kept_units": kept_units,
    }
