"""Verification layer: strict symbolic checks, certificates, and legacy template adapter."""

from .certificate import (
    EvidenceState,
    GRID_STEP,
    select_first,
    select_prior,
    select_scene_cover,
)
from .neuro_symbolic import (
    Decision,
    SLOT_RE,
    Tool,
    VALID_DURATIONS,
    WEEKDAYS,
    check_slot_against_spec,
    format_slot,
    format_time,
    merge_intervals,
    parse_json_spec,
    parse_time,
    solve_spec,
    strip_code_fences,
    validate_spec,
    verify,
)
from .template_adapter import (
    Calendar,
    TemplateCalendarTool,
    parse,
    parse_template,
)

__all__ = [
    "Calendar",
    "Decision",
    "EvidenceState",
    "GRID_STEP",
    "SLOT_RE",
    "TemplateCalendarTool",
    "Tool",
    "VALID_DURATIONS",
    "WEEKDAYS",
    "check_slot_against_spec",
    "format_slot",
    "format_time",
    "merge_intervals",
    "parse",
    "parse_json_spec",
    "parse_template",
    "parse_time",
    "select_first",
    "select_prior",
    "select_scene_cover",
    "solve_spec",
    "strip_code_fences",
    "validate_spec",
    "verify",
]
