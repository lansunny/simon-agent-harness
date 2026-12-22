"""Unit tests for the verification layer."""

from __future__ import annotations

import unittest

from simon_harness.verify import (
    Calendar,
    Decision,
    EvidenceState,
    SLOT_RE,
    TemplateCalendarTool,
    VALID_DURATIONS,
    WEEKDAYS,
    check_slot_against_spec,
    format_slot,
    format_time,
    merge_intervals,
    parse_json_spec,
    parse_template,
    parse_time,
    select_first,
    select_prior,
    select_scene_cover,
    solve_spec,
    strip_code_fences,
    validate_spec,
    verify,
)


class NeuroSymbolicTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "weekday": "Monday",
            "work_start": "09:00",
            "work_end": "18:00",
            "duration_min": 60,
            "busy_intervals": [["10:00", "11:00"]],
            "avoid_intervals": [["13:00", "14:00"]],
            "earliest_required": True,
        }

    def test_time_and_interval_helpers(self):
        self.assertEqual(WEEKDAYS, ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"))
        self.assertEqual(VALID_DURATIONS, (30, 60, 90))
        self.assertEqual(parse_time("00:00"), 0)
        self.assertEqual(parse_time("09:30"), 570)
        self.assertEqual(parse_time("24:00"), 1440)
        self.assertEqual(format_time(570), "09:30")
        self.assertEqual(format_time(1440), "24:00")
        self.assertEqual(format_slot("Monday", 600, 660), "Monday, 10:00 - 11:00")
        self.assertEqual(
            merge_intervals([(600, 660), (540, 600), (700, 730)]),
            [(540, 660), (700, 730)],
        )
        self.assertEqual(
            strip_code_fences("```json\n{\"a\": 1}\n```"), "{\"a\": 1}"
        )
        for bad in ("9:00", "12:15", "24:30", "25:00", "12:60", "", None, 900):
            with self.assertRaises(ValueError):
                parse_time(bad)

    def test_validate_spec_strict_schema_and_feasibility(self):
        normalized, issue = validate_spec(self.spec)
        self.assertEqual(issue, "")
        self.assertEqual(normalized, self.spec)

        parsed, issue = parse_json_spec(
            "```json\n" + '{"weekday": "Monday"}' + "\n```"
        )
        self.assertEqual(issue, "")
        self.assertEqual(parsed, {"weekday": "Monday"})
        parsed, issue = parse_json_spec("not json")
        self.assertIsNone(parsed)
        self.assertIn("Invalid JSON", issue)
        parsed, issue = parse_json_spec("")
        self.assertIsNone(parsed)
        self.assertTrue(issue)

        bad_specs = []
        missing = dict(self.spec)
        del missing["duration_min"]
        bad_specs.append(missing)
        bad_specs.append(dict(self.spec, weekday="Funday"))
        bad_specs.append(dict(self.spec, work_start="9:00"))
        bad_specs.append(dict(self.spec, work_end="08:00"))
        bad_specs.append(dict(self.spec, duration_min=45))
        bad_specs.append(dict(self.spec, duration_min="60"))
        bad_specs.append(dict(self.spec, duration_min=True))
        bad_specs.append(dict(self.spec, earliest_required=1))
        bad_specs.append(dict(self.spec, busy_intervals="10:00-11:00"))
        bad_specs.append(dict(self.spec, busy_intervals=[["10:00"]]))
        bad_specs.append(dict(self.spec, busy_intervals=[["11:00", "10:00"]]))
        bad_specs.append(dict(self.spec, avoid_intervals=[["09:15", "10:00"]]))
        for bad in bad_specs:
            normalized, issue = validate_spec(bad)
            self.assertIsNone(normalized)
            self.assertTrue(issue)

        empty = dict(
            self.spec,
            work_start="09:00",
            work_end="10:00",
            duration_min=60,
            busy_intervals=[["09:00", "10:00"]],
            avoid_intervals=[],
        )
        normalized, issue = validate_spec(empty)
        self.assertIsNone(normalized)
        self.assertIn("No feasible slot", issue)
        with self.assertRaises(ValueError):
            solve_spec(empty)

    def test_solve_spec_earliest_certificate_and_relaxed_certificate(self):
        spec = {
            "weekday": "Monday",
            "work_start": "09:00",
            "work_end": "18:00",
            "duration_min": 60,
            "busy_intervals": [["09:00", "10:00"]],
            "avoid_intervals": [["11:00", "12:00"]],
            "earliest_required": True,
        }
        solved = solve_spec(spec)
        self.assertEqual(solved["feasible_slots"][0], (600, 660))
        self.assertEqual(solved["feasible_slots"], sorted(solved["feasible_slots"]))
        self.assertEqual(solved["earliest_slot"], "Monday, 10:00 - 11:00")
        certificate = solved["certificate"]
        self.assertIsInstance(certificate, dict)
        self.assertTrue(certificate["earliest_required"])
        self.assertTrue(certificate["all_earlier_blocked"])
        self.assertEqual(len(certificate["blocked_earlier"]), 2)
        first = certificate["blocked_earlier"][0]
        self.assertEqual(first["start_min"], 540)
        self.assertIn("busy 09:00-10:00", first["reasons"])
        self.assertIn("09:00-10:00", first["range"])
        self.assertIn("All earlier slots are blocked", certificate["summary"])
        self.assertIn("Earliest feasible slot is", certificate["summary"])

        relaxed = dict(spec, earliest_required=False)
        solved_relaxed = solve_spec(relaxed)
        self.assertEqual(solved_relaxed["feasible_slots"], solved["feasible_slots"])
        self.assertEqual(solved_relaxed["earliest_slot"], solved["earliest_slot"])
        cert_relaxed = solved_relaxed["certificate"]
        self.assertFalse(cert_relaxed["earliest_required"])
        self.assertEqual(cert_relaxed["blocked_earlier"], [])
        self.assertIn("earliest_required=false", cert_relaxed["summary"])

    def test_slot_checks_reject_negation_explanations_multi_and_nonstrings(self):
        self.assertTrue(SLOT_RE.fullmatch("Monday, 09:00 - 10:00"))
        bad_formats = [
            "Do NOT use Monday, 14:30 - 15:30",
            "not Monday, 09:00 - 10:00",
            "Monday, 09:00 - 10:00 or Monday, 11:00 - 12:00",
            "Option 1: Monday, 09:00 - 10:00",
            "Monday, 09:00 - 10:00 extra",
            "星期一, 09:00 - 10:00",
            "",
            None,
            42,
        ]
        for text in bad_formats:
            result = check_slot_against_spec(text, self.spec)
            self.assertFalse(result["format_ok"], msg=repr(text))
            self.assertFalse(result["legal_feasible"], msg=repr(text))
            self.assertFalse(result["strict_target_match"], msg=repr(text))
            self.assertTrue(result["reason"], msg=repr(text))

        avoid = check_slot_against_spec("Monday, 13:00 - 14:00", self.spec)
        self.assertTrue(avoid["format_ok"])
        self.assertFalse(avoid["legal_feasible"])
        self.assertIn("avoid", avoid["reason"].lower())

        earliest = check_slot_against_spec(
            "Monday, 09:00 - 10:00",
            dict(self.spec, busy_intervals=[], avoid_intervals=[]),
        )
        self.assertTrue(earliest["strict_target_match"])

        later = check_slot_against_spec(
            "Monday, 12:00 - 13:00",
            dict(self.spec, earliest_required=True),
        )
        self.assertTrue(later["format_ok"])
        self.assertTrue(later["legal_feasible"])
        self.assertFalse(later["strict_target_match"])
        self.assertIn("earliest", later["reason"].lower())

    def test_verify_retry_fallback_and_abstain_contract(self):
        class FakeTool:
            def issue(self, answer):
                return "" if answer == "ok" else f"bad:{answer}"

            def repair(self, answer):
                return "ok"

        tool = FakeTool()
        initial = verify(tool, "ok")
        self.assertEqual(initial, Decision("ok", "", "initial"))

        retried = verify(tool, "no", retry=lambda value, reason: "ok")
        self.assertEqual(retried, Decision("ok", "", "retry"))
        self.assertEqual(retried.source, "retry")

        fallback = verify(tool, "no")
        self.assertEqual(fallback, Decision("ok", "bad:no", "solver"))

        abstain = verify(tool, "no", retry=lambda value, reason: "still-bad", fallback=False)
        self.assertEqual(abstain.value, "")
        self.assertEqual(abstain.source, "abstain")
        self.assertTrue(abstain.reason)

        class NoRepair(FakeTool):
            def repair(self, answer):
                return ""

        abstain2 = verify(NoRepair(), "no")
        self.assertEqual(abstain2.source, "abstain")
        self.assertEqual(abstain2.value, "")


class CertificateTests(unittest.TestCase):
    def test_earliest_certificate_requires_all_earlier_slots_ruled_out(self):
        state = EvidenceState(
            work_start="09:00",
            work_end="12:00",
            duration_min=30,
            earliest_required=True,
        )
        state.record_yes("10:30 - 11:00")
        ok, slot, reason = state.has_certificate()
        self.assertFalse(ok)
        self.assertIsNone(slot)
        self.assertIn("09:00", reason)

        state.record_no("09:00 - 09:30")
        ok, _, reason = state.has_certificate()
        self.assertFalse(ok)
        self.assertIn("09:30", reason)

        state.record_no("09:30 - 10:00")
        ok, _, reason = state.has_certificate()
        self.assertFalse(ok)
        self.assertIn("10:00", reason)

        state.record_no("10:00 - 10:30")
        ok, slot, reason = state.has_certificate()
        self.assertTrue(ok)
        self.assertIn("10:30", slot)
        self.assertIn("earliest", reason)

    def test_busy_constraints_and_arbitrary_proof(self):
        busy_state = EvidenceState(
            work_start=540,
            work_end=720,
            duration_min=30,
            busy_intervals=[("09:00", "10:00")],
            earliest_required=True,
        )
        busy_state.record_yes("10:30 - 11:00")
        self.assertTrue(busy_state.is_slot_ruled_out("09:00 - 09:30"))
        self.assertTrue(busy_state.is_slot_ruled_out("09:30 - 10:00"))
        self.assertFalse(busy_state.is_slot_ruled_out("10:00 - 10:30"))
        self.assertFalse(busy_state.has_certificate()[0])
        busy_state.record_no("10:00 - 10:30")
        ok, slot, reason = busy_state.has_certificate()
        self.assertTrue(ok)
        self.assertIn("10:30", slot)
        self.assertIn("all earlier", reason.lower())

        arbitrary = EvidenceState(
            work_start="09:00",
            work_end="12:00",
            duration_min=30,
            earliest_required=False,
        )
        arbitrary.record_yes("10:30 - 11:00")
        ok, slot, reason = arbitrary.has_certificate()
        self.assertTrue(ok)
        self.assertIn("10:30", slot)
        self.assertIn("earliest_required=false", reason)

        empty = EvidenceState(
            work_start="09:00",
            work_end="12:00",
            duration_min=30,
            earliest_required=True,
        )
        self.assertEqual(empty.has_certificate()[0], False)
        self.assertTrue(empty.is_slot_ruled_out("08:00 - 08:30"))
        self.assertTrue(empty.is_slot_ruled_out("09:15 - 09:45"))

    def test_selector_helpers_and_earliest_override(self):
        self.assertEqual(select_first(["b", "a"]), "b")
        self.assertEqual(select_first([630, 540, 570]), 630)
        self.assertEqual(
            select_first([630, 540, 570], earliest_required=True), 540
        )
        rates = {"a": 0.2, "b": 0.8, "c": 0.8}
        self.assertEqual(select_prior(["a", "b", "c"], rates), "b")
        self.assertEqual(
            select_prior(
                ["b", "a"], {"a": 0.2, "b": 0.8}, earliest_required=True
            ),
            "a",
        )
        scenarios = {0: {1}, 1: {2}, 2: {0, 2}}
        self.assertEqual(
            select_scene_cover([0, 1, 2], scenarios, covered={0}), 2
        )
        self.assertEqual(
            select_scene_cover([0, 1, 2], scenarios, covered={0, 2}), 0
        )
        state = EvidenceState(earliest_required=True)
        self.assertIn(
            state.select_prior([630, 540, 570], {540: 0.1, 570: 0.2, 630: 0.9}),
            (540, 570, 630),
        )
        self.assertEqual(
            state.select_prior([630, 540, 570], {540: 0.1, 570: 0.2, 630: 0.9}),
            540,
        )


class TemplateAdapterTests(unittest.TestCase):
    PROMPT = (
        "TASK: You need to schedule a meeting for A and B for one hour between "
        "the work hours of 9:00 to 17:00 on Monday.\n\n"
        "Here are the existing schedules for everyone during the day:\n"
        "A has meetings on Monday during 10:00 to 11:00;\n"
        "B is free on Monday.\n\n"
        "Find a time that works for everyone's schedule and constraints. \n"
        "SOLUTION: "
    )

    def test_parse_template_and_tool_behavior(self):
        tool = parse_template(self.PROMPT)
        self.assertIsInstance(tool, TemplateCalendarTool)
        self.assertIsInstance(tool, Calendar)
        self.assertEqual(tool.days, ("Monday",))
        self.assertEqual(tool.duration, 60)
        self.assertFalse(tool.earliest)
        self.assertIn(("Monday", 600, 660), tool.busy)
        candidates = list(tool.candidates())
        self.assertTrue(candidates)
        self.assertEqual(candidates[0], "Monday, 09:00 - 10:00")
        self.assertNotIn("Monday, 10:00 - 11:00", candidates)
        self.assertEqual(tool.issue(candidates[0]), "")
        self.assertEqual(tool.repair(candidates[0]), candidates[0])
        self.assertTrue(tool.issue("Monday, 10:00 - 11:00"))

        earliest_tool = TemplateCalendarTool(
            ("Monday",), 60, (), (), True
        )
        self.assertEqual(
            earliest_tool.issue("Monday, 12:00 - 13:00"),
            "An earlier valid time exists. The request requires the earliest time.",
        )
        self.assertEqual(earliest_tool.repair("bad"), "Monday, 09:00 - 10:00")

    def test_rejects_colloquial_and_negated_or_multi_answers(self):
        with self.assertRaises(ValueError):
            parse_template("明天下午帮我约个会，避开午饭时间。")
        with self.assertRaises(ValueError):
            parse_template("我周一 10 点之后有空，安排一小时会议。")

        tool = parse_template(self.PROMPT)
        bad_answers = [
            "Do NOT use Monday, 14:30 - 15:30",
            "Option 1: Monday, 09:00 - 10:00",
            "Monday, 09:00 - 10:00 or Tuesday, 10:00 - 11:00",
            "Monday, 09:00 - 10:00 because it is free",
            "",
            None,
        ]
        for answer in bad_answers:
            self.assertTrue(tool.issue(answer), msg=repr(answer))


if __name__ == "__main__":
    unittest.main()
