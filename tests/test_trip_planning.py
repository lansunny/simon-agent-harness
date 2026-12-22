"""Offline tests for Natural Plan trip solver and benchmark helpers."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import trip_planning_bench as bench
from simon_harness.verify.trip_solver import (
    CONFLICT_MESSAGE,
    diagnose_trip_response,
    parse_trip_template,
    solve_trip_spec,
    validate_trip_spec,
)


class TripSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = bench.load_english_tasks()
        cls.answers = bench.load_english_answers()

    def test_parse_template_parses_all_50_official_prompts(self):
        self.assertEqual(len(self.questions), 50)
        for task in self.questions:
            prompt = task["prompt_0shot"]
            spec = parse_trip_template(prompt)
            self.assertIsNotNone(
                spec, f"template parse failed for {task['key']}"
            )
            normalized, issue = validate_trip_spec(spec)
            self.assertEqual(issue, "", task["key"])
            self.assertIsNotNone(normalized)
            self.assertEqual(
                sum(c["days"] for c in spec["cities"])
                - (len(spec["cities"]) - 1),
                spec["total_days"],
            )

    def test_solve_all_50_official_and_official_exact_match(self):
        feasible = 0
        exact = 0
        for task in self.questions:
            key = task["key"]
            spec = parse_trip_template(task["prompt_0shot"])
            self.assertIsNotNone(spec)
            normalized, issue = validate_trip_spec(spec)
            self.assertEqual(issue, "", key)
            solved = solve_trip_spec(normalized)
            self.assertEqual(
                diagnose_trip_response(solved["formatted_plan"], normalized),
                "",
                key,
            )
            feasible += 1
            parsed_plan = bench.official_parse_response(
                solved["formatted_plan"]
            )
            answer = self.answers[key]
            score = bench.official_compute_example_score(
                answer["cities"],
                answer["durations"],
                parsed_plan,
            )
            if score == 1.0:
                exact += 1
        self.assertEqual(feasible, 50)
        self.assertGreaterEqual(exact, 49)

    def test_build_colloquial_tasks_30_and_template_returns_none(self):
        tasks = bench.build_colloquial_tasks(
            self.questions, limit=30
        )
        self.assertEqual(len(tasks), 30)
        self.assertEqual(
            [row["key"] for row in tasks],
            [row["key"] for row in sorted(self.questions, key=lambda r: r["key"])[:30]],
        )
        for task in tasks:
            prompt = task["prompt"]
            self.assertIsNone(
                parse_trip_template(prompt),
                f"colloquial prompt parsed as template: {task['key']}",
            )
            self.assertNotIn("You plan to visit", prompt)
            self.assertNotIn(
                "Here are the cities that have direct flights:", prompt
            )
            normalized, issue = validate_trip_spec(task["spec"])
            self.assertEqual(issue, "")
            self.assertIsNotNone(normalized)
            self.assertTrue(
                any(ord(char) > 127 for char in prompt)
            )
        with tempfile.TemporaryDirectory(
            prefix="simon_trip_colloquial_"
        ) as tmp:
            path = Path(tmp) / "colloquial.jsonl"
            bench.write_colloquial_file(path, self.questions, limit=30)
            loaded = bench.load_colloquial_tasks(path)
            self.assertEqual(len(loaded), 30)
            self.assertEqual(
                [row["key"] for row in loaded],
                [row["key"] for row in tasks],
            )

    def test_validate_rejects_invalid_specs(self):
        base = {
            "total_days": 3,
            "cities": [{"name": "A", "days": 2}, {"name": "B", "days": 2}],
            "direct_flights": [["A", "B"]],
            "fixed_windows": [
                {"city": "A", "start_day": 1, "end_day": 2}
            ],
        }
        normalized, issue = validate_trip_spec(base)
        self.assertEqual(issue, "")
        self.assertIsNotNone(normalized)

        wrong_total = dict(base, total_days=4)
        self.assertIsNotNone(validate_trip_spec(wrong_total)[1])

        duplicate_cities = dict(
            base,
            cities=[
                {"name": "A", "days": 2},
                {"name": "A", "days": 2},
            ],
        )
        self.assertIsNotNone(validate_trip_spec(duplicate_cities)[1])

        unknown_flight = dict(base, direct_flights=[["A", "Z"]])
        self.assertIsNotNone(validate_trip_spec(unknown_flight)[1])

        invalid_window = dict(
            base,
            fixed_windows=[
                {"city": "A", "start_day": 3, "end_day": 2}
            ],
        )
        self.assertIsNotNone(validate_trip_spec(invalid_window)[1])

        out_of_range_window = dict(
            base,
            fixed_windows=[
                {"city": "A", "start_day": 1, "end_day": 4}
            ],
        )
        self.assertIsNotNone(
            validate_trip_spec(out_of_range_window)[1]
        )

        unsolvable = {
            "total_days": 4,
            "cities": [
                {"name": "A", "days": 2},
                {"name": "B", "days": 2},
                {"name": "C", "days": 2},
            ],
            "direct_flights": [["A", "B"]],
            "fixed_windows": [],
        }
        normalized_unsolvable, issue_unsolvable = validate_trip_spec(
            unsolvable
        )
        self.assertIsNone(normalized_unsolvable)
        self.assertEqual(issue_unsolvable, CONFLICT_MESSAGE)
        with self.assertRaises(ValueError):
            solve_trip_spec(unsolvable)

        dedupe = dict(
            base,
            direct_flights=[["B", "A"], ["A", "B"]],
        )
        normalized_dedupe, issue_dedupe = validate_trip_spec(dedupe)
        self.assertEqual(issue_dedupe, "")
        self.assertEqual(len(normalized_dedupe["direct_flights"]), 1)

    def test_diagnose_trip_response(self):
        base = {
            "total_days": 3,
            "cities": [{"name": "A", "days": 2}, {"name": "B", "days": 2}],
            "direct_flights": [["A", "B"]],
            "fixed_windows": [
                {"city": "A", "start_day": 1, "end_day": 2}
            ],
        }
        normalized, issue = validate_trip_spec(base)
        self.assertEqual(issue, "")
        good = solve_trip_spec(normalized)["formatted_plan"]
        self.assertEqual(diagnose_trip_response(good, normalized), "")
        self.assertEqual(
            diagnose_trip_response("not a plan", normalized),
            "unparseable format",
        )


class TripBenchmarkHelperTests(unittest.TestCase):
    def test_mcnemar_exact_and_paired(self):
        self.assertEqual(bench.mcnemar_exact_p(0, 0), 1.0)
        self.assertEqual(bench.mcnemar_exact_p(5, 0), 0.0625)
        self.assertEqual(bench.mcnemar_exact_p(0, 5), 0.0625)
        self.assertEqual(bench.mcnemar_exact_p(4, 1), 0.375)
        with self.assertRaises(ValueError):
            bench.mcnemar_exact_p(-1, 0)
        with self.assertRaises(ValueError):
            bench.mcnemar_exact_p(True, 0)
        with self.assertRaises(ValueError):
            bench.paired_mcnemar([1], [1, 0])
        paired = bench.paired_mcnemar(
            [1, 1, 0, 0], [0, 0, 0, 0]
        )
        self.assertEqual(paired["b"], 2)
        self.assertEqual(paired["c"], 0)
        self.assertEqual(paired["discordant"], 2)
        self.assertEqual(paired["p_value"], 0.5)
        dict_paired = bench.paired_mcnemar(
            {"a": 1, "b": 0}, {"a": 0, "b": 1}
        )
        self.assertEqual(dict_paired["b"], 1)
        self.assertEqual(dict_paired["c"], 1)
        self.assertEqual(dict_paired["p_value"], 1.0)

    def test_offline_default_and_synthetic_cache_are_deterministic(self):
        questions = bench.load_english_tasks()
        answers = bench.load_english_answers()
        first_task = questions[0]
        first_key = first_task["key"]
        first_answer = answers[first_key]
        spec = validate_trip_spec(
            parse_trip_template(first_task["prompt_0shot"])
        )[0]
        formatted = solve_trip_spec(spec)["formatted_plan"]
        colloquial_one = bench.build_colloquial_tasks(
            [first_task], limit=1
        )

        with tempfile.TemporaryDirectory(
            prefix="simon_trip_offline_"
        ) as tmp:
            root = Path(tmp)
            q_path = root / "questions.jsonl"
            a_path = root / "answers.jsonl"
            c_path = root / "colloquial.jsonl"
            cache_path = root / "cache.jsonl"
            q_path.write_text(
                json.dumps(first_task, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            a_path.write_text(
                json.dumps(first_answer, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            c_path.write_text(
                json.dumps(colloquial_one[0], ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            bad_spec = dict(spec, total_days=999)
            cache_rows = [
                {
                    "subset": "english_50",
                    "key": first_key,
                    "stage": "direct",
                    "requested": "deepseek-flash",
                    "model": "deepseek-flash",
                    "answer": formatted,
                    "finish": "stop",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    "seconds": 0.01,
                },
                {
                    "subset": "english_50",
                    "key": first_key,
                    "stage": "self_check",
                    "requested": "deepseek-flash",
                    "model": "deepseek-flash",
                    "answer": "bad answer",
                    "finish": "stop",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                    "seconds": 0.01,
                },
                {
                    "subset": "english_50",
                    "key": first_key,
                    "stage": "extract",
                    "requested": "deepseek-flash",
                    "model": "deepseek-flash",
                    "answer": json.dumps(bad_spec),
                    "finish": "stop",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    "seconds": 0.01,
                },
                {
                    "subset": "english_50",
                    "key": first_key,
                    "stage": "repair",
                    "requested": "deepseek-flash",
                    "model": "deepseek-flash",
                    "answer": json.dumps(spec),
                    "finish": "stop",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    "seconds": 0.01,
                },
                {
                    "subset": "colloquial_30",
                    "key": first_key,
                    "stage": "extract",
                    "requested": "deepseek-flash",
                    "model": "deepseek-flash",
                    "answer": json.dumps(spec),
                    "finish": "stop",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    "seconds": 0.01,
                },
            ]
            cache_path.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n"
                    for row in cache_rows
                ),
                encoding="utf-8",
            )
            summary_path_a = root / "a" / "summary.json"
            report_path_a = root / "a" / "report.md"
            summary_path_b = root / "b" / "summary.json"
            report_path_b = root / "b" / "report.md"
            summary = bench.offline_evaluate(
                questions_path=q_path,
                answers_path=a_path,
                colloquial_path=c_path,
                cache_path=cache_path,
                summary_path=summary_path_a,
                report_path=report_path_a,
            )
            bench.offline_evaluate(
                questions_path=q_path,
                answers_path=a_path,
                colloquial_path=c_path,
                cache_path=cache_path,
                summary_path=summary_path_b,
                report_path=report_path_b,
            )
            self.assertEqual(
                summary_path_a.read_bytes(), summary_path_b.read_bytes()
            )
            self.assertEqual(
                report_path_a.read_bytes(), report_path_b.read_bytes()
            )
            english = summary["subsets"]["english_50"]["methods"]
            colloquial = summary["subsets"]["colloquial_30"]["methods"]
            self.assertEqual(english["template_regex_oracle"]["solved"], 1)
            self.assertEqual(english["template_regex_oracle"]["solve_rate"], 1.0)
            self.assertEqual(english["llm_direct"]["solved"], 1)
            self.assertEqual(english["llm_self_check"]["solved"], 0)
            self.assertEqual(english["neuro_symbolic_harness"]["solved"], 1)
            self.assertEqual(
                english["neuro_symbolic_harness"]["spec_valid_rate"], 1.0
            )
            self.assertEqual(
                english["neuro_symbolic_harness"]["repair_used_count"], 1
            )
            self.assertEqual(colloquial["template_regex_only"]["solved"], 0)
            self.assertEqual(colloquial["neuro_symbolic_harness"]["solved"], 1)
            self.assertEqual(
                colloquial["neuro_symbolic_harness"]["repair_used_count"], 0
            )
            self.assertIn(
                "neuro_symbolic_harness_vs_llm_direct",
                summary["subsets"]["english_50"]["mcnemar"],
            )
            text = summary_path_a.read_text(encoding="utf-8")
            self.assertNotIn('"timestamp"', text)
            self.assertNotIn('"created_at"', text)

    def test_config_env_and_settings_without_leaking_secret(self):
        with patch.dict(
            os.environ,
            {"DEEPSEEK_API_KEY": "sk-secret-test"},
            clear=False,
        ):
            cfg = bench.config()
            self.assertEqual(cfg.api_key, "sk-secret-test")
            self.assertNotIn("sk-secret-test", repr(cfg))
        with tempfile.TemporaryDirectory(
            prefix="simon_trip_config_"
        ) as tmp:
            root = Path(tmp)
            app_dir = root / "app"
            app_dir.mkdir()
            (app_dir / "config.py").write_text(
                "class Settings:\n"
                "    DEEPSEEK_API_KEY = 'sk-settings-secret'\n"
                "    model = 'deepseek-flash'\n"
                "    base_url = 'https://example.invalid'\n"
                "settings = Settings()\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env.pop("DEEPSEEK_API_KEY", None)
            env.pop("DEEPSEEK_MODEL", None)
            env.pop("DEEPSEEK_BASE_URL", None)
            with patch.dict(os.environ, env, clear=True):
                cfg = bench.config(root)
                self.assertEqual(cfg.api_key, "sk-settings-secret")
                self.assertEqual(cfg.base_url, "https://example.invalid")
                self.assertNotIn("sk-settings-secret", repr(cfg))

    def test_official_english_template_oracle_and_colloquial_template_zero(self):
        with tempfile.TemporaryDirectory(
            prefix="simon_trip_default_"
        ) as tmp:
            root = Path(tmp)
            summary = bench.offline_evaluate(
                cache_path=root / "empty_cache.jsonl",
                summary_path=root / "summary.json",
                report_path=root / "report.md",
            )
            english = summary["subsets"]["english_50"]["methods"]
            colloquial = summary["subsets"]["colloquial_30"]["methods"]
            self.assertGreaterEqual(
                english["template_regex_oracle"]["solved"], 49
            )
            self.assertGreaterEqual(
                english["template_regex_oracle"]["solve_rate"], 0.98
            )
            self.assertEqual(
                colloquial["template_regex_only"]["solved"], 0
            )
            self.assertEqual(
                colloquial["template_regex_only"]["solve_rate"], 0.0
            )
            self.assertEqual(summary["meta"]["n_total"], 80)


if __name__ == "__main__":
    unittest.main()
