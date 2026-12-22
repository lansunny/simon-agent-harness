"""Offline replay for the colloquial Chinese neuro-symbolic scheduling benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.verify.neuro_symbolic import (
    check_slot_against_spec,
    parse_json_spec,
    solve_spec,
    validate_spec,
)
from simon_harness.verify.template_adapter import parse_template

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CASES_PATH = DATA / "nl_colloquial_cases.jsonl"
CACHE_PATH = DATA / "caches" / "nl_calendar_deepseek.jsonl"
SCORES_PATH = ROOT / "results" / "nl_calendar_scores.csv"
REPORT_PATH = ROOT / "results" / "nl_calendar_report.md"

METHODS = (
    "template_regex_only",
    "llm_direct",
    "llm_generic_retry",
    "neuro_symbolic_harness",
)
CSV_FIELDS = (
    "method",
    "key",
    "category",
    "earliest_required",
    "answer",
    "format_ok",
    "legal_feasible",
    "strict_target_match",
    "reason",
    "spec_exact_match",
    "repair_used",
    "certificate",
)
STAGE_ALIASES = {
    "direct": "direct",
    "llm_direct": "direct",
    "self_check": "self_check",
    "llm_self_check": "self_check",
    "self_reflect": "self_check",
    "retry": "self_check",
    "generic_retry": "self_check",
    "llm_generic_retry": "self_check",
    "extract": "extract",
    "extraction": "extract",
    "extract_spec": "extract",
    "extract_json": "extract",
    "harness_extract": "extract",
    "repair": "repair",
    "repair_spec": "repair",
    "repair_json": "repair",
    "harness_repair": "repair",
}


def load_cases(path=None) -> list[dict]:
    source = Path(path) if path is not None else CASES_PATH
    cases = []
    with source.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise ValueError(
                    f"invalid JSON on line {line_no} of {source}: {exc}"
                ) from exc
            cases.append(row)
    return cases


def _canonical_stage(stage):
    if not isinstance(stage, str):
        return stage
    return STAGE_ALIASES.get(stage, stage)


def load_cache(path=None) -> dict[tuple[str, str], dict]:
    source = Path(path) if path is not None else CACHE_PATH
    records: dict[tuple[str, str], dict] = {}
    if not source.exists():
        return records
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = row.get("key")
            stage = _canonical_stage(row.get("stage"))
            if isinstance(key, str) and isinstance(stage, str):
                records[(key, stage)] = row
    return records


def _cache_answer(records, key, stage) -> str:
    record = records.get((key, stage))
    if not isinstance(record, dict):
        return ""
    answer = record.get("answer")
    return answer if isinstance(answer, str) else ""


def parse_and_validate_spec(answer):
    raw_obj, issue = parse_json_spec(answer)
    if issue:
        return None, issue
    return validate_spec(raw_obj)


def find_missing_stages(cases, records) -> list[tuple[str, str]]:
    missing = []
    for case in cases:
        key = case["key"]
        for stage in ("direct", "self_check", "extract"):
            if (key, stage) not in records:
                missing.append((key, stage))
        extract = records.get((key, "extract"))
        if extract is not None:
            _norm, issue = parse_and_validate_spec(
                extract.get("answer", "")
            )
            if issue and (key, "repair") not in records:
                missing.append((key, "repair"))
    return missing


def run_template_baseline(prompt) -> str:
    try:
        parsed = parse_template(prompt)
    except Exception:
        return "parse_error"
    if isinstance(parsed, str):
        return parsed
    candidates = getattr(parsed, "candidates", None)
    if callable(candidates):
        return next(candidates(), "")
    return ""


def evaluate_all(cases, records) -> list[dict]:
    rows = []
    ordered_cases = sorted(cases, key=lambda row: row.get("key", ""))
    for case in ordered_cases:
        key = case["key"]
        category = case.get("category", "")
        gt_spec = case["spec"]
        gt_solve = solve_spec(gt_spec)
        earliest_required = bool(gt_spec["earliest_required"])

        template_answer = run_template_baseline(case["prompt"])
        template_check = check_slot_against_spec(template_answer, gt_spec)
        template_reason = template_check["reason"]
        if template_answer == "parse_error":
            template_reason = "parse_error"
        rows.append(
            {
                "method": "template_regex_only",
                "key": key,
                "category": category,
                "earliest_required": earliest_required,
                "answer": template_answer,
                "format_ok": template_check["format_ok"],
                "legal_feasible": template_check["legal_feasible"],
                "strict_target_match": template_check["strict_target_match"],
                "reason": template_reason,
                "spec_exact_match": None,
                "repair_used": None,
                "certificate": None,
            }
        )

        direct_answer = _cache_answer(records, key, "direct")
        direct_check = check_slot_against_spec(direct_answer, gt_spec)
        rows.append(
            {
                "method": "llm_direct",
                "key": key,
                "category": category,
                "earliest_required": earliest_required,
                "answer": direct_answer,
                "format_ok": direct_check["format_ok"],
                "legal_feasible": direct_check["legal_feasible"],
                "strict_target_match": direct_check["strict_target_match"],
                "reason": direct_check["reason"],
                "spec_exact_match": None,
                "repair_used": None,
                "certificate": None,
            }
        )

        retry_answer = _cache_answer(records, key, "self_check")
        retry_check = check_slot_against_spec(retry_answer, gt_spec)
        rows.append(
            {
                "method": "llm_generic_retry",
                "key": key,
                "category": category,
                "earliest_required": earliest_required,
                "answer": retry_answer,
                "format_ok": retry_check["format_ok"],
                "legal_feasible": retry_check["legal_feasible"],
                "strict_target_match": retry_check["strict_target_match"],
                "reason": retry_check["reason"],
                "spec_exact_match": None,
                "repair_used": None,
                "certificate": None,
            }
        )

        extract_answer = _cache_answer(records, key, "extract")
        normalized, issue = parse_and_validate_spec(extract_answer)
        repair_used = False
        final_issue = issue
        harness_certificate = ""
        if issue:
            repair_record = records.get((key, "repair"))
            if repair_record is not None:
                repair_used = True
                repair_answer = _cache_answer(records, key, "repair")
                normalized, final_issue = parse_and_validate_spec(
                    repair_answer
                )
        if normalized is not None and not final_issue:
            solved = solve_spec(normalized)
            harness_answer = solved["earliest_slot"]
            spec_exact_match = (
                solved["feasible_slots"] == gt_solve["feasible_slots"]
                and solved["earliest_slot"] == gt_solve["earliest_slot"]
            )
            certificate = solved["certificate"]
            harness_certificate = (
                certificate.get("summary", "")
                if isinstance(certificate, dict)
                else str(certificate)
            )
            harness_check = check_slot_against_spec(harness_answer, gt_spec)
            harness_reason = harness_check["reason"]
        else:
            harness_answer = ""
            spec_exact_match = False
            harness_check = {
                "format_ok": False,
                "legal_feasible": False,
                "strict_target_match": False,
            }
            harness_reason = final_issue or "extraction validation failed"
        rows.append(
            {
                "method": "neuro_symbolic_harness",
                "key": key,
                "category": category,
                "earliest_required": earliest_required,
                "answer": harness_answer,
                "format_ok": harness_check["format_ok"],
                "legal_feasible": harness_check["legal_feasible"],
                "strict_target_match": harness_check["strict_target_match"],
                "reason": harness_reason,
                "spec_exact_match": bool(spec_exact_match),
                "repair_used": bool(repair_used),
                "certificate": harness_certificate,
            }
        )
    return rows


def summarize(rows) -> dict:
    summary = {}
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        summary[method] = {
            "n": len(method_rows),
            "format_ok": sum(1 for r in method_rows if r["format_ok"]),
            "legal_feasible": sum(
                1 for r in method_rows if r["legal_feasible"]
            ),
            "strict_target_match": sum(
                1 for r in method_rows if r["strict_target_match"]
            ),
            "spec_exact_match": sum(
                1
                for r in method_rows
                if r.get("spec_exact_match") is True
            ),
            "repair_used": sum(
                1 for r in method_rows if r.get("repair_used") is True
            ),
        }
    return summary


def mcnemar_exact_p(b: int, c: int) -> float:
    if (
        not isinstance(b, int)
        or isinstance(b, bool)
        or not isinstance(c, int)
        or isinstance(c, bool)
        or b < 0
        or c < 0
    ):
        raise ValueError("b and c must be non-negative integers")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


mcnemar_p_value = mcnemar_exact_p


def paired_mcnemar(scores_a, scores_b) -> dict:
    if len(scores_a) != len(scores_b):
        raise ValueError("paired score lists must have equal length")
    b = sum(
        1 for x, y in zip(scores_a, scores_b) if bool(x) and not bool(y)
    )
    c = sum(
        1 for x, y in zip(scores_a, scores_b) if not bool(x) and bool(y)
    )
    return {
        "a_only": b,
        "b_only": c,
        "b": b,
        "c": c,
        "discordant": b + c,
        "p_value": mcnemar_exact_p(b, c),
    }


def _cache_token_totals(records):
    prompt_tokens = 0
    completion_tokens = 0
    calls = 0
    for record in (records or {}).values():
        if not isinstance(record, dict):
            continue
        calls += 1
        usage = record.get("usage")
        if isinstance(usage, dict):
            try:
                prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens += int(
                    usage.get("completion_tokens", 0) or 0
                )
            except (TypeError, ValueError):
                pass
    return calls, prompt_tokens, completion_tokens


def render_report(rows, cases, records) -> str:
    summary = summarize(rows)
    lines = [
        "# Non-Template Colloquial Neuro-Symbolic Scheduling Benchmark",
        "",
        "40 条中文/中英夹杂口语化会议排期场景。严格目标命中定义为：输出是单一 "
        "\"Weekday, HH:MM - HH:MM\" 格式的合法可行时段（星期、时长、工作时段、"
        "不与 busy/avoid 冲突）；若 `earliest_required=true`，还必须是 ground truth "
        "最早可行时段。所有提示词与重试触发均不使用 ground truth。"
        "`llm_generic_retry` 是无泄露的 1 轮 self-check，对全部 40 题要求复查所有约束、"
        "修订、排除项与最早要求后只输出最终 slot。"
        "`neuro_symbolic_harness` 的 `spec_exact_match` 表示提取 spec 产生的可行集合与"
        "最早时段均与 ground truth 一致；CSV 中该方法的 `certificate` 列给出 solver "
        "对最早可行时段及更早被阻塞时段的证书。",
        "",
        "| method | format_ok | legal_feasible | strict_target_match | spec_exact_match | repair_used |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        s = summary[method]
        if method == "neuro_symbolic_harness":
            spec = f"{s['spec_exact_match']}/{s['n']}"
            repair = f"{s['repair_used']}/{s['n']}"
        else:
            spec = "-"
            repair = "-"
        lines.append(
            f"| {method} | {s['format_ok']}/{s['n']} | "
            f"{s['legal_feasible']}/{s['n']} | "
            f"{s['strict_target_match']}/{s['n']} | {spec} | {repair} |"
        )
    strict = {
        method: {
            row["key"]: row["strict_target_match"]
            for row in rows
            if row["method"] == method
        }
        for method in METHODS
    }
    keys = sorted(strict["neuro_symbolic_harness"])
    lines.extend(
        [
            "",
            "## 配对双侧精确 McNemar 检验（指标：strict_target_match）",
            "",
        ]
    )
    for baseline in (
        "llm_direct",
        "llm_generic_retry",
        "template_regex_only",
    ):
        comp = paired_mcnemar(
            [strict["neuro_symbolic_harness"][key] for key in keys],
            [strict[baseline][key] for key in keys],
        )
        lines.append(
            f"- neuro_symbolic_harness vs {baseline}: "
            f"仅前者的命中 {comp['b']}，仅后者的命中 {comp['c']}，"
            f"双侧精确 p = {comp['p_value']:.6g}。"
        )
    calls, prompt_tokens, completion_tokens = _cache_token_totals(records)
    lines.extend(
        [
            "",
            f"缓存 API 记录数：{calls}；输入 token：{prompt_tokens}；"
            f"输出 token：{completion_tokens}。离线复评输出不含时间戳。",
        ]
    )
    return "\n".join(lines) + "\n"


def _bool_text(value) -> str:
    return "true" if bool(value) else "false"


def write_outputs(
    rows,
    cases,
    records,
    scores_path=None,
    report_path=None,
) -> None:
    scores = Path(scores_path) if scores_path is not None else SCORES_PATH
    report = Path(report_path) if report_path is not None else REPORT_PATH
    scores.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    method_order = {method: idx for idx, method in enumerate(METHODS)}
    ordered_rows = sorted(
        rows,
        key=lambda r: (r["key"], method_order.get(r["method"], 99)),
    )
    with scores.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=CSV_FIELDS,
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in ordered_rows:
            writer.writerow(
                {
                    "method": row["method"],
                    "key": row["key"],
                    "category": row["category"],
                    "earliest_required": _bool_text(
                        row["earliest_required"]
                    ),
                    "answer": row["answer"],
                    "format_ok": _bool_text(row["format_ok"]),
                    "legal_feasible": _bool_text(row["legal_feasible"]),
                    "strict_target_match": _bool_text(
                        row["strict_target_match"]
                    ),
                    "reason": row["reason"],
                    "spec_exact_match": (
                        ""
                        if row.get("spec_exact_match") is None
                        else _bool_text(row["spec_exact_match"])
                    ),
                    "repair_used": (
                        ""
                        if row.get("repair_used") is None
                        else _bool_text(row["repair_used"])
                    ),
                    "certificate": row.get("certificate") or "",
                }
            )
    report_text = render_report(ordered_rows, cases, records)
    with report.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(report_text)


def offline_evaluate(
    cases_path=None,
    cache_path=None,
    scores_path=None,
    report_path=None,
):
    cases = load_cases(cases_path)
    records = load_cache(cache_path)
    if not records:
        raise FileNotFoundError(
            f"cache file not found or empty: {cache_path or CACHE_PATH}"
        )
    rows = evaluate_all(cases, records)
    write_outputs(
        rows,
        cases,
        records,
        scores_path=scores_path,
        report_path=report_path,
    )
    return rows, summarize(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=str(CASES_PATH))
    parser.add_argument("--cache", default=str(CACHE_PATH))
    parser.add_argument("--scores", default=str(SCORES_PATH))
    parser.add_argument("--report", default=str(REPORT_PATH))
    args = parser.parse_args(argv)
    _rows, summary = offline_evaluate(
        args.cases, args.cache, args.scores, args.report
    )
    print(
        "nl_calendar: "
        f"template {summary['template_regex_only']['strict_target_match']}/"
        f"{summary['template_regex_only']['n']}; "
        f"direct {summary['llm_direct']['strict_target_match']}/"
        f"{summary['llm_direct']['n']}; "
        f"retry {summary['llm_generic_retry']['strict_target_match']}/"
        f"{summary['llm_generic_retry']['n']} "
        f"({summary['llm_generic_retry']['legal_feasible']} legal); "
        f"neuro {summary['neuro_symbolic_harness']['strict_target_match']}/"
        f"{summary['neuro_symbolic_harness']['n']} "
        f"(spec {summary['neuro_symbolic_harness']['spec_exact_match']}/"
        f"{summary['neuro_symbolic_harness']['n']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
