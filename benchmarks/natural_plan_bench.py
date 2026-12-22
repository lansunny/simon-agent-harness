"""Offline Natural Plan calendar benchmark + evidence-certificate probe.

No live API calls, no timestamps, pure standard library.  Reads only the
shipped benchmark data and local JSONL inference caches.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from math import comb
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.verify.certificate import select_prior, select_scene_cover
from simon_harness.verify.neuro_symbolic import verify
from simon_harness.verify.template_adapter import (
    format_slot as template_format_slot,
    parse_template,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DEFAULT_OUT = RESULTS / "natural_plan_summary.json"

QUESTIONS_PATH = DATA / "questions.jsonl"
ANSWERS_PATH = DATA / "answers.jsonl"
CALENDAR_DEEPSEEK = DATA / "caches" / "calendar_deepseek.jsonl"
CALENDAR_GENERIC = DATA / "caches" / "calendar_generic.jsonl"
CALENDAR_CONFLICT = DATA / "caches" / "calendar_conflict.jsonl"

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
DRE = "|".join(DAYS)
TRE = r"(?:[01]?\d|2[0-3]):(?:00|30)"
RX = re.compile(rf"({DRE}) during|({TRE}) to ({TRE})")
ALL_ORDERS = ("first", "spaced", "prior", "cover", "raw_cover")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_map(path: Path) -> dict[str, dict]:
    return {row["key"]: row for row in _read_jsonl(path) if "key" in row}


def _load_questions(path: Path = QUESTIONS_PATH) -> dict[str, dict]:
    return _load_map(path)


def _load_official_compute_solve_rate():
    path = DATA / "evaluate_calendar_scheduling.py"
    try:
        spec = importlib.util.spec_from_file_location(
            "_simon_official_calendar_eval", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.compute_solve_rate
    except Exception:
        # Pure-stdlib fallback: drop absl imports/flags and exec only the
        # scoring helpers from the official evaluator file.
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "absl":
                continue
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name)
                and target.id.startswith("_DATA_PATH")
                for target in node.targets
            ):
                continue
            if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
                nodes.append(node)
        namespace: dict = {}
        code = compile(
            ast.Module(body=nodes, type_ignores=[]), str(path), "exec"
        )
        exec(code, namespace)
        return namespace["compute_solve_rate"]


def _canonical_answer_metrics(answer: str, gold: str, compute_solve_rate) -> int:
    return int(compute_solve_rate([answer], [gold]))


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


def _paired_p_value(scores_a: dict, scores_b: dict) -> dict:
    keys = sorted(scores_a)
    gain = sum(1 for k in keys if scores_a[k] < scores_b[k])
    loss = sum(1 for k in keys if scores_a[k] > scores_b[k])
    return {
        "gain": gain,
        "loss": loss,
        "p_value": _mcnemar_exact_p(gain, loss),
    }


# ----------------------------------------------------------------------
# Part 1: 100-question template comparison
# ----------------------------------------------------------------------
def predict_template_rows():
    questions = _load_questions()
    first = _load_map(CALENDAR_DEEPSEEK)
    generic = _load_map(CALENDAR_GENERIC)
    conflict = _load_map(CALENDAR_CONFLICT)
    parsed = {
        key: parse_template(row["prompt"])
        for key, row in questions.items()
    }
    failures = {
        key
        for key in first
        if key in parsed and parsed[key].issue(first[key]["answer"])
    }
    rows = []
    for key, tool in parsed.items():
        baseline = next(tool.candidates(), "")
        rows.append(
            {
                "key": key,
                "method": "solver_all",
                "value": baseline,
                "source": "solver",
                "issue": "",
            }
        )
        if key not in first:
            continue
        initial = first[key]["answer"]
        reason = tool.issue(initial)
        for name, retry in (
            ("raw", {}),
            ("generic", generic),
            ("conflict", conflict),
        ):
            candidate = retry[key]["answer"] if key in retry else initial
            rows.append(
                {
                    "key": key,
                    "method": name,
                    "value": candidate,
                    "source": "retry" if key in retry else "initial",
                    "issue": tool.issue(candidate),
                }
            )
        for name, retry in (
            ("verify_repair", None),
            (
                "full",
                lambda old, why, _key=key: conflict.get(
                    _key, {"answer": old}
                )["answer"],
            ),
        ):
            decision = verify(tool, initial, retry)
            rows.append(
                {
                    "key": key,
                    "method": name,
                    "value": decision.value,
                    "source": decision.source,
                    "issue": reason,
                }
            )
        rows.append(
            {
                "key": key,
                "method": "solver_sample",
                "value": baseline,
                "source": "solver",
                "issue": "",
            }
        )
    return rows, questions, first, generic, conflict, failures


def _usage_totals(rows: list[dict]):
    prompt_tokens = 0
    completion_tokens = 0
    for row in rows:
        usage = row.get("usage") or {}
        try:
            prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens += int(
                usage.get("completion_tokens", 0) or 0
            )
        except (TypeError, ValueError):
            pass
    return prompt_tokens, completion_tokens


def run_template_comparison() -> dict:
    questions = _load_questions()
    gold = _load_map(ANSWERS_PATH)
    first = _load_map(CALENDAR_DEEPSEEK)
    generic = _load_map(CALENDAR_GENERIC)
    conflict = _load_map(CALENDAR_CONFLICT)
    compute_solve_rate = _load_official_compute_solve_rate()
    parsed = {
        key: parse_template(row["prompt"])
        for key, row in questions.items()
    }
    failures = {
        key
        for key in first
        if key in parsed and parsed[key].issue(first[key]["answer"])
    }

    predictions = defaultdict(dict)
    sources = defaultdict(lambda: defaultdict(str))
    for key, tool in parsed.items():
        baseline = next(tool.candidates(), "")
        predictions["solver_all"][key] = baseline
        sources["solver_all"][key] = "solver"
        if key not in first:
            continue
        initial = first[key]["answer"]
        for name, retry in (
            ("raw", {}),
            ("generic", generic),
            ("conflict", conflict),
        ):
            candidate = retry[key]["answer"] if key in retry else initial
            predictions[name][key] = candidate
            sources[name][key] = "retry" if key in retry else "initial"
        for name, retry in (
            ("verify_repair", None),
            (
                "full",
                lambda old, why, _key=key: conflict.get(
                    _key, {"answer": old}
                )["answer"],
            ),
        ):
            decision = verify(tool, initial, retry)
            predictions[name][key] = decision.value
            sources[name][key] = decision.source
        predictions["solver_sample"][key] = baseline
        sources["solver_sample"][key] = "solver"

    method_names = (
        "raw",
        "generic",
        "conflict",
        "verify_repair",
        "full",
        "solver_sample",
        "solver_all",
    )
    methods = {}
    scores = {}
    for name in method_names:
        keys = (
            list(questions)
            if name == "solver_all"
            else list(first)
        )
        key_rows = []
        for key in keys:
            answer = predictions[name].get(key, "")
            target = gold[key]["gold"]
            correct = _canonical_answer_metrics(
                answer, target, compute_solve_rate
            )
            key_rows.append(
                {
                    "key": key,
                    "correct": correct,
                    "days": gold[key].get("days", "1"),
                }
            )
        scores[name] = {row["key"]: row["correct"] for row in key_rows}
        if name.startswith("solver"):
            calls = []
        elif name == "generic":
            calls = list(first.values()) + list(generic.values())
        elif name in ("conflict", "full"):
            calls = list(first.values()) + list(conflict.values())
        else:
            calls = list(first.values())
        prompt_tokens, completion_tokens = _usage_totals(calls)
        single = [r for r in key_rows if r["days"] == "1"]
        multi = [r for r in key_rows if r["days"] != "1"]
        methods[name] = {
            "n": len(key_rows),
            "correct": sum(r["correct"] for r in key_rows),
            "hit_rate": sum(r["correct"] for r in key_rows) / len(key_rows),
            "single_day_correct": sum(r["correct"] for r in single),
            "single_day_n": len(single),
            "multi_day_correct": sum(r["correct"] for r in multi),
            "multi_day_n": len(multi),
            "api_responses": len(calls),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "solver_generated": sum(
                1
                for key in keys
                if sources[name].get(key) == "solver"
            ),
        }

    comparisons = {
        "raw_vs_conflict": _paired_p_value(
            scores["raw"], scores["conflict"]
        ),
        "generic_vs_conflict": _paired_p_value(
            scores["generic"], scores["conflict"]
        ),
        "raw_vs_verify_repair": _paired_p_value(
            scores["raw"], scores["verify_repair"]
        ),
        "solver_sample_vs_verify_repair": _paired_p_value(
            scores["solver_sample"], scores["verify_repair"]
        ),
    }
    # Required verified counts.
    expected = {
        "raw": 58,
        "generic": 71,
        "conflict": 73,
        "verify_repair": 96,
        "full": 95,
        "solver_sample": 97,
        "solver_all": 934,
    }
    actual = {name: methods[name]["correct"] for name in method_names}
    if actual != expected:
        raise AssertionError(
            f"template benchmark mismatch: {actual} != {expected}"
        )
    return {
        "n_sampled": len(first),
        "n_all": len(questions),
        "failures_initial": len(failures),
        "methods": methods,
        "mcnemar": comparisons,
    }


# ----------------------------------------------------------------------
# Part 2: partial-observability evidence-certificate probe
# ----------------------------------------------------------------------
def _digest(value) -> int:
    return int.from_bytes(
        hashlib.sha256(str(value).encode()).digest()[:8], "big"
    )


def _half(t: str) -> int:
    h, m = map(int, t.split(":"))
    assert m in (0, 30)
    return 2 * (h - 9) + m // 30


def _blk(day: str, a: int, b: int) -> int:
    return ((1 << (b - a)) - 1) << (DAYS.index(day) * 16 + a)


def _probe_rows():
    rows = []
    for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        prompt = q["prompt"]
        cal = parse_template(prompt)
        body = (
            prompt.rsplit("Here are the existing schedules", 1)[1]
            .split("Find a time", 1)[0]
            .split("\n\n", 1)[0]
        )
        people = [
            line.strip() for line in body.splitlines()[1:] if line.strip()
        ]
        marks = []
        for person in people:
            mask = 0
            day = None
            for match in RX.finditer(person):
                if match[1]:
                    day = match[1]
                    continue
                a, b = _half(match[2]), _half(match[3])
                assert 0 <= a < b <= 16 and day in cal.days
                mask |= _blk(day, a, b)
            if not mask:
                assert re.search(
                    "wide open|no meetings|free the entire", person
                )
            marks.append(mask)
        excl = 0
        for day, left, right in cal.restrictions:
            if left < right:
                excl |= _blk(
                    day,
                    (left - 540) // 30,
                    (right - 540) // 30,
                )
        w = cal.duration // 30
        slots = tuple(
            DAYS.index(day) * 16 + j
            for day in cal.days
            for j in range(17 - w)
        )
        mask0 = (1 << w) - 1
        public = [s for s in slots if not excl & (mask0 << s)]
        if len(public) != len(set(public)):
            raise RuntimeError("duplicate candidate")
        full = [
            s
            for s in public
            if not any(mask0 << s & p for p in marks)
        ]
        assert [
            template_format_slot(
                DAYS[s // 16], 540 + 30 * (s % 16), 30 * w
            )
            for s in full
        ] == list(cal.candidates())
        assert full, "template promises existence: " + q["key"]
        signature = (
            cal.days,
            w,
            cal.earliest,
            excl,
            tuple(sorted(marks)),
        )
        fp = _digest(signature)
        hid = _digest(("choose-person", q["key"])) % len(marks)
        seen = excl
        for i, p in enumerate(marks):
            if i != hid:
                seen |= p
        candidates = tuple(
            s for s in public if not (mask0 << s) & seen
        )
        rows.append(
            {
                "key": q["key"],
                "fp": fp,
                "train": fp % 10 < 5,
                "people": len(people),
                "days": cal.days,
                "w": w,
                "req": cal.earliest,
                "marks": marks,
                "hid": hid,
                "C": candidates,
                "truth": tuple(full),
            }
        )
    return rows


@dataclass(frozen=True)
class Observable:
    C: tuple
    w: int
    req: bool
    people: int
    days: tuple


def choose_order_probe(ob: Observable, banks) -> dict[str, tuple]:
    C = ob.C
    w = ob.w
    if not C:
        return {p: () for p in ALL_ORDERS}
    group = banks.get((ob.days, w, ob.people), ())
    if len(group) < 24:
        group = banks.get((ob.days, w, None), ())
    if not group:
        group = banks.get((ob.days, None, None), ())
    bits = [(1 << w) - 1 << s for s in C]
    free = [0] * len(C)
    for si, p in enumerate(group):
        for i, b in enumerate(bits):
            if not b & p:
                free[i] |= 1 << si
    m = [x.bit_count() for x in free]
    rates = {C[i]: m[i] for i in range(len(C))}
    remaining = list(C)
    prior_order = []
    while remaining:
        chosen = select_prior(remaining, rates)
        prior_order.append(chosen)
        remaining.remove(chosen)
    free_map = {C[i]: free[i] for i in range(len(C))}
    remaining = list(C)
    covered = 0
    cov = []
    while remaining:
        chosen = select_scene_cover(remaining, free_map, covered)
        cov.append(chosen)
        remaining.remove(chosen)
        covered |= free_map[chosen]
    spaced = [C[0]]
    left = set(C[1:])
    while left:
        s = max(left, key=lambda j: (min(abs(j - k) for k in spaced), -j))
        left.remove(s)
        spaced.append(s)
    ret = {
        "first": C,
        "spaced": tuple(spaced),
        "prior": tuple(prior_order),
        "cover": tuple(cov),
        "raw_cover": tuple(cov),
    }
    if ob.req:
        for method in ("spaced", "prior", "cover"):
            ret[method] = C
    return ret


def certifies_probe(C, w, yes, no, earliest) -> bool:
    if not yes:
        return False
    if not earliest:
        return True
    m0 = (1 << w) - 1
    known = 0
    for s in yes:
        known |= m0 << s
    neg = [m0 << s for s in no]
    first = min(yes)
    for s in C:
        if s >= first:
            break
        hypot = known | (m0 << s)
        if not any(b & hypot == b for b in neg):
            return False
    return True


def _selftest_probe() -> int:
    audited = 0
    from itertools import product

    for n, w in product((2, 3, 4), (1, 2)):
        if w > n:
            continue
        C = tuple(range(n - w + 1))
        m0 = (1 << w) - 1
        worlds = []
        for busy in range(1 << n):
            worlds.append({s for s in C if not (m0 << s) & busy})
        for patt in product((-1, 0, 1), repeat=len(C)):
            yes = {s for s, v in zip(C, patt) if v == 1}
            no = {s for s, v in zip(C, patt) if v == 0}
            compatible = [
                f for f in worlds if yes <= f and not (f & no)
            ]
            if not compatible:
                continue
            brute = bool(yes) and all(
                min(f) == min(yes) for f in compatible
            )
            assert certifies_probe(C, w, yes, no, True) == brute, (
                w,
                C,
                yes,
                no,
            )
            audited += 1
    return audited


def _run_probe_audits():
    rows = _probe_rows()
    banks = defaultdict(list)
    for x in rows:
        if x["train"]:
            for k in (
                (x["days"], x["w"], x["people"]),
                (x["days"], x["w"], None),
                (x["days"], None, None),
            ):
                banks[k].extend(x["marks"])
    audits = []
    for x in rows:
        if x["train"]:
            continue
        C = x["C"]
        truth = set(x["truth"])
        ob = Observable(C, x["w"], x["req"], x["people"], x["days"])
        orders = choose_order_probe(ob, banks)
        assert all(
            set(seq) == set(C) and len(seq) == len(C)
            for seq in orders.values()
        )
        audit = {
            "key": x["key"],
            "fp": str(x["fp"]),
            "w": x["w"],
            "req": x["req"],
            "cand": len(C),
            "valid": len(truth),
            "pol": {},
        }
        for name, seq in orders.items():
            seen = set()
            legal = None
            cert = None
            exact = None
            for j, s in enumerate(seq, 1):
                seen.add(s)
                if s in truth and legal is None:
                    legal = j
                    exact = not ob.req or s == min(truth)
                valid_seen = seen & truth
                if certifies_probe(
                    C,
                    ob.w,
                    valid_seen,
                    seen - truth,
                    ob.req,
                ):
                    cert = j
                    break
            assert cert is not None
            audit["pol"][name] = {
                "legal": legal,
                "cert": cert,
                "first_feasible_is_required": exact,
            }
        audits.append(audit)
    return rows, audits


def _paired_probe(data, a, b, cap=3):
    grouped = defaultdict(list)
    for row in data:
        grouped[row["fp"]].append(
            int(row["pol"][a]["cert"] <= cap)
            - int(row["pol"][b]["cert"] <= cap)
        )
    vals = [(sum(v), len(v)) for v in grouped.values()]
    if not vals:
        return None
    rng = random.Random(92315)
    sims = []
    for _ in range(4000):
        choices = rng.choices(vals, k=len(vals))
        sims.append(
            100.0
            * sum(s for s, n in choices)
            / sum(n for s, n in choices)
        )
    sims.sort()
    gain = sum(
        r["pol"][a]["cert"] <= cap < r["pol"][b]["cert"]
        for r in data
    )
    loss = sum(
        r["pol"][b]["cert"] <= cap < r["pol"][a]["cert"]
        for r in data
    )
    return {
        "gain": gain,
        "loss": loss,
        "pp": round(100 * (gain - loss) / len(data), 2),
        "ci95_pp": [round(sims[99], 2), round(sims[3899], 2)],
    }


def _describe_probe(data):
    return {
        "n": len(data),
        "sources": len({r["fp"] for r in data}),
        "by_method": {
            name: {
                "verified_hits": {
                    str(cap): sum(
                        r["pol"][name]["cert"] <= cap for r in data
                    )
                    for cap in (1, 2, 3, 5)
                },
                "legal_hits3": sum(
                    r["pol"][name]["legal"] is not None
                    and r["pol"][name]["legal"] <= 3
                    for r in data
                ),
                "first_legal_wrong_objective": sum(
                    not r["pol"][name]["first_feasible_is_required"]
                    for r in data
                ),
                "total_probes_to_cert": sum(
                    r["pol"][name]["cert"] for r in data
                ),
            }
            for name in ALL_ORDERS
        },
        "cover_vs_first": _paired_probe(data, "cover", "first"),
        "cover_vs_prior": _paired_probe(data, "cover", "prior"),
    }


def run_partial_observability_probe() -> dict:
    rows, audits = _run_probe_audits()
    groups = {
        "all": _describe_probe(audits),
        "any_slot": _describe_probe(
            [r for r in audits if not r["req"]]
        ),
        "earliest": _describe_probe(
            [r for r in audits if r["req"]]
        ),
        "any_with_options": _describe_probe(
            [r for r in audits if not r["req"] and r["cand"] > 1]
        ),
        "any_width2": _describe_probe(
            [r for r in audits if not r["req"] and r["w"] == 2]
        ),
    }
    summary = {
        "all_public": len(rows),
        "train_n": sum(1 for r in rows if r["train"]),
        "test_n": len(audits),
        "train_sources": len({r["fp"] for r in rows if r["train"]}),
        "test_sources": len({r["fp"] for r in audits}),
        "tiny_world_cases_checked": _selftest_probe(),
        "groups": groups,
        "earliest_ablation": {
            "n": groups["earliest"]["n"],
            "raw_cover_legal_hits3": groups["earliest"]["by_method"][
                "raw_cover"
            ]["legal_hits3"],
            "raw_cover_verified_earliest3": groups["earliest"][
                "by_method"
            ]["raw_cover"]["verified_hits"]["3"],
            "first_verified_earliest3": groups["earliest"]["by_method"][
                "first"
            ]["verified_hits"]["3"],
        },
    }
    # Required verified invariants.
    if not (
        summary["all_public"] == 1000
        and summary["train_n"] == 507
        and summary["test_n"] == 493
        and groups["all"]["by_method"]["first"]["verified_hits"]["3"]
        == 410
        and groups["all"]["by_method"]["prior"]["verified_hits"]["3"]
        == 419
        and groups["all"]["by_method"]["cover"]["verified_hits"]["3"]
        == 424
        and groups["earliest"]["n"] == 96
        and groups["earliest"]["by_method"]["raw_cover"]["legal_hits3"]
        == 84
        and groups["earliest"]["by_method"]["raw_cover"]["verified_hits"][
            "3"
        ]
        == 24
        and groups["earliest"]["by_method"]["first"]["verified_hits"]["3"]
        == 78
    ):
        raise AssertionError("partial-observability probe invariants failed")
    return summary


def build_summary() -> dict:
    template = run_template_comparison()
    probe = run_partial_observability_probe()
    methods = template["methods"]
    template_block = dict(methods)
    template_block["n"] = 100
    template_block["n_all"] = 1000
    template_block["methods"] = methods
    template_block["mcnemar"] = template["mcnemar"]
    template_block["failures_initial"] = template["failures_initial"]
    notes = [
        "All scoring is offline against shipped public questions and local JSONL caches.",
        "Natural Plan template comparison uses the official compute_solve_rate metric.",
        "Partial-observability probe hides one calendar per question and splits 507 prior / 493 evaluation questions by schedule fingerprint.",
        "No live model calls, network access, or timestamps are used.",
    ]
    return {
        "meta": {
            "module": "natural_plan_bench",
            "notes": notes,
        },
        "notes": notes,
        "template_100": template_block,
        "partial_observability": probe,
        "probe": probe,
    }


def run_natural_plan_bench() -> dict:
    return build_summary()


def run_natural_plan() -> dict:
    return build_summary()


def run_benchmark() -> dict:
    return build_summary()


def write_summary(out_path, summary: dict | None = None) -> dict:
    if summary is None:
        summary = build_summary()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output JSON summary path.",
    )
    args = parser.parse_args(argv)
    summary = build_summary()
    write_summary(args.out, summary)
    template = summary["template_100"]
    probe = summary["partial_observability"]
    print(
        "natural_plan: "
        f"raw {template['raw']['correct']}/100; "
        f"verify_repair {template['verify_repair']['correct']}/100; "
        f"solver_all {template['solver_all']['correct']}/1000; "
        f"probe eval {probe['test_n']} "
        f"(first {probe['groups']['all']['by_method']['first']['verified_hits']['3']}, "
        f"prior {probe['groups']['all']['by_method']['prior']['verified_hits']['3']}, "
        f"cover {probe['groups']['all']['by_method']['cover']['verified_hits']['3']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
