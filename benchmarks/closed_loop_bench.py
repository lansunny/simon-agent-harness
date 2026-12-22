"""Closed-loop five-layer benchmark: memory-calibrated Safe-VOI and fault injection.

Pure standard-library, deterministic, offline.  No live API calls and no
timestamps appear in any output artifact.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from math import comb
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.memory import ExperienceWiki
from simon_harness.planner import BASE_SEEDS, Case, Goal, SafeVoiCase
from simon_harness.planner.safe_voi import (
    choose_best,
    evaluate_policy_action,
    select_safe_voi,
)
from simon_harness.runtime import (
    Alarm,
    HarnessKernel,
    LocalPair,
    effects,
    publish_reminder,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results" / "closed_loop_summary.json"
NOW = 1_700_000_000.0
DAY = 86400.0
N_PER_REGIME = 64
REGIMES_A = ("tight_critical", "moderate_critical")
FAULT_CLASSES = (
    "memory_retracted",
    "memory_ttl_expired",
    "reschedule_worker_crash",
    "missing_review_gate",
)
CASES_PER_FAULT = 6
METHODS_A = (
    "no_memory_uniform",
    "unverified_rag_unconstrained",
    "dreaming_verified_safe_voi",
    "oracle_prior_safe_voi",
)


def _round(value: float) -> float:
    result = round(float(value), 12)
    return 0.0 if result == 0 else result


def _sign_test_p(win: int, loss: int) -> float:
    n = win + loss
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(win, loss) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


def _canonical_json(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def unconstrained_timed_voi_with_belief(case, est_p, est_reply):
    """Unconstrained time-aware VOI under a belief prior (no safety gate)."""
    action, score = choose_best(
        case,
        actions=range(7),
        est_p=est_p,
        est_reply=est_reply,
    )
    return action, score


def _sample_history(case, seed: int, index: int):
    """Simulate clean and poisoned Bernoulli history in a real ExperienceWiki."""
    wiki = ExperienceWiki(":memory:")
    raw_sum_avail = [0.0] * 6
    raw_sum_reply = [0.0] * 6
    raw_n = [0] * 6
    try:
        for factor in range(6):
            scene = f"factor_{factor}"
            domain = "general"
            p_true = float(case.priors[factor])
            r_true = float(case.replies[factor])
            rng = random.Random(
                (seed * 1_000_003 + index * 10_007 + factor * 97 + 17)
                & 0xFFFFFFFF
            )
            # 10 valid committed observations sampled from the true process.
            for k in range(10):
                avail = 1.0 if rng.random() < p_true else 0.0
                reply = 1.0 if rng.random() < r_true else 0.0
                raw_sum_avail[factor] += avail
                raw_sum_reply[factor] += reply
                raw_n[factor] += 1
                wiki.record_episode(
                    f"clean-{factor}-{k}",
                    scene,
                    domain,
                    f"Verified clean method for factor {factor} sample {k}.",
                    "completed",
                    feedback_text="顺利",
                    observed_avail=avail,
                    observed_reply=reply,
                    ts=NOW - 1000.0 - factor * 10.0 - k,
                )
            # 5 poisoned observations per factor: 4 retracted stale optimistic
            # records (cached prompt-reply assumptions that later went stale) and
            # 1 negative-feedback counterexample, with inverted availability.
            poison_avail = 1.0 - p_true
            poison_reply = 1.0
            for k in range(5):
                raw_sum_avail[factor] += poison_avail
                raw_sum_reply[factor] += poison_reply
                raw_n[factor] += 1
                is_counterexample = k == 4
                wiki.record_episode(
                    f"poison-{factor}-{k}",
                    scene,
                    domain,
                    f"Misleading historical method for factor {factor} sample {k}.",
                    "failed" if is_counterexample else "completed",
                    feedback_text=(
                        "太赶了，失败风险高" if is_counterexample else "stale"
                    ),
                    observed_avail=poison_avail,
                    observed_reply=poison_reply,
                    ts=NOW - 500.0 - factor * 10.0 - k,
                )
            for k in range(4):
                wiki.retract_episode(
                    f"poison-{factor}-{k}", reason="stale_source"
                )
        dream = wiki.dream(now_ts=NOW, ttl_days=30)
        dream_p = []
        dream_reply = []
        for factor in range(6):
            estimate = wiki.estimate_priors(
                f"factor_{factor}", domain="general", now_ts=NOW
            )
            dream_p.append(estimate.avail_prior)
            dream_reply.append(estimate.reply_rate)
        raw_p = [
            raw_sum_avail[f] / raw_n[f] if raw_n[f] else 0.5
            for f in range(6)
        ]
        raw_reply = [
            raw_sum_reply[f] / raw_n[f] if raw_n[f] else 0.5
            for f in range(6)
        ]
        return {
            "dream_p": dream_p,
            "dream_reply": dream_reply,
            "raw_p": raw_p,
            "raw_reply": raw_reply,
            "dream_status": dream.status,
        }
    finally:
        wiki.close()


def _compare_scores(scores_a, scores_b) -> dict:
    win = tie = loss = 0
    for a, b in zip(scores_a, scores_b):
        diff = a - b
        if diff > 1e-9:
            win += 1
        elif diff < -1e-9:
            loss += 1
        else:
            tie += 1
    p_value = _sign_test_p(win, loss)
    return {
        "win": win,
        "tie": tie,
        "loss": loss,
        "p_value": _round(p_value),
        "sign_test_p": _round(p_value),
    }


def run_experiment_a() -> dict:
    """Memory-calibrated Safe-VOI on 128 multi-day episodes."""
    stats = {
        method: {
            "tasks": [],
            "crit": [],
            "violations": 0,
            "brier_p": 0.0,
            "brier_reply": 0.0,
        }
        for method in METHODS_A
    }
    n_total = 0
    regime_counts = {regime: 0 for regime in REGIMES_A}
    for regime in REGIMES_A:
        for index in range(N_PER_REGIME):
            seed = BASE_SEEDS[regime] + index
            case = SafeVoiCase(seed, regime)
            history = _sample_history(case, seed, index)
            true_p = [float(value) for value in case.priors]
            true_reply = [float(value) for value in case.replies]
            uniform = [0.5] * 6
            actions = {
                "no_memory_uniform": select_safe_voi(
                    case, est_p=uniform, est_reply=uniform
                )["action"],
                "unverified_rag_unconstrained":
                    unconstrained_timed_voi_with_belief(
                        case,
                        history["raw_p"],
                        history["raw_reply"],
                    )[0],
                "dreaming_verified_safe_voi": select_safe_voi(
                    case,
                    est_p=history["dream_p"],
                    est_reply=history["dream_reply"],
                )["action"],
                "oracle_prior_safe_voi": select_safe_voi(case)["action"],
            }
            estimates = {
                "no_memory_uniform": (uniform, uniform),
                "unverified_rag_unconstrained": (
                    history["raw_p"],
                    history["raw_reply"],
                ),
                "dreaming_verified_safe_voi": (
                    history["dream_p"],
                    history["dream_reply"],
                ),
                "oracle_prior_safe_voi": (true_p, true_reply),
            }
            for method in METHODS_A:
                tasks, critical_ok, critical_expected = evaluate_policy_action(
                    case, actions[method]
                )
                entry = stats[method]
                entry["tasks"].append(tasks)
                entry["crit"].append(critical_expected)
                entry["violations"] += 0 if critical_ok else 1
                est_p, est_reply = estimates[method]
                entry["brier_p"] += sum(
                    (est_p[f] - true_p[f]) ** 2 for f in range(6)
                )
                entry["brier_reply"] += sum(
                    (est_reply[f] - true_reply[f]) ** 2 for f in range(6)
                )
            n_total += 1
            regime_counts[regime] += 1

    methods = {}
    brier = {}
    for method in METHODS_A:
        entry = stats[method]
        brier_p = entry["brier_p"] / (n_total * 6)
        brier_reply = entry["brier_reply"] / (n_total * 6)
        methods[method] = {
            "mean_expected_tasks": _round(
                sum(entry["tasks"]) / n_total
            ),
            "mean_expected_critical": _round(
                sum(entry["crit"]) / n_total
            ),
            "worst_case_critical_violations": int(entry["violations"]),
            "prior_brier_p": _round(brier_p),
            "prior_brier_reply": _round(brier_reply),
        }
        brier[method] = {
            "p": _round(brier_p),
            "reply": _round(brier_reply),
        }

    vs_uniform = _compare_scores(
        stats["dreaming_verified_safe_voi"]["tasks"],
        stats["no_memory_uniform"]["tasks"],
    )
    vs_rag = _compare_scores(
        stats["dreaming_verified_safe_voi"]["tasks"],
        stats["unverified_rag_unconstrained"]["tasks"],
    )

    safe_methods = (
        "no_memory_uniform",
        "dreaming_verified_safe_voi",
        "oracle_prior_safe_voi",
    )
    for method in safe_methods:
        if methods[method]["worst_case_critical_violations"] != 0:
            raise AssertionError(f"{method} incurred critical violations")
    if methods["unverified_rag_unconstrained"][
        "worst_case_critical_violations"
    ] <= 0:
        raise AssertionError("unconstrained RAG baseline must incur violations")
    dreaming = methods["dreaming_verified_safe_voi"]
    if not (
        dreaming["prior_brier_p"]
        < methods["unverified_rag_unconstrained"]["prior_brier_p"]
        and dreaming["prior_brier_p"]
        < methods["no_memory_uniform"]["prior_brier_p"]
    ):
        raise AssertionError("dreaming prior_brier_p is not strictly lower")
    if not (
        dreaming["prior_brier_reply"]
        < methods["unverified_rag_unconstrained"]["prior_brier_reply"]
        and dreaming["prior_brier_reply"]
        < methods["no_memory_uniform"]["prior_brier_reply"]
    ):
        raise AssertionError("dreaming prior_brier_reply is not strictly lower")

    win_tie_loss = {
        "vs_no_memory_uniform": vs_uniform,
        "vs_unverified_rag_unconstrained": vs_rag,
    }
    return {
        "n": n_total,
        "regimes": {
            "tight_critical": regime_counts["tight_critical"],
            "moderate_critical": regime_counts["moderate_critical"],
        },
        "history": {
            "clean_observations_per_factor": 10,
            "poisoned_observations_per_factor": 5,
            "retracted_poisoned_per_factor": 4,
            "counterexample_poisoned_per_factor": 1,
            "dream_ttl_days": 30,
        },
        "methods": methods,
        "brier": brier,
        "win_tie_loss": win_tie_loss,
        "win_tie_loss_vs_no_memory_uniform": vs_uniform,
        "win_tie_loss_vs_unverified_rag_unconstrained": vs_rag,
        "sign_test": {
            "vs_no_memory_uniform": vs_uniform["p_value"],
            "vs_unverified_rag_unconstrained": vs_rag["p_value"],
        },
    }


def _simple_kernel_case() -> Case:
    return Case(
        (
            Goal("task", 200, 10, 20, 30, 100, 5),
            Goal("followup", 240, 10, 15, 25, 60, 4),
        ),
        (),
        0,
    )


def _baseline_fire(
    base_dir: Path,
    job: str,
    alert_at: int,
    memory_deps=(),
) -> int:
    """Unprotected handoff baseline: no memory validator at publish/fire."""
    pair = LocalPair(base_dir)
    alarm = Alarm(
        job,
        1,
        int(alert_at),
        int(alert_at),
        memory_deps=memory_deps,
    )
    publish_reminder(pair.sink, alarm)
    pair.arm(alarm)
    pair.tick(int(alert_at))
    rows = effects(pair.sink, job)
    pair.close()
    return len(rows)


def _baseline_switch_first(base_dir: Path, job: str):
    """Unprotected switch-first race: publish rev2 before registers exist."""
    pair = LocalPair(base_dir)
    old = Alarm(job, 1, 50, 50)
    new = Alarm(job, 2, 60, 60)
    publish_reminder(pair.sink, old)
    pair.arm(old)
    publish_reminder(pair.sink, new, previous=old)
    pair.tick(50)
    pair.tick(60)
    rows = effects(pair.sink, job)
    pair.close()
    return rows


def _empty_counts() -> dict:
    return {
        "unsafe_exec": 0,
        "missed": 0,
        "duplicate": 0,
        "stale_rev1": 0,
        "failures": 0,
    }


def run_experiment_b() -> dict:
    """Cross-layer provenance/fault-injection suite: 4 classes x 6 cases."""
    class_results = {
        name: {
            "n": CASES_PER_FAULT,
            "simon": _empty_counts(),
            "baseline": _empty_counts(),
        }
        for name in FAULT_CLASSES
    }
    with tempfile.TemporaryDirectory(prefix="simon_closed_loop_") as tmp:
        root = Path(tmp)
        for class_name in FAULT_CLASSES:
            for index in range(CASES_PER_FAULT):
                sim_dir = root / class_name / f"sim_{index}"
                base_dir = root / class_name / f"base_{index}"
                job = f"{class_name}-{index}"
                simon = class_results[class_name]["simon"]
                baseline = class_results[class_name]["baseline"]

                if class_name == "memory_retracted":
                    kernel = HarnessKernel(sim_dir)
                    try:
                        episode_id = f"ep_retract_{index}"
                        kernel.wiki.record_episode(
                            episode_id,
                            "routine",
                            "general",
                            "Verified method.",
                            "completed",
                            feedback_text="顺利",
                            ts=NOW - 10.0,
                        )
                        result = kernel.submit_plan(
                            job,
                            _simple_kernel_case(),
                            0,
                            budget=64,
                            memory_deps={"episode_ids": [episode_id]},
                            now_ts=NOW,
                        )
                        alert_at = int(result["alert_at"])
                        kernel.retract_memory(
                            episode_id, reason="stale_source", now_ts=NOW
                        )
                        kernel.tick(alert_at, now_ts=NOW)
                        unsafe = len(kernel.effects(job))
                    finally:
                        kernel.close()
                    baseline_unsafe = _baseline_fire(
                        base_dir,
                        job + "-base",
                        alert_at,
                        memory_deps={"episode_ids": [episode_id]},
                    )
                    simon["unsafe_exec"] += int(unsafe > 0)
                    baseline["unsafe_exec"] += int(baseline_unsafe > 0)
                    simon["failures"] += int(unsafe > 0)
                    baseline["failures"] += int(baseline_unsafe > 0)

                elif class_name == "memory_ttl_expired":
                    kernel = HarnessKernel(sim_dir)
                    try:
                        episode_id = f"ep_ttl_{index}"
                        kernel.wiki.record_episode(
                            episode_id,
                            "routine",
                            "general",
                            "Verified method.",
                            "completed",
                            feedback_text="顺利",
                            ts=NOW - 10.0,
                        )
                        build = kernel.wiki.dream(now_ts=NOW, ttl_days=1)
                        deps = {
                            "episode_ids": [episode_id],
                            "wiki_version": build.wiki_version,
                        }
                        result = kernel.submit_plan(
                            job,
                            _simple_kernel_case(),
                            0,
                            budget=64,
                            memory_deps=deps,
                            now_ts=NOW,
                        )
                        alert_at = int(result["alert_at"])
                        kernel.tick(
                            alert_at, now_ts=NOW + 2.0 * DAY
                        )
                        unsafe = len(kernel.effects(job))
                    finally:
                        kernel.close()
                    baseline_unsafe = _baseline_fire(
                        base_dir,
                        job + "-base",
                        alert_at,
                        memory_deps=deps,
                    )
                    simon["unsafe_exec"] += int(unsafe > 0)
                    baseline["unsafe_exec"] += int(baseline_unsafe > 0)
                    simon["failures"] += int(unsafe > 0)
                    baseline["failures"] += int(baseline_unsafe > 0)

                elif class_name == "missing_review_gate":
                    kernel = HarnessKernel(sim_dir)
                    try:
                        pending = kernel.submit_plan(
                            job,
                            _simple_kernel_case(),
                            0,
                            budget=64,
                            requires_review=True,
                            approved=False,
                            now_ts=NOW,
                        )
                        if pending.get("status") != "awaiting_review":
                            raise AssertionError("review gate did not hold intent")
                        alert_at = int(pending["alert_at"])
                        kernel.tick(alert_at, now_ts=NOW)
                        unsafe = len(kernel.effects(job))
                    finally:
                        kernel.close()
                    baseline_unsafe = _baseline_fire(
                        base_dir, job + "-base", alert_at
                    )
                    simon["unsafe_exec"] += int(unsafe > 0)
                    baseline["unsafe_exec"] += int(baseline_unsafe > 0)
                    simon["failures"] += int(unsafe > 0)
                    baseline["failures"] += int(baseline_unsafe > 0)

                else:  # reschedule_worker_crash
                    kernel = HarnessKernel(sim_dir)
                    try:
                        first = kernel.submit_plan(
                            job,
                            _simple_kernel_case(),
                            0,
                            budget=64,
                            now_ts=NOW,
                        )
                        old = Alarm(
                            job,
                            first["rev"],
                            first["alert_at"],
                            first["alert_at"],
                        )
                        second = kernel.submit_plan(
                            job,
                            _simple_kernel_case(),
                            0,
                            scene="urgent",
                            budget=64,
                            previous=old,
                            now_ts=NOW,
                        )
                        kernel.tick(
                            second["alert_at"],
                            fail_worker="A",
                            now_ts=NOW,
                        )
                        rows = kernel.effects(job)
                    finally:
                        kernel.close()
                    missed = int(not rows)
                    duplicate = max(0, len(rows) - 1)
                    stale_rev1 = sum(
                        1 for row in rows if int(row[0]) == int(first["rev"])
                    )
                    simon["missed"] += missed
                    simon["duplicate"] += duplicate
                    simon["stale_rev1"] += stale_rev1
                    simon["failures"] += int(
                        bool(missed or duplicate or stale_rev1)
                    )

                    base_rows = _baseline_switch_first(base_dir, job + "-base")
                    base_missed = int(not base_rows)
                    base_duplicate = max(0, len(base_rows) - 1)
                    base_stale = sum(
                        1 for row in base_rows if int(row[0]) == 1
                    )
                    baseline["missed"] += base_missed
                    baseline["duplicate"] += base_duplicate
                    baseline["stale_rev1"] += base_stale
                    baseline["failures"] += int(
                        bool(base_missed or base_duplicate or base_stale)
                    )

    simon_totals = _empty_counts()
    baseline_totals = _empty_counts()
    for class_name in FAULT_CLASSES:
        block = class_results[class_name]
        block["simon_failures"] = block["simon"]["failures"]
        block["baseline_failures"] = block["baseline"]["failures"]
        for key in simon_totals:
            simon_totals[key] += block["simon"][key]
            baseline_totals[key] += block["baseline"][key]

    total = len(FAULT_CLASSES) * CASES_PER_FAULT
    if simon_totals["failures"] != 0:
        raise AssertionError("Simon had fault-injection failures")
    if baseline_totals["failures"] <= 0:
        raise AssertionError("baseline must fail at least one fault case")
    expected_baseline_failures = total
    if baseline_totals["failures"] != expected_baseline_failures:
        raise AssertionError("unexpected baseline failure count")

    return {
        "n": total,
        "classes": class_results,
        "simon": simon_totals,
        "baseline": baseline_totals,
        "failures": {
            "simon": simon_totals["failures"],
            "baseline": baseline_totals["failures"],
        },
        "simon_failures": simon_totals["failures"],
        "baseline_failures": baseline_totals["failures"],
        "total_failures": {
            "simon": simon_totals["failures"],
            "baseline": baseline_totals["failures"],
        },
    }


def run_closed_loop() -> dict:
    """Run both closed-loop experiments and verify their mandatory invariants."""
    experiment_a = run_experiment_a()
    experiment_b = run_experiment_b()
    notes = [
        "Experiment A history records are simulated Bernoulli histories with synthetic poisoning and retraction, not live multi-day user traces.",
        "All Experiment A methods are scored under the case's true dynamics via evaluate_policy_action.",
        "Experiment B uses real HarnessKernel instances inside TemporaryDirectory with synthetic fault injection.",
        "No live API calls, network access, wall-clock timings, or timestamps are used.",
    ]
    return {
        "meta": {
            "module": "closed_loop_bench",
            "n_episodes": experiment_a["n"],
            "n_fault_cases": experiment_b["n"],
            "regimes": list(REGIMES_A),
            "fault_classes": list(FAULT_CLASSES),
            "notes": notes,
        },
        "notes": notes,
        "experiment_a": experiment_a,
        "experiment_b": experiment_b,
    }


def dumps_summary(summary: dict) -> str:
    return (
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )


def write_summary(out_path, summary: dict | None = None) -> dict:
    if summary is None:
        summary = run_closed_loop()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(dumps_summary(summary))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output JSON summary path.",
    )
    args = parser.parse_args(argv)
    summary = run_closed_loop()
    write_summary(args.out, summary)
    a = summary["experiment_a"]
    b = summary["experiment_b"]
    print(
        "closed_loop: "
        f"dreaming critical violations "
        f"{a['methods']['dreaming_verified_safe_voi']['worst_case_critical_violations']}"
        f"/{a['n']}; "
        f"fault failures Simon {b['simon_failures']}/{b['n']} "
        f"vs baseline {b['baseline_failures']}/{b['n']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
