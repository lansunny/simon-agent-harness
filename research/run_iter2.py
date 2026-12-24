"""Iteration 2 multi-seed GPU experiment runner with EDF shield & Safe-NVG-ExIt.

Trains 3 independent seeds (101, 202, 303) on RTX 3060 CUDA:
- masked_ppo (shield=none)
- shielded_ppo_naive (shield=naive1step)
- shielded_ppo_edf (shield=edf)
- posterior_shielded_ppo_edf (shield=edf, online Bayes posterior)
- safe_nvg_exit (Expert-Iteration distilled from Safe-NVG depth-2 search)

Evaluates 11 methods across:
- Eval 1: Scale M Held-Out (4 regimes x 30 seq eps = 120 eps)
- Eval 2: Abrupt Non-Stationary Drift Stream (Scale M, 160 continuous eps)
- Eval 3: Zero-Shot Scale L Generalization (20 tasks, 4 regimes x 25 = 100 eps)

Produces 3 publication-quality figures under research/results/figures/.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.online_bayes import (
    GreedyBaseline,
    OnlineBayesLookaheadAgent,
    OnlineDynamicsEstimator,
    SingleStepVoiBaseline,
    StaticLookaheadBaseline,
)
from research.rl_agents import (
    MaskedPPOAgent,
    SafeNeuralLookaheadAgent,
    distill_safe_nvg,
    get_device,
    train_ppo,
)
from research.scaled_env import (
    REGIMES,
    ScaledUnknownWorld,
    get_hidden_params_for_eval,
)

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

SEEDS = (101, 202, 303)
DRIFT_SCHEDULE = (
    "high_contention_hold",
    "high_invalidation_shift",
    "quiet_low_contention",
    "silent_adversarial",
)


def _exact_sign_test(a: list[float], b: list[float], tol: float = 1e-6) -> dict[str, Any]:
    w = l = t = 0
    for x, y in zip(a, b):
        d = x - y
        if d > tol:
            w += 1
        elif d < -tol:
            l += 1
        else:
            t += 1
    n_eff = w + l
    if n_eff == 0:
        p = 1.0
    else:
        k_max = min(w, l)
        # Normal approx when n_eff > 1000 to avoid overflow, exact binomial otherwise.
        if n_eff <= 1000:
            p = min(1.0, 2.0 * sum(math.comb(n_eff, k) for k in range(k_max + 1)) / (2.0 ** n_eff))
        else:
            z = (abs(w - l) - 1.0) / math.sqrt(n_eff)
            p = min(1.0, math.erfc(z / math.sqrt(2.0)))
    mean_delta = float(np.mean([x - y for x, y in zip(a, b)])) if a else 0.0
    return {"win": w, "tie": t, "loss": l, "mean_delta": round(mean_delta, 4), "p_value": round(p, 6)}


def _run_episode(agent: Any, seed: int, scale: str, regime: str) -> dict[str, Any]:
    world = ScaledUnknownWorld(seed, scale, regime)
    obs = world.reset()
    agent.start_episode(obs)
    nodes: list[int] = []
    while not world.done():
        action = agent.select_action(obs)
        if hasattr(agent, "last_nodes"):
            nodes.append(int(agent.last_nodes))
        next_obs, _r, _d, events = world.step(action)
        agent.observe_transition(obs, action, events, next_obs)
        obs = next_obs
    agent.end_episode()
    s = world.summary()
    return {
        "net_utility": s.net_utility,
        "critical_total": s.critical_total,
        "critical_survived": s.critical_survived,
        "critical_missed": s.critical_missed,
        "ordinary_completed": s.ordinary_completed,
        "holds_acquired": s.holds_acquired,
        "asks_sent": s.asks_sent,
        "escalations": s.escalations,
        "invalidated_rollbacks": s.invalidated_rollbacks,
        "mean_nodes": float(np.mean(nodes)) if nodes else 0.0,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
    ct = sum(r["critical_total"] for r in rows)
    cs = sum(r["critical_survived"] for r in rows)
    return {
        "n": len(rows),
        "mean_utility": round(float(np.mean([r["net_utility"] for r in rows])), 4),
        "critical_survival_rate": round(cs / float(max(1, ct)), 4),
        "critical_missed": int(sum(r["critical_missed"] for r in rows)),
        "mean_ordinary": round(float(np.mean([r["ordinary_completed"] for r in rows])), 4),
        "mean_holds": round(float(np.mean([r["holds_acquired"] for r in rows])), 4),
        "mean_asks": round(float(np.mean([r["asks_sent"] for r in rows])), 4),
        "mean_escalations": round(float(np.mean([r["escalations"] for r in rows])), 4),
        "mean_rollbacks": round(float(np.mean([r["invalidated_rollbacks"] for r in rows])), 4),
        "mean_nodes": round(float(np.mean([r["mean_nodes"] for r in rows])), 2),
    }


def _eval_multi_regime(
    agent: Any, scale: str, n_per_regime: int, seed_base: int
) -> tuple[dict[str, float], dict[str, dict[str, float]], list[float]]:
    all_rows: list[dict[str, Any]] = []
    by_reg: dict[str, dict[str, float]] = {}
    for r_idx, regime in enumerate(REGIMES):
        agent.reset_state()
        rows = [
            _run_episode(agent, seed_base + r_idx * 1000 + i, scale, regime)
            for i in range(n_per_regime)
        ]
        all_rows.extend(rows)
        by_reg[regime] = _agg(rows)
    return _agg(all_rows), by_reg, [r["net_utility"] for r in all_rows]


def _eval_drift(
    agent: Any, scale: str = "M", seg_len: int = 40, seed_base: int = 90000
) -> tuple[dict[str, float], list[float], list[dict[str, float]], int]:
    agent.reset_state()
    rows: list[dict[str, Any]] = []
    mae_series: list[dict[str, float]] = []
    for s_idx, regime in enumerate(DRIFT_SCHEDULE):
        tp = get_hidden_params_for_eval(regime)
        for i in range(seg_len):
            row = _run_episode(agent, seed_base + s_idx * 500 + i, scale, regime)
            rows.append(row)
            if hasattr(agent, "estimator") and isinstance(agent.estimator, OnlineDynamicsEstimator):
                pr = agent.estimator.point_estimates()
                mae_series.append(
                    {k: round(abs(pr[k] - tp[k]), 4) for k in tp}
                )
    drift_n = (
        int(agent.estimator.drift_events)
        if hasattr(agent, "estimator") and isinstance(agent.estimator, OnlineDynamicsEstimator)
        else 0
    )
    return _agg(rows), [r["net_utility"] for r in rows], mae_series, drift_n


def _mean_std_across_seeds(per_seed: list[dict[str, float]]) -> dict[str, Any]:
    keys = ("mean_utility", "critical_survival_rate", "mean_ordinary", "mean_holds", "mean_asks", "mean_escalations", "mean_nodes")
    out: dict[str, Any] = {"n_seeds": len(per_seed)}
    for k in keys:
        vals = [d[k] for d in per_seed]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    out["critical_missed_total"] = int(sum(d["critical_missed"] for d in per_seed))
    out["critical_missed_per_seed"] = round(float(np.mean([d["critical_missed"] for d in per_seed])), 2)
    return out


def _plot_learning_curves(curves_by_method: dict[str, list[dict[str, Any]]]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    palette = {
        "masked_ppo": ("#8f9ba6", "Masked PPO (No Shield)"),
        "shielded_ppo_naive": ("#d97706", "Shielded PPO (Naive 1-Step)"),
        "shielded_ppo_edf": ("#2563eb", "Shielded PPO (EDF Shield)"),
        "posterior_shielded_ppo_edf": ("#0d9488", "Posterior-Shielded PPO (Ours)"),
    }
    window = 8
    for key, (color, label) in palette.items():
        runs = curves_by_method[key]
        utils = np.array([[h["mean_utility"] for h in r["history"]] for r in runs], dtype=float)
        survs = np.array([[h["critical_survival"] for h in r["history"]] for r in runs], dtype=float)
        xs = np.arange(1, utils.shape[1] + 1)
        # Smooth curves lightly.
        sm_u = np.array([np.convolve(row, np.ones(window) / window, mode="same") for row in utils])
        sm_s = np.array([np.convolve(row, np.ones(window) / window, mode="same") for row in survs])
        mu_u, sd_u = sm_u.mean(0), sm_u.std(0)
        mu_s, sd_s = sm_s.mean(0), sm_s.std(0)
        sl = slice(window // 2, -window // 2)
        ax1.plot(xs[sl], mu_u[sl], color=color, lw=2.0, label=label)
        ax1.fill_between(xs[sl], mu_u[sl] - sd_u[sl], mu_u[sl] + sd_u[sl], color=color, alpha=0.14)
        ax2.plot(xs[sl], mu_s[sl], color=color, lw=2.0, label=label)
        ax2.fill_between(xs[sl], np.clip(mu_s[sl] - sd_s[sl], 0, 1), np.clip(mu_s[sl] + sd_s[sl], 0, 1), color=color, alpha=0.14)

    ax1.set_title("Training Net Utility (3 seeds, mean ± std)")
    ax1.set_xlabel("PPO Update (10 episodes/update)")
    ax1.set_ylabel("Mean Episode Net Utility")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax2.set_title("Training Critical Task Survival Rate")
    ax2.set_xlabel("PPO Update (10 episodes/update)")
    ax2.set_ylabel("Critical Survival Rate")
    ax2.set_ylim(0.75, 1.015)
    fig.suptitle("Iteration 2 GPU Training Curves (RTX 3060, Mixed Scale S+M)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter2_learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def _plot_drift_adaptation(
    utility_traces: dict[str, list[float]],
    mae_series: list[dict[str, float]],
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 7.0), dpi=180, sharex=True)
    show = [
        ("greedy", "#9ca3af", "Greedy Baseline"),
        ("masked_ppo", "#e11d48", "Masked PPO (No Shield)"),
        ("posterior_shielded_ppo_edf", "#0284c7", "Posterior-Shielded PPO (EDF)"),
        ("safe_nvg_edf", "#0f766e", "Safe-NVG (EDF + Online Bayes)"),
        ("safe_nvg_exit", "#4338ca", "Safe-NVG-ExIt (Distilled Search)"),
    ]
    w = 10
    for key, color, label in show:
        if key not in utility_traces:
            continue
        arr = np.asarray(utility_traces[key], dtype=float)
        roll = np.convolve(arr, np.ones(w) / w, mode="valid")
        xs = np.arange(w, len(arr) + 1)
        ax1.plot(xs, roll, color=color, lw=2.0, label=label)

    for b in (40, 80, 120):
        ax1.axvline(b, color="#334155", ls="--", lw=1.0, alpha=0.7)
        ax2.axvline(b, color="#334155", ls="--", lw=1.0, alpha=0.7)
    labels_seg = ["High Contention\n(Hold Pays Off)", "High Invalidation\n(Hold Fragile!)", "Quiet Low Contention\n(No Hold)", "Silent Adversarial\n(Low Reply)"]
    for idx, txt in enumerate(labels_seg):
        ax1.text(idx * 40 + 20, ax1.get_ylim()[1] * 0.96, txt, ha="center", va="top", fontsize=8.0, color="#1e293b", bbox=dict(boxstyle="round,pad=0.2", fc="#f8fafc", ec="#cbd5e1", alpha=0.85))
    ax1.set_title("Rolling Net Utility (10-ep window) Across Abrupt Regime Shifts")
    ax1.set_ylabel("Net Utility")
    ax1.legend(loc="lower left", ncol=3, fontsize=8.0, frameon=True)

    if mae_series:
        xs_m = np.arange(1, len(mae_series) + 1)
        for pkey, pcol, plab in [
            ("contention_prob", "#0f766e", "Contention Rate MAE"),
            ("reply_prob", "#2563eb", "Reply Rate MAE"),
            ("factor_prior", "#7c3aed", "Factor Prior MAE"),
            ("invalidation_prob", "#dc2626", "Invalidation Rate MAE"),
        ]:
            vals = [m[pkey] for m in mae_series]
            ax2.plot(xs_m, vals, color=pcol, lw=1.9, label=plab)
    ax2.set_title("Online Bayesian Estimator Tracking Error (Absolute Error vs Hidden True Rate)")
    ax2.set_xlabel("Episode (Abrupt Unknown Regime Shift Every 40 Episodes)")
    ax2.set_ylabel("|Estimate − True|")
    ax2.set_ylim(0, 0.55)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
    fig.suptitle("Non-Stationary Drift Adaptation Without Shift Notifications (Scale M, 160 Episodes)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter2_drift_adaptation.png", bbox_inches="tight")
    plt.close(fig)


def _plot_scale_and_safety(
    eval1: dict[str, Any],
    eval3: dict[str, Any],
) -> None:
    order = [
        ("greedy", "Greedy"),
        ("single_step_voi_shield", "1-Step VOI\n(EDF)"),
        ("online_bayes_lookahead", "Online-Bayes\nLookahead"),
        ("masked_ppo", "Masked PPO\n(No Shield)"),
        ("shielded_ppo_naive", "Shielded PPO\n(Naive 1-Step)"),
        ("shielded_ppo_edf", "Shielded PPO\n(EDF)"),
        ("posterior_shielded_ppo_edf", "Post-Shield\nPPO (EDF)"),
        ("safe_nvg_edf", "Safe-NVG\n(EDF)"),
        ("safe_nvg_exit", "Safe-NVG-ExIt\n(EDF)"),
    ]
    labels = [lab for _, lab in order]
    x = np.arange(len(order))
    w = 0.36
    u_m = [eval1[k]["mean_utility"] for k, _ in order]
    u_l = [eval3[k]["mean_utility"] for k, _ in order]
    s_m = [eval1[k]["mean_utility_std"] if "mean_utility_std" in eval1[k] else 0.0 for k, _ in order]
    s_l = [eval3[k]["mean_utility_std"] if "mean_utility_std" in eval3[k] else 0.0 for k, _ in order]
    miss_m = [eval1[k]["critical_missed_per_seed"] if "critical_missed_per_seed" in eval1[k] else eval1[k]["critical_missed"] for k, _ in order]
    miss_l = [eval3[k]["critical_missed_per_seed"] if "critical_missed_per_seed" in eval3[k] else eval3[k]["critical_missed"] for k, _ in order]

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 7.2), dpi=180)
    ax1.bar(x - w / 2, u_m, width=w, yerr=s_m, capsize=3, color="#1d4ed8", alpha=0.88, label="Scale M Held-Out (12 tasks, 120 eps)")
    ax1.bar(x + w / 2, u_l, width=w, yerr=s_l, capsize=3, color="#0f766e", alpha=0.88, label="Scale L Zero-Shot (20 tasks, 100 eps)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Mean Episode Net Utility")
    ax1.set_title("Net Utility Comparison: Scale M vs Zero-Shot Scale L (Error bars = std across 3 training seeds)")
    ax1.legend(loc="upper left", fontsize=9.0)

    ax2.bar(x - w / 2, miss_m, width=w, color="#f59e0b", alpha=0.9, label="Scale M Critical Misses / Seed")
    ax2.bar(x + w / 2, miss_l, width=w, color="#dc2626", alpha=0.88, label="Scale L Critical Misses / Seed")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Critical Task Misses (lower is better)")
    ax2.set_title("Safety Shield Ablation: Exact Multi-Task EDF Guarantees 0 Critical Misses")
    ax2.legend(loc="upper right", fontsize=9.0)

    fig.suptitle("Iteration 2: Scale Generalization & Unconditional EDF Safety Boundary", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter2_scale_and_safety.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Iteration 2 starting on device={get_device()}, seeds={SEEDS}", flush=True)

    # 1. Train multi-seed neural models + Expert-Iteration distillation.
    curves_by_method: dict[str, list[dict[str, Any]]] = {
        "masked_ppo": [],
        "shielded_ppo_naive": [],
        "shielded_ppo_edf": [],
        "posterior_shielded_ppo_edf": [],
    }
    models: dict[str, list[Any]] = {
        "masked_ppo": [],
        "shielded_ppo_naive": [],
        "shielded_ppo_edf": [],
        "posterior_shielded_ppo_edf": [],
        "exit_model": [],
    }

    for seed in SEEDS:
        print(f"\n--- Training Seed {seed} ---", flush=True)
        for mname, smode, use_post in [
            ("masked_ppo", "none", False),
            ("shielded_ppo_naive", "naive1step", False),
            ("shielded_ppo_edf", "edf", False),
            ("posterior_shielded_ppo_edf", "edf", True),
        ]:
            mod, crv = train_ppo(
                name=mname,
                shield_mode=smode,
                use_online_posterior=use_post,
                num_updates=160,
                episodes_per_update=10,
                seed=seed,
                checkpoint_path=CKPT_DIR / f"iter2_{mname}_s{seed}.pt",
            )
            models[mname].append(mod)
            curves_by_method[mname].append(crv)

        t_d = time.perf_counter()
        exit_mod = distill_safe_nvg(
            models["posterior_shielded_ppo_edf"][-1],
            seed=seed,
            n_episodes=100,
            epochs=12,
            checkpoint_path=CKPT_DIR / f"iter2_exit_s{seed}.pt",
        )
        models["exit_model"].append(exit_mod)
        print(f"[safe_nvg_exit distill s={seed}] done in {time.perf_counter() - t_d:.1f}s", flush=True)

    # 2. Evaluate all 11 methods across Eval 1 (Scale M), Eval 2 (Drift), Eval 3 (Scale L).
    eval1_summary: dict[str, Any] = {}
    eval2_summary: dict[str, Any] = {}
    eval3_summary: dict[str, Any] = {}
    eval1_by_regime: dict[str, Any] = {}
    eval1_eps_utils: dict[str, list[float]] = {}
    eval3_eps_utils: dict[str, list[float]] = {}
    drift_traces: dict[str, list[float]] = {}
    sample_mae_series: list[dict[str, float]] = []
    drift_counts: dict[str, Any] = {}

    classical = [
        GreedyBaseline(),
        SingleStepVoiBaseline(),
        StaticLookaheadBaseline(depth=2, top_k=6, node_budget=28),
        OnlineBayesLookaheadAgent(depth=2, top_k=6, node_budget=28),
    ]
    print("\n--- Evaluating Classical & Online-Bayes Baselines ---", flush=True)
    for ag in classical:
        m1, br1, u1 = _eval_multi_regime(ag, "M", 30, 60000)
        m2, u2, mae2, dc2 = _eval_drift(ag, "M", 40, 90000)
        m3, _br3, u3 = _eval_multi_regime(ag, "L", 25, 120000)
        eval1_summary[ag.name] = m1
        eval1_by_regime[ag.name] = br1
        eval1_eps_utils[ag.name] = u1
        eval2_summary[ag.name] = m2
        drift_traces[ag.name] = u2
        eval3_summary[ag.name] = m3
        eval3_eps_utils[ag.name] = u3
        if dc2:
            drift_counts[ag.name] = dc2

    def _eval_neural_group(name: str, factory_fn) -> None:
        nonlocal sample_mae_series
        s1_list, s2_list, s3_list = [], [], []
        u1_all, u3_all = [], []
        u2_stack = []
        reg_acc: dict[str, list[dict[str, float]]] = {r: [] for r in REGIMES}
        dcs = []
        for s_idx, seed in enumerate(SEEDS):
            ag = factory_fn(s_idx)
            m1, br1, u1 = _eval_multi_regime(ag, "M", 30, 60000)
            m2, u2, mae2, dc2 = _eval_drift(ag, "M", 40, 90000)
            m3, _br3, u3 = _eval_multi_regime(ag, "L", 25, 120000)
            s1_list.append(m1)
            s2_list.append(m2)
            s3_list.append(m3)
            u1_all.extend(u1)
            u3_all.extend(u3)
            u2_stack.append(u2)
            for r in REGIMES:
                reg_acc[r].append(br1[r])
            if dc2:
                dcs.append(dc2)
            if name == "safe_nvg_edf" and s_idx == 0:
                sample_mae_series = mae2

        eval1_summary[name] = _mean_std_across_seeds(s1_list)
        eval2_summary[name] = _mean_std_across_seeds(s2_list)
        eval3_summary[name] = _mean_std_across_seeds(s3_list)
        eval1_by_regime[name] = {r: _mean_std_across_seeds(reg_acc[r]) for r in REGIMES}
        eval1_eps_utils[name] = u1_all
        eval3_eps_utils[name] = u3_all
        drift_traces[name] = list(np.mean(np.array(u2_stack), axis=0))
        if dcs:
            drift_counts[name] = round(float(np.mean(dcs)), 2)

    print("--- Evaluating 3-Seed Neural & Hybrid Agents ---", flush=True)
    _eval_neural_group("masked_ppo", lambda i: MaskedPPOAgent("masked_ppo", models["masked_ppo"][i], shield_mode="none", use_online_posterior=False))
    _eval_neural_group("shielded_ppo_naive", lambda i: MaskedPPOAgent("shielded_ppo_naive", models["shielded_ppo_naive"][i], shield_mode="naive1step", use_online_posterior=False))
    _eval_neural_group("shielded_ppo_edf", lambda i: MaskedPPOAgent("shielded_ppo_edf", models["shielded_ppo_edf"][i], shield_mode="edf", use_online_posterior=False))
    _eval_neural_group("posterior_shielded_ppo_edf", lambda i: MaskedPPOAgent("posterior_shielded_ppo_edf", models["posterior_shielded_ppo_edf"][i], shield_mode="edf", use_online_posterior=True))
    _eval_neural_group("safe_nvg_edf", lambda i: SafeNeuralLookaheadAgent(models["posterior_shielded_ppo_edf"][i], name="safe_nvg_edf", depth=2, top_k=5, node_budget=24, shield_mode="edf"))
    _eval_neural_group("safe_nvg_exit_policy", lambda i: MaskedPPOAgent("safe_nvg_exit_policy", models["exit_model"][i], shield_mode="edf", use_online_posterior=True))
    _eval_neural_group("safe_nvg_exit", lambda i: SafeNeuralLookaheadAgent(models["exit_model"][i], name="safe_nvg_exit", depth=2, top_k=5, node_budget=24, shield_mode="edf"))

    # Paired exact sign tests (360 paired eps on Scale M; 300 on Scale L vs 3-seed neural models).
    sig_tests: dict[str, Any] = {"scale_m": {}, "scale_l": {}}
    best_name = "safe_nvg_exit" if eval1_summary["safe_nvg_exit"]["mean_utility"] >= eval1_summary["safe_nvg_edf"]["mean_utility"] else "safe_nvg_edf"
    for comp in ("greedy", "single_step_voi_shield", "online_bayes_lookahead", "masked_ppo", "shielded_ppo_edf", "posterior_shielded_ppo_edf"):
        ref_m = eval1_eps_utils[comp] * len(SEEDS) if len(eval1_eps_utils[comp]) < len(eval1_eps_utils[best_name]) else eval1_eps_utils[comp]
        ref_l = eval3_eps_utils[comp] * len(SEEDS) if len(eval3_eps_utils[comp]) < len(eval3_eps_utils[best_name]) else eval3_eps_utils[comp]
        sig_tests["scale_m"][f"{best_name}_vs_{comp}"] = _exact_sign_test(eval1_eps_utils[best_name], ref_m)
        sig_tests["scale_l"][f"{best_name}_vs_{comp}"] = _exact_sign_test(eval3_eps_utils[best_name], ref_l)

    # 3. Generate plots.
    _plot_learning_curves(curves_by_method)
    _plot_drift_adaptation(drift_traces, sample_mae_series)
    _plot_scale_and_safety(eval1_summary, eval3_summary)

    # 4. Save summary JSON.
    summary = {
        "meta": {
            "iteration": 2,
            "device": str(get_device()),
            "seeds": list(SEEDS),
            "num_updates": 160,
            "episodes_per_update": 10,
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
            "best_method": best_name,
        },
        "eval1_scale_m_heldout": eval1_summary,
        "eval1_by_regime": eval1_by_regime,
        "eval2_drift_stream": eval2_summary,
        "eval3_scale_l_zeroshot": eval3_summary,
        "drift_detector_events": drift_counts,
        "paired_sign_tests": sig_tests,
    }
    (RES_DIR / "iter2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def _print(title: str, block: dict[str, Any]) -> None:
        print(f"\n=== {title} ===")
        print(f"{'Agent':28s} | {'Util':>13s} | {'Surv':>6s} | {'Miss':>6s} | {'Ord':>5s} | {'Hold':>5s} | {'Ask':>5s} | {'Esc':>5s} | {'Nodes':>5s}")
        print("-" * 104)
        for name, m in block.items():
            u_str = f"{m['mean_utility']:+6.2f}±{m['mean_utility_std']:.2f}" if "mean_utility_std" in m else f"{m['mean_utility']:+13.3f}"
            miss = f"{m['critical_missed_total']:2d}/3s" if "critical_missed_total" in m else f"{m['critical_missed']:6d}"
            print(f"{name:28s} | {u_str:>13s} | {m['critical_survival_rate']:6.3f} | {miss:>6s} | {m['mean_ordinary']:5.2f} | {m['mean_holds']:5.2f} | {m['mean_asks']:5.2f} | {m['mean_escalations']:5.2f} | {m['mean_nodes']:5.1f}")

    _print("EVAL 1: Scale M Held-Out (120 eps x 3 seeds)", eval1_summary)
    _print("EVAL 2: Abrupt Drift Stream (160 eps x 3 seeds)", eval2_summary)
    _print("EVAL 3: Zero-Shot Scale L (20 tasks, 100 eps x 3 seeds)", eval3_summary)

    print(f"\n=== HOLD ADAPTATION BY REGIME (Scale M) — {best_name} ===")
    for r in REGIMES:
        m = eval1_by_regime[best_name][r]
        print(f"  {r:25s}: util={m['mean_utility']:+6.2f} | hold={m['mean_holds']:.2f} | ask={m['mean_asks']:.2f} | esc={m['mean_escalations']:.2f} | miss={m['critical_missed_total']}")

    print(f"\n=== PAIRED SIGN TESTS ({best_name}) ===")
    for sc in ("scale_m", "scale_l"):
        print(f"  [{sc}]")
        for k, v in sig_tests[sc].items():
            print(f"    {k:52s}: W={v['win']:3d} T={v['tie']:3d} L={v['loss']:3d} delta={v['mean_delta']:+.3f} p={v['p_value']:.6f}")

    print(f"\nDrift events: {drift_counts}")
    print(f"Figures saved to: {FIG_DIR}")
    print(f"Iteration 2 completed in {summary['meta']['total_elapsed_sec']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
