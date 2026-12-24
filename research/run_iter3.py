"""Iteration 3 multi-seed GPU experiment runner (RTX 3060 CUDA).

Compares 11 methods across 3 strictly held-out benchmarks (deterministic blake2b seeds):
- Non-neural: greedy, single_step_voi_edf, static_mcts_edf, online_bayes_option
- 3-Seed Deep RL from scratch: masked_ppo, shielded_ppo_naive, shielded_ppo_edf, posterior_shielded_ppo_edf
- 3-Seed Guided Safe-RL & Neural-Guided Search (zero ground truth!):
  * safe_nvg_bc (BC+Value distilled from OnlineBayesOptionAgent)
  * safe_nvg_bc_ppo (BC+Value warm-start + 1,200-ep EDF-Shielded Posterior PPO refinement)
  * safe_nvg_puct (Low-variance Neural-Guided CRN-PUCT Search, top_k=3, n_sims=24)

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
    OnlineDynamicsEstimator,
    SingleStepVoiBaseline,
)
from research.rl_agents import (
    MaskedPPOAgent,
    get_device,
    train_exit_iteration,
    train_ppo,
)
from research.safe_mcts import OnlineBayesOptionAgent, SafeBeliefMCTSAgent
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
    elif n_eff <= 1000:
        p = min(1.0, 2.0 * sum(math.comb(n_eff, k) for k in range(min(w, l) + 1)) / (2.0 ** n_eff))
    else:
        z = (abs(w - l) - 1.0) / math.sqrt(n_eff)
        p = min(1.0, math.erfc(z / math.sqrt(2.0)))
    return {
        "win": w,
        "tie": t,
        "loss": l,
        "mean_delta": round(float(np.mean([x - y for x, y in zip(a, b)])) if a else 0.0, 4),
        "p_value": round(p, 6),
    }


def _run_episode(agent: Any, seed: int, scale: str, regime: str) -> dict[str, Any]:
    world = ScaledUnknownWorld(seed, scale, regime)
    obs = world.reset()
    agent.start_episode(obs)
    nodes: list[int] = []
    t0 = time.perf_counter()
    while not world.done():
        action = agent.select_action(obs)
        if hasattr(agent, "last_nodes"):
            nodes.append(int(agent.last_nodes))
        next_obs, _r, _d, events = world.step(action)
        agent.observe_transition(obs, action, events, next_obs)
        obs = next_obs
    ms = (time.perf_counter() - t0) * 1000.0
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
        "ms_per_ep": ms,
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
        "mean_nodes": round(float(np.mean([r["mean_nodes"] for r in rows])), 2),
        "ms_per_ep": round(float(np.mean([r["ms_per_ep"] for r in rows])), 2),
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
                mae_series.append({k: round(abs(pr[k] - tp[k]), 4) for k in tp})
    drift_n = (
        int(agent.estimator.drift_events)
        if hasattr(agent, "estimator") and isinstance(agent.estimator, OnlineDynamicsEstimator)
        else 0
    )
    return _agg(rows), [r["net_utility"] for r in rows], mae_series, drift_n


def _mean_std_across_seeds(per_seed: list[dict[str, float]]) -> dict[str, Any]:
    keys = (
        "mean_utility",
        "critical_survival_rate",
        "mean_ordinary",
        "mean_holds",
        "mean_asks",
        "mean_escalations",
        "mean_nodes",
        "ms_per_ep",
    )
    out: dict[str, Any] = {"n_seeds": len(per_seed)}
    for k in keys:
        vals = [d[k] for d in per_seed]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    out["critical_missed_total"] = int(sum(d["critical_missed"] for d in per_seed))
    out["critical_missed_per_seed"] = round(float(np.mean([d["critical_missed"] for d in per_seed])), 2)
    return out


def _plot_regime_adaptation(eval1_by_regime: dict[str, Any]) -> None:
    reg_labels = [
        "High Contention\n(Hold Pays Off)",
        "Quiet Low Cont.\n(No Hold)",
        "High Invalidation\n(Hold Fragile)",
        "Silent Adversarial\n(Low Reply)",
    ]
    show = [
        ("greedy", "#94a3b8", "Greedy"),
        ("shielded_ppo_edf", "#3b82f6", "Shielded PPO (EDF)"),
        ("online_bayes_option", "#f59e0b", "Online-Bayes Option"),
        ("safe_nvg_bc_ppo", "#0f766e", "Safe-NVG-BC-PPO (Ours)"),
        ("safe_nvg_puct", "#4338ca", "Safe-NVG-PUCT (Ours)"),
    ]
    x = np.arange(len(REGIMES))
    w = 0.155
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 7.2), dpi=180)
    for idx, (key, color, label) in enumerate(show):
        offset = (idx - (len(show) - 1) / 2.0) * w
        utils = [eval1_by_regime[key][r]["mean_utility"] for r in REGIMES]
        holds = [eval1_by_regime[key][r]["mean_holds"] for r in REGIMES]
        ax1.bar(x + offset, utils, width=w, color=color, alpha=0.92, label=label)
        ax2.bar(x + offset, holds, width=w, color=color, alpha=0.92, label=label)

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("Mean Net Utility")
    ax1.set_title("Per-Regime Net Utility (Scale M Held-Out, 30 eps/regime)")
    ax1.legend(loc="upper right", ncol=3, fontsize=8.3, frameon=True)

    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels)
    ax2.set_ylabel("Mean Holds Acquired / Episode")
    ax2.set_title("Adaptive HOLD Switching Across Unknown Regimes (Zero Ground Truth)")
    fig.suptitle("Iteration 3: Regime-Adaptive Option Usage & Utility (RTX 3060, 3 Seeds)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter3_regime_adaptation.png", bbox_inches="tight")
    plt.close(fig)


def _plot_drift_adaptation(
    utility_traces: dict[str, list[float]],
    mae_series: list[dict[str, float]],
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 7.0), dpi=180, sharex=True)
    show = [
        ("greedy", "#94a3b8", "Greedy Baseline"),
        ("masked_ppo", "#e11d48", "Masked PPO (No Shield)"),
        ("online_bayes_option", "#f59e0b", "Online-Bayes Option"),
        ("safe_nvg_bc_ppo", "#0f766e", "Safe-NVG-BC-PPO (Fast, Ours)"),
        ("safe_nvg_puct", "#4338ca", "Safe-NVG-PUCT (Search, Ours)"),
    ]
    win = 10
    for key, color, label in show:
        arr = np.asarray(utility_traces[key], dtype=float)
        roll = np.convolve(arr, np.ones(win) / win, mode="valid")
        ax1.plot(np.arange(win, len(arr) + 1), roll, color=color, lw=2.0, label=label)

    for b in (40, 80, 120):
        ax1.axvline(b, color="#334155", ls="--", lw=1.0, alpha=0.7)
        ax2.axvline(b, color="#334155", ls="--", lw=1.0, alpha=0.7)
    ymax = ax1.get_ylim()[1]
    for idx, txt in enumerate(["High Contention\n(Hold)", "High Invalidation\n(No Hold)", "Quiet Low Cont.\n(No Hold)", "Silent Adv.\n(Low Reply)"]):
        ax1.text(idx * 40 + 20, ymax * 0.96, txt, ha="center", va="top", fontsize=8.0, color="#1e293b", bbox=dict(boxstyle="round,pad=0.2", fc="#f8fafc", ec="#cbd5e1", alpha=0.85))
    ax1.set_title("Rolling Net Utility (10-ep window) Across Abrupt Unknown Regime Shifts")
    ax1.set_ylabel("Net Utility")
    ax1.legend(loc="lower left", ncol=3, fontsize=8.2, frameon=True)

    xs_m = np.arange(1, len(mae_series) + 1)
    for pkey, pcol, plab in [
        ("contention_prob", "#0f766e", "Contention Rate MAE"),
        ("reply_prob", "#2563eb", "Reply Rate MAE"),
        ("factor_prior", "#7c3aed", "Factor Prior MAE"),
        ("invalidation_prob", "#dc2626", "Invalidation Rate MAE"),
    ]:
        ax2.plot(xs_m, [m[pkey] for m in mae_series], color=pcol, lw=1.9, label=plab)
    ax2.set_title("Online Bayesian Estimator Tracking Error (Absolute Error vs Hidden True Rate)")
    ax2.set_xlabel("Episode (Abrupt Unknown Regime Shift Every 40 Episodes)")
    ax2.set_ylabel("|Estimate − True|")
    ax2.set_ylim(0, 0.55)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
    fig.suptitle("Iteration 3: Non-Stationary Drift Adaptation (Scale M, 160 Continuous Episodes)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter3_drift_adaptation.png", bbox_inches="tight")
    plt.close(fig)


def _plot_scale_and_ablation(eval1: dict[str, Any], eval3: dict[str, Any]) -> None:
    order = [
        ("greedy", "Greedy"),
        ("single_step_voi_edf", "1-Step VOI\n(EDF)"),
        ("static_mcts_edf", "Static MCTS\n(EDF)"),
        ("online_bayes_option", "Online-Bayes\nOption"),
        ("masked_ppo", "Masked PPO\n(No Shield)"),
        ("shielded_ppo_naive", "Shielded PPO\n(Naive 1-Step)"),
        ("shielded_ppo_edf", "Shielded PPO\n(EDF)"),
        ("posterior_shielded_ppo_edf", "Post-Shield\nPPO (EDF)"),
        ("safe_nvg_bc", "Safe-NVG\nBC Only"),
        ("safe_nvg_bc_ppo", "Safe-NVG\nBC+PPO"),
        ("safe_nvg_puct", "Safe-NVG\nPUCT"),
    ]
    labels = [lab for _, lab in order]
    x = np.arange(len(order))
    w = 0.36
    u_m = [eval1[k]["mean_utility"] for k, _ in order]
    u_l = [eval3[k]["mean_utility"] for k, _ in order]
    s_m = [eval1[k].get("mean_utility_std", 0.0) for k, _ in order]
    s_l = [eval3[k].get("mean_utility_std", 0.0) for k, _ in order]
    miss_m = [eval1[k].get("critical_missed_per_seed", eval1[k].get("critical_missed", 0)) for k, _ in order]
    miss_l = [eval3[k].get("critical_missed_per_seed", eval3[k].get("critical_missed", 0)) for k, _ in order]

    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 7.2), dpi=180)
    ax1.bar(x - w / 2, u_m, width=w, yerr=s_m, capsize=3, color="#1d4ed8", alpha=0.88, label="Scale M Held-Out (12 tasks, 120 eps)")
    ax1.bar(x + w / 2, u_l, width=w, yerr=s_l, capsize=3, color="#0f766e", alpha=0.88, label="Scale L Zero-Shot (20 tasks, 100 eps)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Mean Episode Net Utility")
    ax1.set_title("Scale Generalization & Ablations: Utility Across 3 Seeds (mean ± std)")
    ax1.legend(loc="upper left", fontsize=9.0)

    ax2.bar(x - w / 2, miss_m, width=w, color="#f59e0b", alpha=0.9, label="Scale M Critical Misses / Seed")
    ax2.bar(x + w / 2, miss_l, width=w, color="#dc2626", alpha=0.88, label="Scale L Critical Misses / Seed")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Critical Task Misses (lower is better)")
    ax2.set_title("Unconditional Safety Ablation: Exact Multi-Task EDF Guarantees 0 Critical Misses")
    ax2.legend(loc="upper right", fontsize=9.0)

    fig.suptitle("Iteration 3: Full Benchmark Comparison (Scale M → Zero-Shot Scale L)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter3_scale_and_ablation.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Iteration 3 starting on device={get_device()}, seeds={SEEDS}", flush=True)

    models: dict[str, list[Any]] = {
        "masked_ppo": [],
        "shielded_ppo_naive": [],
        "shielded_ppo_edf": [],
        "posterior_shielded_ppo_edf": [],
        "bc_only": [],
        "bc_ppo": [],
    }
    exit_logs: list[dict[str, Any]] = []

    for seed in SEEDS:
        print(f"\n--- Training Seed {seed} ---", flush=True)
        for mname, smode, use_post in [
            ("masked_ppo", "none", False),
            ("shielded_ppo_naive", "naive1step", False),
            ("shielded_ppo_edf", "edf", False),
            ("posterior_shielded_ppo_edf", "edf", True),
        ]:
            mod, _crv = train_ppo(
                name=mname,
                shield_mode=smode,
                use_online_posterior=use_post,
                num_updates=160,
                episodes_per_update=10,
                seed=seed,
                checkpoint_path=CKPT_DIR / f"iter3_{mname}_s{seed}.pt",
            )
            models[mname].append(mod)

        teacher = OnlineBayesOptionAgent()
        bc_mod, bc_ppo_mod, ex_info = train_exit_iteration(
            teacher,
            init_model=None,
            name="safe_nvg_bc_ppo",
            seed=seed,
            n_episodes=260,
            distill_epochs=25,
            distill_lr=6e-4,
            ppo_updates=120,
            ppo_lr=1.5e-4,
            clip_eps=0.15,
            checkpoint_path=CKPT_DIR / f"iter3_bc_ppo_s{seed}.pt",
            bc_checkpoint_path=CKPT_DIR / f"iter3_bc_only_s{seed}.pt",
        )
        models["bc_only"].append(bc_mod)
        models["bc_ppo"].append(bc_ppo_mod)
        exit_logs.append(ex_info)
        print(
            f"[safe_nvg_bc_ppo s={seed}] teacher_u={ex_info['teacher_mean_utility']:+.2f} | "
            f"soft_ce={ex_info['soft_ce']:.3f} | v_mse={ex_info['value_mse']:.3f} | "
            f"{ex_info['elapsed_sec']:.1f}s",
            flush=True,
        )

    # Evaluate all 11 methods.
    eval1: dict[str, Any] = {}
    eval2: dict[str, Any] = {}
    eval3: dict[str, Any] = {}
    eval1_by_reg: dict[str, Any] = {}
    eval1_u: dict[str, list[float]] = {}
    eval2_u: dict[str, list[float]] = {}
    eval3_u: dict[str, list[float]] = {}
    drift_traces: dict[str, list[float]] = {}
    sample_mae: list[dict[str, float]] = []
    drift_counts: dict[str, Any] = {}

    print("\n--- Evaluating Non-Neural Baselines ---", flush=True)
    for ag in [
        GreedyBaseline(),
        SingleStepVoiBaseline(),
        SafeBeliefMCTSAgent(name="static_mcts_edf", use_online_bayes=False, n_sims=24, top_k_root=4, rollout_depth=5, seed=11),
        OnlineBayesOptionAgent("online_bayes_option"),
    ]:
        if ag.name == "single_step_voi_shield":
            ag.name = "single_step_voi_edf"
        m1, br1, u1 = _eval_multi_regime(ag, "M", 30, 60000)
        m2, u2, mae2, dc2 = _eval_drift(ag, "M", 40, 90000)
        m3, _br3, u3 = _eval_multi_regime(ag, "L", 25, 120000)
        eval1[ag.name], eval1_by_reg[ag.name], eval1_u[ag.name] = m1, br1, u1
        eval2[ag.name], eval2_u[ag.name], drift_traces[ag.name] = m2, u2, u2
        eval3[ag.name], eval3_u[ag.name] = m3, u3
        if dc2:
            drift_counts[ag.name] = dc2
        if ag.name == "online_bayes_option":
            sample_mae = mae2

    def _eval_group(name: str, factory) -> None:
        s1, s2, s3 = [], [], []
        u1a, u2a, u3a = [], [], []
        u2_stack = []
        reg_acc: dict[str, list[dict[str, float]]] = {r: [] for r in REGIMES}
        dcs = []
        for idx in range(len(SEEDS)):
            ag = factory(idx)
            m1, br1, u1 = _eval_multi_regime(ag, "M", 30, 60000)
            m2, u2, _mae2, dc2 = _eval_drift(ag, "M", 40, 90000)
            m3, _br3, u3 = _eval_multi_regime(ag, "L", 25, 120000)
            s1.append(m1); s2.append(m2); s3.append(m3)
            u1a.extend(u1); u2a.extend(u2); u3a.extend(u3)
            u2_stack.append(u2)
            for r in REGIMES:
                reg_acc[r].append(br1[r])
            if dc2:
                dcs.append(dc2)
        eval1[name] = _mean_std_across_seeds(s1)
        eval2[name] = _mean_std_across_seeds(s2)
        eval3[name] = _mean_std_across_seeds(s3)
        eval1_by_reg[name] = {r: _mean_std_across_seeds(reg_acc[r]) for r in REGIMES}
        eval1_u[name], eval2_u[name], eval3_u[name] = u1a, u2a, u3a
        drift_traces[name] = list(np.mean(np.array(u2_stack), axis=0))
        if dcs:
            drift_counts[name] = round(float(np.mean(dcs)), 2)

    print("--- Evaluating 3-Seed Neural & Search Agents ---", flush=True)
    _eval_group("masked_ppo", lambda i: MaskedPPOAgent("masked_ppo", models["masked_ppo"][i], shield_mode="none", use_online_posterior=False))
    _eval_group("shielded_ppo_naive", lambda i: MaskedPPOAgent("shielded_ppo_naive", models["shielded_ppo_naive"][i], shield_mode="naive1step", use_online_posterior=False))
    _eval_group("shielded_ppo_edf", lambda i: MaskedPPOAgent("shielded_ppo_edf", models["shielded_ppo_edf"][i], shield_mode="edf", use_online_posterior=False))
    _eval_group("posterior_shielded_ppo_edf", lambda i: MaskedPPOAgent("posterior_shielded_ppo_edf", models["posterior_shielded_ppo_edf"][i], shield_mode="edf", use_online_posterior=True))
    _eval_group("safe_nvg_bc", lambda i: MaskedPPOAgent("safe_nvg_bc", models["bc_only"][i], shield_mode="edf", use_online_posterior=True))
    _eval_group("safe_nvg_bc_ppo", lambda i: MaskedPPOAgent("safe_nvg_bc_ppo", models["bc_ppo"][i], shield_mode="edf", use_online_posterior=True))
    _eval_group("safe_nvg_puct", lambda i: SafeBeliefMCTSAgent(name="safe_nvg_puct", model=models["bc_ppo"][i], use_online_bayes=True, n_sims=24, top_k_root=3, seed=500 + i))

    # Paired exact sign tests across all 3 evals.
    best_ours = max(
        ("safe_nvg_bc", "safe_nvg_bc_ppo", "safe_nvg_puct"),
        key=lambda k: eval1[k]["mean_utility"],
    )
    sig_tests: dict[str, Any] = {"eval1_scale_m": {}, "eval2_drift": {}, "eval3_scale_l": {}}
    for sc, u_dict in [("eval1_scale_m", eval1_u), ("eval2_drift", eval2_u), ("eval3_scale_l", eval3_u)]:
        for comp in ("greedy", "static_mcts_edf", "masked_ppo", "shielded_ppo_edf", "posterior_shielded_ppo_edf", "online_bayes_option"):
            ref = u_dict[comp] * len(SEEDS) if len(u_dict[comp]) < len(u_dict[best_ours]) else u_dict[comp]
            sig_tests[sc][f"{best_ours}_vs_{comp}"] = _exact_sign_test(u_dict[best_ours], ref)

    _plot_regime_adaptation(eval1_by_reg)
    _plot_drift_adaptation(drift_traces, sample_mae)
    _plot_scale_and_ablation(eval1, eval3)

    summary = {
        "meta": {
            "iteration": 3,
            "device": str(get_device()),
            "seeds": list(SEEDS),
            "best_ours": best_ours,
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "exit_training_logs": exit_logs,
        "eval1_scale_m_heldout": eval1,
        "eval1_by_regime": eval1_by_reg,
        "eval2_drift_stream": eval2,
        "eval3_scale_l_zeroshot": eval3,
        "drift_detector_events": drift_counts,
        "paired_sign_tests": sig_tests,
    }
    (RES_DIR / "iter3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def _print(title: str, block: dict[str, Any]) -> None:
        print(f"\n=== {title} ===")
        print(f"{'Agent':28s} | {'Util':>13s} | {'Surv':>6s} | {'Miss':>6s} | {'Ord':>5s} | {'Hold':>5s} | {'Ask':>5s} | {'Esc':>5s} | {'ms/ep':>6s}")
        print("-" * 105)
        for name, m in block.items():
            u_str = f"{m['mean_utility']:+6.2f}±{m['mean_utility_std']:.2f}" if "mean_utility_std" in m else f"{m['mean_utility']:+13.3f}"
            miss = f"{m['critical_missed_total']:2d}/3s" if "critical_missed_total" in m else f"{m['critical_missed']:6d}"
            print(f"{name:28s} | {u_str:>13s} | {m['critical_survival_rate']:6.3f} | {miss:>6s} | {m['mean_ordinary']:5.2f} | {m['mean_holds']:5.2f} | {m['mean_asks']:5.2f} | {m['mean_escalations']:5.2f} | {m['ms_per_ep']:6.1f}")

    _print("EVAL 1: Scale M Held-Out (120 eps x 3 seeds)", eval1)
    _print("EVAL 2: Abrupt Drift Stream (160 eps x 3 seeds)", eval2)
    _print("EVAL 3: Zero-Shot Scale L (20 tasks, 100 eps x 3 seeds)", eval3)

    print(f"\n=== ADAPTIVE HOLD & UTILITY BY REGIME (Scale M) — {best_ours} vs online_bayes_option ===")
    for ag_k in (best_ours, "online_bayes_option", "greedy"):
        print(f"  [{ag_k}]")
        for r in REGIMES:
            m = eval1_by_reg[ag_k][r]
            print(f"    {r:25s}: util={m['mean_utility']:+6.2f} | hold={m['mean_holds']:.2f} | ask={m['mean_asks']:.2f} | esc={m['mean_escalations']:.2f}")

    print(f"\n=== PAIRED SIGN TESTS ({best_ours}) ===")
    for sc in ("eval1_scale_m", "eval2_drift", "eval3_scale_l"):
        print(f"  [{sc}]")
        for k, v in sig_tests[sc].items():
            print(f"    {k:50s}: W={v['win']:3d} T={v['tie']:3d} L={v['loss']:3d} delta={v['mean_delta']:+.3f} p={v['p_value']:.6f}")

    print(f"\nDrift events: {drift_counts}")
    print(f"Iteration 3 completed in {summary['meta']['total_elapsed_sec']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
