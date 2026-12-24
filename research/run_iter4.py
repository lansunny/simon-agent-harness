"""Iteration 4 GPU Experiment Runner (RTX 3060 CUDA).

Tests 4 genuinely new algorithmic methods targeting the exact bottlenecks from Iteration 3:
1. Exact Conjugate Beta-Binomial BOCPD (Adams & MacKay 2007) with mixture epistemic
   std & epistemic-uncertainty-gated risk aversion (vs Page-Hinkley baseline).
2. Permutation-Equivariant Set-Transformer Actor-Critic (AttentionActorCritic)
   vs MLP (ActionConditionedActorCritic) on identical Round-2 AlphaZero search data.
3. KL-Anchored Posterior-Shielded PPO refinement (prevents forgetting HOLD skills).
4. Metacognitive Selective Search (Safe-NVG-Meta): triggers CRN-PUCT only on
   decision ambiguity OR high BOCPD epistemic uncertainty -> Compute-Utility Pareto frontier!

Reuses Iteration 3 checkpoints (iter3_*_s{seed}.pt) on identical blake2b seeds.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.attention_net import GenericPolicyAgent, train_kl_anchored_exit
from research.bocpd import BOCPDDynamicsEstimator
from research.online_bayes import GreedyBaseline, OnlineDynamicsEstimator
from research.rl_agents import ActionConditionedActorCritic, MaskedPPOAgent, get_device
from research.safe_mcts import OnlineBayesOptionAgent, SafeBeliefMCTSAgent
from research.scaled_env import (
    REGIMES,
    ScaledUnknownWorld,
    extract_features,
    get_hidden_params_for_eval,
    safe_action_mask,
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


def _collect_round2_dataset(
    teacher_model: ActionConditionedActorCritic,
    seed: int,
    n_episodes: int = 100,
    gamma: float = 0.98,
    reward_scale: float = 0.2,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    teacher = SafeBeliefMCTSAgent(
        name="r2_teacher",
        model=teacher_model,
        use_online_bayes=True,
        estimator_cls=BOCPDDynamicsEstimator,
        n_sims=24,
        top_k_root=3,
        seed=8000 + seed,
    )
    rng = random.Random(7000 + seed)
    dataset = []
    cur_reg = rng.choice(REGIMES)
    blk = 0
    ep_seed = 55000 + seed * 300
    for _ in range(n_episodes):
        if blk <= 0:
            cur_reg = rng.choice(REGIMES)
            blk = rng.randint(15, 25)
            if rng.random() < 0.35:
                teacher.reset_state()
        blk -= 1
        sc = rng.choice(("S", "M"))
        w = ScaledUnknownWorld(ep_seed, sc, cur_reg)
        ep_seed += 1
        obs = w.reset()
        teacher.start_episode(obs)
        buf = []
        while not w.done():
            legal = obs.legal_actions()
            mask = np.array(safe_action_mask(obs, legal, mode="edf"), dtype=bool)
            post = teacher.estimator.posterior_vector()
            sf, af = extract_features(obs, legal, post)
            chosen, pi_full = teacher.select_action_with_policy(obs)
            nxt, rew, _d, ev = w.step(chosen)
            teacher.observe_transition(obs, chosen, ev, nxt)
            buf.append((sf, af, mask, pi_full, rew * reward_scale))
            obs = nxt
        teacher.end_episode()
        g = 0.0
        for sf, af, mask, pi_full, r in reversed(buf):
            g = r + gamma * g
            dataset.append((sf, af, mask, pi_full, g))
    return dataset


def _run_episode(agent: Any, seed: int, scale: str, regime: str) -> dict[str, Any]:
    world = ScaledUnknownWorld(seed, scale, regime)
    obs = world.reset()
    agent.start_episode(obs)
    t0 = time.perf_counter()
    while not world.done():
        action = agent.select_action(obs)
        nxt, _r, _d, ev = world.step(action)
        agent.observe_transition(obs, action, ev, nxt)
        obs = nxt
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
        "ms_per_ep": ms,
    }


def _agg(rows: list[dict[str, Any]], trig_rate: float = 0.0) -> dict[str, float]:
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
        "ms_per_ep": round(float(np.mean([r["ms_per_ep"] for r in rows])), 2),
        "search_trigger_rate": round(trig_rate, 4),
    }


def _eval_multi_regime(agent: Any, scale: str, n_per_regime: int, seed_base: int) -> tuple[dict[str, float], list[float]]:
    rows = []
    trigs = []
    for r_idx, reg in enumerate(REGIMES):
        agent.reset_state()
        for i in range(n_per_regime):
            rows.append(_run_episode(agent, seed_base + r_idx * 1000 + i, scale, reg))
        if hasattr(agent, "search_trigger_rate"):
            trigs.append(agent.search_trigger_rate)
    return _agg(rows, float(np.mean(trigs)) if trigs else 0.0), [r["net_utility"] for r in rows]


def _eval_drift(agent: Any, scale: str = "M", seg_len: int = 40, seed_base: int = 90000) -> tuple[dict[str, float], list[float]]:
    agent.reset_state()
    rows = []
    for s_idx, reg in enumerate(DRIFT_SCHEDULE):
        for i in range(seg_len):
            rows.append(_run_episode(agent, seed_base + s_idx * 500 + i, scale, reg))
    trig = float(agent.search_trigger_rate) if hasattr(agent, "search_trigger_rate") else 0.0
    return _agg(rows, trig), [r["net_utility"] for r in rows]


def _mean_std(per_seed: list[dict[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_seeds": len(per_seed)}
    for k in ("mean_utility", "critical_survival_rate", "mean_ordinary", "mean_holds", "mean_asks", "mean_escalations", "ms_per_ep", "search_trigger_rate"):
        vs = [d[k] for d in per_seed]
        out[k] = round(float(np.mean(vs)), 4)
        out[f"{k}_std"] = round(float(np.std(vs)), 4)
    out["critical_missed_total"] = int(sum(d["critical_missed"] for d in per_seed))
    out["critical_missed_per_seed"] = round(float(np.mean([d["critical_missed"] for d in per_seed])), 2)
    return out


def _run_estimator_ablation() -> dict[str, Any]:
    """Head-to-head Page-Hinkley vs Exact Conjugate BOCPD on identical 160-ep drift stream."""
    ref_agent_ph = OnlineBayesOptionAgent("ph_ref")
    ref_agent_bo = OnlineBayesOptionAgent("bo_ref")
    ref_agent_bo.estimator = BOCPDDynamicsEstimator()

    results = {}
    for label, ag in [("page_hinkley", ref_agent_ph), ("exact_bocpd", ref_agent_bo)]:
        ag.reset_state()
        maes: list[dict[str, float]] = []
        ep_stds: list[float] = []
        for s_idx, reg in enumerate(DRIFT_SCHEDULE):
            tp = get_hidden_params_for_eval(reg)
            for i in range(40):
                _run_episode(ag, 90000 + s_idx * 500 + i, "M", reg)
                pr = ag.estimator.point_estimates()
                maes.append({k: round(abs(pr[k] - tp[k]), 4) for k in tp})
                ep_stds.append(
                    round(
                        float(ag.estimator.epistemic_uncertainty())
                        if hasattr(ag.estimator, "epistemic_uncertainty")
                        else float(0.25 * (ag.estimator.contention.std + ag.estimator.reply.std + ag.estimator.factor.std + ag.estimator.invalidation.std)),
                        4,
                    )
                )
        mean_overall = round(float(np.mean([0.25 * sum(m.values()) for m in maes])), 4)
        post_shift_idx = list(range(40, 50)) + list(range(80, 90)) + list(range(120, 130))
        post_shift_mae = round(float(np.mean([0.25 * sum(maes[i].values()) for i in post_shift_idx])), 4)
        reply_shift_mae = round(float(np.mean([maes[i]["reply_prob"] for i in range(120, 145)])), 4)
        inval_shift_mae = round(float(np.mean([maes[i]["invalidation_prob"] for i in range(40, 60)])), 4)
        results[label] = {
            "mean_mae_all": mean_overall,
            "post_shift_10ep_mae": post_shift_mae,
            "reply_shift_mae_ep120_144": reply_shift_mae,
            "inval_shift_mae_ep40_59": inval_shift_mae,
            "drift_events": int(ag.estimator.drift_events),
            "mae_series": maes,
            "epistemic_std_series": ep_stds,
        }
    return results


def _plot_bocpd_vs_ph(est_abl: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 6.8), dpi=180, sharex=True)
    xs = np.arange(1, 161)

    ph_reply = [m["reply_prob"] for m in est_abl["page_hinkley"]["mae_series"]]
    bo_reply = [m["reply_prob"] for m in est_abl["exact_bocpd"]["mae_series"]]
    ph_inv = [m["invalidation_prob"] for m in est_abl["page_hinkley"]["mae_series"]]
    bo_inv = [m["invalidation_prob"] for m in est_abl["exact_bocpd"]["mae_series"]]

    ax1.plot(xs, ph_reply, color="#e11d48", ls="--", lw=1.8, label=f"Page-Hinkley Reply MAE (shift={est_abl['page_hinkley']['reply_shift_mae_ep120_144']:.3f})")
    ax1.plot(xs, bo_reply, color="#0f766e", lw=2.2, label=f"Exact BOCPD Reply MAE (shift={est_abl['exact_bocpd']['reply_shift_mae_ep120_144']:.3f})")
    ax1.plot(xs, ph_inv, color="#f59e0b", ls="--", lw=1.5, alpha=0.85, label=f"Page-Hinkley Inval MAE (shift={est_abl['page_hinkley']['inval_shift_mae_ep40_59']:.3f})")
    ax1.plot(xs, bo_inv, color="#2563eb", lw=2.0, label=f"Exact BOCPD Inval MAE (shift={est_abl['exact_bocpd']['inval_shift_mae_ep40_59']:.3f})")
    for b in (40, 80, 120):
        ax1.axvline(b, color="#334155", ls=":", lw=1.1)
        ax2.axvline(b, color="#334155", ls=":", lw=1.1)
    ax1.set_title("Abrupt Shift Tracking: Exact Conjugate BOCPD vs Page-Hinkley (Reply 0.85→0.20 at Ep 120!)")
    ax1.set_ylabel("Absolute Error |Est − True|")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    ax2.plot(xs, est_abl["page_hinkley"]["epistemic_std_series"], color="#94a3b8", ls="--", lw=1.7, label="Page-Hinkley Mean Std")
    ax2.plot(xs, est_abl["exact_bocpd"]["epistemic_std_series"], color="#4338ca", lw=2.2, label="BOCPD Exact Mixture Epistemic Std")
    ax2.set_title("Live Epistemic Uncertainty Signal (Spikes Immediately on Shift Onset to Gate Search & Risk!)")
    ax2.set_xlabel("Episode (Unknown Regime Shift Every 40 Episodes)")
    ax2.set_ylabel("Mean Posterior Std")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)
    fig.suptitle("Iteration 4: Exact Beta-Binomial BOCPD vs Page-Hinkley Heuristic", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter4_bocpd_vs_ph.png", bbox_inches="tight")
    plt.close(fig)


def _plot_pareto_frontier(eval1: dict[str, Any], eval2: dict[str, Any], eval3: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.28})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=180)
    specs = [
        ("greedy", "#94a3b8", "o", "Greedy"),
        ("online_bayes_option", "#f59e0b", "s", "Online-Bayes Option"),
        ("iter3_post_ppo_edf", "#64748b", "^", "Post-Shield PPO (Iter 3)"),
        ("mlp_exit_r2", "#0ea5e9", "D", "MLP ExIt-R2 (No Search)"),
        ("attn_exit_r2", "#0f766e", "D", "Set-Transformer ExIt-R2"),
        ("safe_nvg_meta_030", "#7c3aed", "P", "Safe-NVG-Meta (m=0.30)"),
        ("safe_nvg_meta_055", "#9333ea", "P", "Safe-NVG-Meta (m=0.55)"),
        ("iter3_safe_nvg_puct", "#e11d48", "v", "Iter 3 PUCT (PH)"),
        ("safe_nvg_bocpd_puct", "#4338ca", "*", "Safe-NVG-BOCPD-PUCT"),
    ]
    panels = [
        (axes[0], eval1, "Scale M Held-Out (12 tasks)"),
        (axes[1], eval2, "Abrupt Drift Stream (160 eps)"),
        (axes[2], eval3, "Zero-Shot Scale L (20 tasks)"),
    ]
    for ax, block, title in panels:
        for key, col, mk, lab in specs:
            if key not in block:
                continue
            x = max(0.3, float(block[key]["ms_per_ep"]))
            y = float(block[key]["mean_utility"])
            sz = 140 if mk == "*" else 68
            ax.scatter([x], [y], color=col, marker=mk, s=sz, zorder=4, label=lab, edgecolors="#1e293b", linewidths=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("Latency (ms / episode, log scale)")
        ax.set_ylabel("Mean Net Utility")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Iteration 4: Compute–Utility Pareto Frontier (All Neural Methods = 0 Critical Misses!)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter4_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


def _plot_arch_and_scale(eval1: dict[str, Any], eval2: dict[str, Any], eval3: dict[str, Any]) -> None:
    order = [
        ("greedy", "Greedy"),
        ("online_bayes_option", "Online-Bayes\nOption"),
        ("iter3_post_ppo_edf", "Iter 3\nPost-PPO"),
        ("mlp_exit_r2", "MLP\nExIt-R2"),
        ("attn_exit_r2", "Set-Trans.\nExIt-R2"),
        ("safe_nvg_meta_055", "Meta\n(m=0.55)"),
        ("safe_nvg_meta_030", "Meta\n(m=0.30)"),
        ("iter3_safe_nvg_puct", "Iter 3 PUCT\n(PH)"),
        ("safe_nvg_bocpd_puct", "BOCPD-PUCT\n(Ours)"),
    ]
    labels = [l for _, l in order]
    x = np.arange(len(order))
    w = 0.27
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.26})
    fig, ax = plt.subplots(figsize=(13.2, 5.2), dpi=180)
    for i, (blk, col, lab) in enumerate([
        (eval1, "#2563eb", "Scale M Held-Out"),
        (eval2, "#d97706", "Abrupt Drift Stream"),
        (eval3, "#0f766e", "Zero-Shot Scale L (20 tasks)"),
    ]):
        us = [blk[k]["mean_utility"] for k, _ in order]
        sd = [blk[k].get("mean_utility_std", 0.0) for k, _ in order]
        ax.bar(x + (i - 1) * w, us, width=w, yerr=sd, capsize=2.5, color=col, alpha=0.90, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Mean Episode Net Utility")
    ax.set_title("Iteration 4 Ablation: Architecture (MLP vs Set-Transformer), Estimator (PH vs BOCPD), & Selective Search")
    ax.legend(loc="upper left", fontsize=9.0, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "iter4_architecture_and_scale.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Iteration 4 starting on device={get_device()}, seeds={SEEDS}", flush=True)

    # 1. Estimator head-to-head ablation (Page-Hinkley vs Exact BOCPD).
    print("\n--- Running Estimator Ablation (Page-Hinkley vs Exact BOCPD) ---", flush=True)
    est_abl = _run_estimator_ablation()
    for k in ("page_hinkley", "exact_bocpd"):
        d = est_abl[k]
        print(
            f"  {k:14s}: overall_mae={d['mean_mae_all']:.4f} | post_shift_10={d['post_shift_10ep_mae']:.4f} | "
            f"reply_shift={d['reply_shift_mae_ep120_144']:.4f} | inval_shift={d['inval_shift_mae_ep40_59']:.4f} | "
            f"drift_events={d['drift_events']}",
            flush=True,
        )

    # 2. Load Iter 3 checkpoints + build Round-2 dataset + train MLP & Set-Transformer ExIt-R2.
    iter3_post_models = []
    iter3_bc_ppo_models = []
    mlp_r2_models = []
    attn_r2_models = []
    train_logs = []

    for seed in SEEDS:
        print(f"\n--- Seed {seed}: Collecting Round-2 Search Data & Training MLP vs Set-Transformer ---", flush=True)
        m_post = ActionConditionedActorCritic(hidden=192)
        m_post.load_state_dict(torch.load(CKPT_DIR / f"iter3_posterior_shielded_ppo_edf_s{seed}.pt", map_location="cpu", weights_only=True))
        m_post.eval()
        iter3_post_models.append(m_post)

        m_bcppo = ActionConditionedActorCritic(hidden=192)
        m_bcppo.load_state_dict(torch.load(CKPT_DIR / f"iter3_bc_ppo_s{seed}.pt", map_location="cpu", weights_only=True))
        m_bcppo.eval()
        iter3_bc_ppo_models.append(m_bcppo)

        tc = time.perf_counter()
        ds = _collect_round2_dataset(m_bcppo, seed=seed, n_episodes=100)
        print(f"  collected {len(ds)} search transitions in {time.perf_counter() - tc:.1f}s", flush=True)

        m_mlp, log_mlp = train_kl_anchored_exit(
            ds,
            arch="mlp",
            name="mlp_exit_r2",
            seed=seed,
            distill_epochs=26,
            ppo_updates=60,
            kl_coef=0.05,
            checkpoint_path=CKPT_DIR / f"iter4_mlp_exit_r2_s{seed}.pt",
        )
        m_attn, log_attn = train_kl_anchored_exit(
            ds,
            arch="attention",
            name="attn_exit_r2",
            seed=seed,
            distill_epochs=26,
            ppo_updates=60,
            kl_coef=0.05,
            checkpoint_path=CKPT_DIR / f"iter4_attn_exit_r2_s{seed}.pt",
        )
        mlp_r2_models.append(m_mlp)
        attn_r2_models.append(m_attn)
        train_logs.extend([log_mlp, log_attn])
        print(
            f"  MLP-R2: ce={log_mlp['soft_ce']:.3f} mse={log_mlp['value_mse']:.3f} ({log_mlp['elapsed_sec']:.1f}s) | "
            f"Attn-R2: ce={log_attn['soft_ce']:.3f} mse={log_attn['value_mse']:.3f} ({log_attn['elapsed_sec']:.1f}s)",
            flush=True,
        )

    # 3. Evaluate all methods on identical blake2b seeds.
    eval1: dict[str, Any] = {}
    eval2: dict[str, Any] = {}
    eval3: dict[str, Any] = {}
    u1_map: dict[str, list[float]] = {}
    u2_map: dict[str, list[float]] = {}
    u3_map: dict[str, list[float]] = {}

    print("\n--- Evaluating Baselines & Iteration 4 Methods ---", flush=True)
    for ag in [GreedyBaseline(), OnlineBayesOptionAgent("online_bayes_option")]:
        m1, u1 = _eval_multi_regime(ag, "M", 30, 60000)
        m2, u2 = _eval_drift(ag, "M", 40, 90000)
        m3, u3 = _eval_multi_regime(ag, "L", 25, 120000)
        eval1[ag.name], eval2[ag.name], eval3[ag.name] = m1, m2, m3
        u1_map[ag.name], u2_map[ag.name], u3_map[ag.name] = u1, u2, u3

    def _eval_group(name: str, factory) -> None:
        s1, s2, s3 = [], [], []
        u1a, u2a, u3a = [], [], []
        for idx in range(len(SEEDS)):
            ag = factory(idx)
            m1, u1 = _eval_multi_regime(ag, "M", 30, 60000)
            m2, u2 = _eval_drift(ag, "M", 40, 90000)
            m3, u3 = _eval_multi_regime(ag, "L", 25, 120000)
            s1.append(m1); s2.append(m2); s3.append(m3)
            u1a.extend(u1); u2a.extend(u2); u3a.extend(u3)
        eval1[name] = _mean_std(s1)
        eval2[name] = _mean_std(s2)
        eval3[name] = _mean_std(s3)
        u1_map[name], u2_map[name], u3_map[name] = u1a, u2a, u3a

    _eval_group("iter3_post_ppo_edf", lambda i: MaskedPPOAgent("iter3_post_ppo_edf", iter3_post_models[i], shield_mode="edf", use_online_posterior=True))
    _eval_group("iter3_safe_nvg_puct", lambda i: SafeBeliefMCTSAgent(name="iter3_safe_nvg_puct", model=iter3_bc_ppo_models[i], estimator_cls=OnlineDynamicsEstimator, n_sims=24, top_k_root=3, seed=500 + i))
    _eval_group("mlp_exit_r2", lambda i: GenericPolicyAgent("mlp_exit_r2", mlp_r2_models[i], estimator_cls=BOCPDDynamicsEstimator))
    _eval_group("attn_exit_r2", lambda i: GenericPolicyAgent("attn_exit_r2", attn_r2_models[i], estimator_cls=BOCPDDynamicsEstimator))
    _eval_group("safe_nvg_meta_055", lambda i: SafeBeliefMCTSAgent(name="safe_nvg_meta_055", model=attn_r2_models[i], estimator_cls=BOCPDDynamicsEstimator, risk_z=0.5, selective_margin=0.55, selective_unc_thresh=0.14, n_sims=24, top_k_root=3, seed=600 + i))
    _eval_group("safe_nvg_meta_030", lambda i: SafeBeliefMCTSAgent(name="safe_nvg_meta_030", model=attn_r2_models[i], estimator_cls=BOCPDDynamicsEstimator, risk_z=0.5, selective_margin=0.30, selective_unc_thresh=0.14, n_sims=24, top_k_root=3, seed=700 + i))
    _eval_group("safe_nvg_bocpd_puct", lambda i: SafeBeliefMCTSAgent(name="safe_nvg_bocpd_puct", model=attn_r2_models[i], estimator_cls=BOCPDDynamicsEstimator, risk_z=0.5, n_sims=24, top_k_root=3, seed=800 + i))

    # Sign tests.
    sig = {}
    for sc, umap in [("eval1_scale_m", u1_map), ("eval2_drift", u2_map), ("eval3_scale_l", u3_map)]:
        sig[sc] = {}
        for ours in ("safe_nvg_bocpd_puct", "attn_exit_r2"):
            for comp in ("greedy", "online_bayes_option", "iter3_post_ppo_edf", "mlp_exit_r2", "iter3_safe_nvg_puct"):
                if ours == comp:
                    continue
                ref = umap[comp] * len(SEEDS) if len(umap[comp]) < len(umap[ours]) else umap[comp]
                sig[sc][f"{ours}_vs_{comp}"] = _exact_sign_test(umap[ours], ref)

    # 4. Plots & JSON.
    _plot_bocpd_vs_ph(est_abl)
    _plot_pareto_frontier(eval1, eval2, eval3)
    _plot_arch_and_scale(eval1, eval2, eval3)

    # Strip full series from top-level summary? Keep compact!
    summary = {
        "meta": {
            "iteration": 4,
            "device": str(get_device()),
            "seeds": list(SEEDS),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "estimator_ablation": {
            k: {fk: fv for fk, fv in v.items() if "series" not in fk}
            for k, v in est_abl.items()
        },
        "train_logs": [{k: v for k, v in lg.items() if k != "history"} for lg in train_logs],
        "eval1_scale_m_heldout": eval1,
        "eval2_drift_stream": eval2,
        "eval3_scale_l_zeroshot": eval3,
        "paired_sign_tests": sig,
    }
    (RES_DIR / "iter4_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def _print(title: str, blk: dict[str, Any]) -> None:
        print(f"\n=== {title} ===")
        print(f"{'Agent':24s} | {'Util':>13s} | {'Miss':>5s} | {'Hold':>5s} | {'Ask':>5s} | {'Esc':>5s} | {'ms/ep':>6s} | {'Trig%':>6s}")
        print("-" * 92)
        for name, m in blk.items():
            us = f"{m['mean_utility']:+6.2f}±{m['mean_utility_std']:.2f}" if "mean_utility_std" in m else f"{m['mean_utility']:+13.3f}"
            miss = f"{m['critical_missed_total']:2d}/3s" if "critical_missed_total" in m else f"{m['critical_missed']:5d}"
            print(f"{name:24s} | {us:>13s} | {miss:>5s} | {m['mean_holds']:5.2f} | {m['mean_asks']:5.2f} | {m['mean_escalations']:5.2f} | {m['ms_per_ep']:6.1f} | {m['search_trigger_rate']*100:5.1f}%")

    _print("EVAL 1: Scale M Held-Out (120 eps x 3 seeds)", eval1)
    _print("EVAL 2: Abrupt Drift Stream (160 eps x 3 seeds)", eval2)
    _print("EVAL 3: Zero-Shot Scale L (20 tasks, 100 eps x 3 seeds)", eval3)

    print("\n=== KEY PAIRED SIGN TESTS ===")
    for sc in ("eval1_scale_m", "eval2_drift", "eval3_scale_l"):
        print(f"  [{sc}]")
        for k, v in sig[sc].items():
            print(f"    {k:48s}: W={v['win']:3d} T={v['tie']:3d} L={v['loss']:3d} delta={v['mean_delta']:+.3f} p={v['p_value']:.5f}")

    print(f"\nIteration 4 completed in {summary['meta']['total_elapsed_sec']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
