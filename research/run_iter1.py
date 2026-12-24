"""Iteration 1 GPU experiment runner for ScaledUnknownWorld.

Trains 3 PyTorch PPO actor-critic models on RTX 3060 CUDA:
- masked_ppo: pure Deep RL (no shield, no online belief)
- shielded_ppo: Safe RL (worst-case survival shield, no online belief)
- posterior_shielded_ppo: Belief-conditioned Safe RL (shield + online Bayes posterior)

Then evaluates 8 agents on 3 strictly held-out benchmarks:
- Eval 1: Multi-Regime Held-Out (Scale M, 12 tasks, 4 regimes x 30 seq eps = 120 eps)
- Eval 2: Abrupt Non-Stationary Drift Stream (Scale M, 160 continuous eps, 4 shifts)
- Eval 3: Zero-Shot Scale Generalization (Scale L, 20 tasks, 4 regimes x 20 seq eps = 80 eps)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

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


def _run_episode(agent: Any, seed: int, scale: str, regime: str) -> dict[str, Any]:
    world = ScaledUnknownWorld(seed, scale, regime)
    obs = world.reset()
    agent.start_episode(obs)
    nodes: list[int] = []
    while not world.done():
        action = agent.select_action(obs)
        if hasattr(agent, "last_nodes"):
            nodes.append(int(agent.last_nodes))
        next_obs, _reward, _done, events = world.step(action)
        agent.observe_transition(obs, action, events, next_obs)
        obs = next_obs
    agent.end_episode()
    s = world.summary()
    return {
        "seed": s.seed,
        "scale": s.scale,
        "regime": s.regime,
        "net_utility": s.net_utility,
        "critical_total": s.critical_total,
        "critical_survived": s.critical_survived,
        "critical_missed": s.critical_missed,
        "ordinary_completed": s.ordinary_completed,
        "holds_acquired": s.holds_acquired,
        "asks_sent": s.asks_sent,
        "escalations": s.escalations,
        "invalid_commits": s.invalid_commits,
        "invalidated_rollbacks": s.invalidated_rollbacks,
        "mean_nodes": float(np.mean(nodes)) if nodes else 0.0,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    crit_tot = sum(r["critical_total"] for r in rows)
    crit_surv = sum(r["critical_survived"] for r in rows)
    return {
        "n": len(rows),
        "mean_utility": round(float(np.mean([r["net_utility"] for r in rows])), 4),
        "std_utility": round(float(np.std([r["net_utility"] for r in rows])), 4),
        "critical_survival_rate": round(crit_surv / float(max(1, crit_tot)), 4),
        "critical_missed": int(sum(r["critical_missed"] for r in rows)),
        "mean_ordinary": round(float(np.mean([r["ordinary_completed"] for r in rows])), 4),
        "mean_holds": round(float(np.mean([r["holds_acquired"] for r in rows])), 4),
        "mean_asks": round(float(np.mean([r["asks_sent"] for r in rows])), 4),
        "mean_escalations": round(float(np.mean([r["escalations"] for r in rows])), 4),
        "mean_rollbacks": round(float(np.mean([r["invalidated_rollbacks"] for r in rows])), 4),
        "mean_nodes": round(float(np.mean([r["mean_nodes"] for r in rows])), 2),
    }


def _estimator_mae(est: OnlineDynamicsEstimator, regime: str) -> dict[str, float]:
    true_p = get_hidden_params_for_eval(regime)
    pred = est.point_estimates()
    return {k: round(abs(pred[k] - true_p[k]), 4) for k in true_p}


def _eval_multi_regime(
    agents: list[Any],
    *,
    scale: str,
    n_per_regime: int,
    seed_base: int,
    warmup_skip: int = 10,
) -> dict[str, Any]:
    out: dict[str, Any] = {"overall": {}, "post_warmup": {}, "by_regime": {}, "estimator_mae": {}}
    for agent in agents:
        all_rows: list[dict[str, Any]] = []
        post_rows: list[dict[str, Any]] = []
        by_reg: dict[str, Any] = {}
        maes: dict[str, Any] = {}
        for r_idx, regime in enumerate(REGIMES):
            agent.reset_state()
            reg_rows = []
            for i in range(n_per_regime):
                seed = seed_base + r_idx * 1000 + i
                reg_rows.append(_run_episode(agent, seed, scale, regime))
            all_rows.extend(reg_rows)
            post_rows.extend(reg_rows[warmup_skip:])
            by_reg[regime] = {
                "all": _agg(reg_rows),
                "post_warmup": _agg(reg_rows[warmup_skip:]),
            }
            if hasattr(agent, "estimator") and isinstance(agent.estimator, OnlineDynamicsEstimator):
                maes[regime] = _estimator_mae(agent.estimator, regime)
        out["overall"][agent.name] = _agg(all_rows)
        out["post_warmup"][agent.name] = _agg(post_rows)
        out["by_regime"][agent.name] = by_reg
        if maes:
            out["estimator_mae"][agent.name] = maes
    return out


def _eval_drift_stream(
    agents: list[Any],
    *,
    scale: str = "M",
    seg_len: int = 40,
    seed_base: int = 90000,
) -> dict[str, Any]:
    schedule = (
        "high_contention_hold",
        "high_invalidation_shift",
        "quiet_low_contention",
        "silent_adversarial",
    )
    out: dict[str, Any] = {"overall": {}, "segments": {}, "drift_events": {}, "estimator_mae_end": {}}
    for agent in agents:
        agent.reset_state()
        all_rows: list[dict[str, Any]] = []
        seg_out: dict[str, Any] = {}
        end_maes: dict[str, Any] = {}
        for s_idx, regime in enumerate(schedule):
            rows = []
            for i in range(seg_len):
                seed = seed_base + s_idx * 500 + i
                rows.append(_run_episode(agent, seed, scale, regime))
            all_rows.extend(rows)
            seg_out[f"{s_idx}_{regime}"] = {
                "all": _agg(rows),
                "first_10": _agg(rows[:10]),
                "last_20": _agg(rows[-20:]),
            }
            if hasattr(agent, "estimator") and isinstance(agent.estimator, OnlineDynamicsEstimator):
                end_maes[f"{s_idx}_{regime}"] = _estimator_mae(agent.estimator, regime)
        out["overall"][agent.name] = _agg(all_rows)
        out["segments"][agent.name] = seg_out
        if hasattr(agent, "estimator") and isinstance(agent.estimator, OnlineDynamicsEstimator):
            out["drift_events"][agent.name] = int(agent.estimator.drift_events)
            out["estimator_mae_end"][agent.name] = end_maes
    return out


def _print_table(title: str, block: dict[str, dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Agent':26s} | {'Util':>7s} | {'Surv':>6s} | {'Miss':>4s} | "
        f"{'Ord':>5s} | {'Hold':>5s} | {'Ask':>5s} | {'Esc':>5s} | {'Roll':>4s} | {'Nodes':>5s}"
    )
    print("-" * 98)
    for name, m in block.items():
        print(
            f"{name:26s} | {m['mean_utility']:+7.3f} | {m['critical_survival_rate']:6.3f} | "
            f"{m['critical_missed']:4d} | {m['mean_ordinary']:5.2f} | {m['mean_holds']:5.2f} | "
            f"{m['mean_asks']:5.2f} | {m['mean_escalations']:5.2f} | {m['mean_rollbacks']:4.2f} | "
            f"{m['mean_nodes']:5.1f}"
        )


def main() -> int:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running Iteration 1 on device={get_device()}", flush=True)

    t_start = time.perf_counter()
    # Train 3 neural policies on GPU (S/M mixed scales, disjoint seeds).
    m_masked, c_masked = train_ppo(
        name="masked_ppo",
        use_shield=False,
        use_online_posterior=False,
        num_updates=120,
        episodes_per_update=8,
        seed=101,
        checkpoint_path=CKPT_DIR / "iter1_masked_ppo.pt",
    )
    m_shield, c_shield = train_ppo(
        name="shielded_ppo",
        use_shield=True,
        use_online_posterior=False,
        num_updates=120,
        episodes_per_update=8,
        seed=202,
        checkpoint_path=CKPT_DIR / "iter1_shielded_ppo.pt",
    )
    m_post, c_post = train_ppo(
        name="posterior_shielded_ppo",
        use_shield=True,
        use_online_posterior=True,
        num_updates=120,
        episodes_per_update=8,
        seed=303,
        checkpoint_path=CKPT_DIR / "iter1_posterior_shielded_ppo.pt",
    )

    curves = {
        "masked_ppo": c_masked,
        "shielded_ppo": c_shield,
        "posterior_shielded_ppo": c_post,
    }
    (RES_DIR / "iter1_training_curves.json").write_text(
        json.dumps(curves, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    agents = [
        GreedyBaseline(),
        SingleStepVoiBaseline(),
        StaticLookaheadBaseline(depth=2, top_k=6, node_budget=28),
        OnlineBayesLookaheadAgent(depth=2, top_k=6, node_budget=28),
        MaskedPPOAgent("masked_ppo", m_masked, use_shield=False, use_online_posterior=False),
        MaskedPPOAgent("shielded_ppo", m_shield, use_shield=True, use_online_posterior=False),
        MaskedPPOAgent(
            "posterior_shielded_ppo",
            m_post,
            use_shield=True,
            use_online_posterior=True,
        ),
        SafeNeuralLookaheadAgent(m_post, depth=2, top_k=5, node_budget=24),
    ]

    print("\n--- Running Eval 1: Multi-Regime Held-Out (Scale M, 120 eps) ---", flush=True)
    eval1 = _eval_multi_regime(agents, scale="M", n_per_regime=30, seed_base=60000, warmup_skip=10)

    print("--- Running Eval 2: Abrupt Non-Stationary Drift Stream (Scale M, 160 eps) ---", flush=True)
    eval2 = _eval_drift_stream(agents, scale="M", seg_len=40, seed_base=90000)

    print("--- Running Eval 3: Zero-Shot Scale Generalization (Scale L, 80 eps) ---", flush=True)
    eval3 = _eval_multi_regime(agents, scale="L", n_per_regime=20, seed_base=120000, warmup_skip=5)

    summary = {
        "meta": {
            "iteration": 1,
            "device": str(get_device()),
            "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
            "train_episodes_per_model": 120 * 8,
            "regimes": list(REGIMES),
        },
        "eval1_scale_m_heldout": eval1,
        "eval2_drift_stream": eval2,
        "eval3_scale_l_zeroshot": eval3,
    }
    (RES_DIR / "iter1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    _print_table("EVAL 1: Scale M Held-Out (Overall, 120 eps)", eval1["overall"])
    _print_table("EVAL 1b: Scale M Held-Out (Post-Warmup last 20/regime)", eval1["post_warmup"])
    _print_table("EVAL 2: Abrupt Drift Stream (Scale M, 160 eps)", eval2["overall"])
    _print_table("EVAL 3: Zero-Shot Scale L (20 tasks, 80 eps)", eval3["overall"])

    print("\n=== ONLINE ESTIMATOR MAE (Eval 1 end of 30-ep block) ===")
    for reg, mae in eval1["estimator_mae"].get("safe_nvg", {}).items():
        print(f"  {reg:25s}: {mae}")
    print("\n=== DRIFT DETECTOR EVENTS (Eval 2) ===")
    print(" ", eval2["drift_events"])
    for seg, mae in eval2["estimator_mae_end"].get("safe_nvg", {}).items():
        print(f"  {seg:27s}: {mae}")

    print(f"\nIteration 1 done in {summary['meta']['total_elapsed_sec']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
