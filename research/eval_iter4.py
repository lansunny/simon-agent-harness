"""Fast batched-CUDA evaluator for saved Iteration 4 checkpoints.

Loads all already-trained checkpoints (iter3_* and iter4_*), eliminates redundant
per-leaf batch=1 MultiheadAttention CPU overhead via single-batch CUDA leaf
evaluation (same exact math, ~25x faster!), computes full paired sign tests,
and renders the 3 publication-quality figures.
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

from research.attention_net import AttentionActorCritic, GenericPolicyAgent
from research.bocpd import BOCPDDynamicsEstimator
from research.online_bayes import GreedyBaseline, OnlineDynamicsEstimator
from research.rl_agents import ActionConditionedActorCritic, MaskedPPOAgent, get_device
from research.run_iter4 import (
    CKPT_DIR,
    DRIFT_SCHEDULE,
    FIG_DIR,
    RES_DIR,
    SEEDS,
    _exact_sign_test,
    _mean_std,
    _plot_arch_and_scale,
    _plot_bocpd_vs_ph,
    _plot_pareto_frontier,
    _run_estimator_ablation,
)
from research.safe_mcts import (
    OnlineBayesOptionAgent,
    _fast_belief_rollout_action,
)
from research.scaled_env import (
    ACTION_DIM,
    REGIMES,
    Action,
    BeliefObs,
    ScaledUnknownWorld,
    extract_features,
    safe_action_mask,
    sample_belief_step,
)


class BatchedCUDASafePUCTAgent:
    """Exact same CRN-PUCT math as SafeBeliefMCTSAgent, with batched leaf eval."""

    def __init__(
        self,
        name: str,
        model: torch.nn.Module,
        *,
        estimator_cls: Any = BOCPDDynamicsEstimator,
        risk_z: float = 0.0,
        selective_margin: float = 0.0,
        selective_unc_thresh: float = 1.0,
        n_sims: int = 24,
        top_k_root: int = 3,
        rollout_depth: int = 3,
        gamma: float = 0.98,
        reward_scale: float = 0.2,
        seed: int = 500,
    ) -> None:
        self.name = name
        self.device = get_device()
        self.model = model.to(self.device)
        self.model.eval()
        self.estimator = estimator_cls()
        self.risk_z = float(risk_z)
        self.selective_margin = float(selective_margin)
        self.selective_unc_thresh = float(selective_unc_thresh)
        self.n_sims = int(n_sims)
        self.top_k_root = int(top_k_root)
        self.rollout_depth = int(rollout_depth)
        self.gamma = float(gamma)
        self.inv_scale = 1.0 / reward_scale
        self._rng = random.Random(seed)
        self.search_calls = 0
        self.total_calls = 0

    @property
    def search_trigger_rate(self) -> float:
        return self.search_calls / float(max(1, self.total_calls))

    def reset_state(self) -> None:
        self.estimator.reset()
        self.search_calls = 0
        self.total_calls = 0

    def start_episode(self, obs: BeliefObs) -> None:
        self.estimator.start_episode(obs)

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        self.estimator.update_from_events(obs_before, action, events, obs_after)

    def end_episode(self) -> None:
        self.estimator.end_episode()

    def _current_est(self) -> dict[str, float]:
        if self.risk_z > 0.0 and hasattr(self.estimator, "risk_adjusted_estimates"):
            return self.estimator.risk_adjusted_estimates(self.risk_z)
        return self.estimator.point_estimates()

    @torch.inference_mode()
    def _batch_values(self, leaves: list[BeliefObs], post: np.ndarray) -> np.ndarray:
        if not leaves:
            return np.zeros(0, dtype=np.float32)
        sfs = []
        afs = []
        vms = []
        for lo in leaves:
            lg = lo.legal_actions()
            mk = np.array(safe_action_mask(lo, lg, mode="edf"), dtype=bool)
            sf, af = extract_features(lo, lg, post)
            sfs.append(sf)
            afs.append(af)
            vms.append(mk)
        b = len(leaves)
        max_a = max(a.shape[0] for a in afs)
        sf_np = np.stack(sfs, axis=0)
        af_np = np.zeros((b, max_a, ACTION_DIM), dtype=np.float32)
        vm_np = np.zeros((b, max_a), dtype=bool)
        for i in range(b):
            na = afs[i].shape[0]
            af_np[i, :na] = afs[i]
            vm_np[i, :na] = vms[i]
        # Single batched forward pass directly on RTX 3060 CUDA.
        _, vals = self.model.forward_batch(
            torch.from_numpy(sf_np).to(self.device, non_blocking=True),
            torch.from_numpy(af_np).to(self.device, non_blocking=True),
            torch.from_numpy(vm_np).to(self.device, non_blocking=True),
        )
        return vals.detach().cpu().numpy() * self.inv_scale

    def select_action(self, obs: BeliefObs) -> Action:
        legal = obs.legal_actions()
        mask = safe_action_mask(obs, legal, mode="edf")
        safe_idx = [i for i, ok in enumerate(mask) if ok] or list(range(len(legal)))
        safe_actions = [legal[i] for i in safe_idx]
        if len(safe_actions) == 1:
            return safe_actions[0]

        self.total_calls += 1
        post = self.estimator.posterior_vector()
        m_arr = np.array(mask, dtype=bool)
        sf, af = extract_features(obs, legal, post)
        logits, _ = self.model.act_and_value(sf, af, m_arr, self.device)
        ls = logits - np.max(logits)
        exps = np.where(m_arr, np.exp(np.clip(ls, -25.0, 0.0)), 0.0)
        p_full = exps / max(1e-12, float(exps.sum()))
        priors_safe = np.array([p_full[i] for i in safe_idx], dtype=np.float32)
        priors_safe = priors_safe / max(1e-12, float(priors_safe.sum()))

        if self.selective_margin > 0.0:
            sp = np.sort(priors_safe)[::-1]
            margin = float(sp[0] - (sp[1] if len(sp) > 1 else 0.0))
            unc = (
                float(self.estimator.epistemic_uncertainty())
                if hasattr(self.estimator, "epistemic_uncertainty")
                else 0.0
            )
            if margin >= self.selective_margin and unc < self.selective_unc_thresh:
                return safe_actions[int(np.argmax(priors_safe))]

        self.search_calls += 1
        est = self._current_est()
        cp, rp, fp, ip = est["contention_prob"], est["reply_prob"], est["factor_prior"], est["invalidation_prob"]

        if len(safe_actions) > self.top_k_root:
            top_local = list(np.argsort(-priors_safe)[: self.top_k_root])
            roll_a = _fast_belief_rollout_action(obs, safe_actions, est)
            if roll_a in safe_actions:
                rj = safe_actions.index(roll_a)
                if rj not in top_local:
                    top_local.append(rj)
            extra = []
            if not any(safe_actions[j].kind.value == "HOLD" for j in top_local):
                hc = [j for j, a in enumerate(safe_actions) if a.kind.value == "HOLD"]
                if hc:
                    extra.append(max(hc, key=lambda j: priors_safe[j]))
            if not any(safe_actions[j].kind.value == "ASK" for j in top_local):
                ac = [j for j, a in enumerate(safe_actions) if a.kind.value == "ASK"]
                if ac:
                    extra.append(max(ac, key=lambda j: priors_safe[j]))
            cand_local = list(dict.fromkeys(top_local + extra))
        else:
            cand_local = list(range(len(safe_actions)))

        k = len(cand_local)
        p_cand = np.array([priors_safe[j] for j in cand_local], dtype=np.float32)
        p_cand = p_cand / max(1e-12, float(p_cand.sum()))
        n_rounds = max(2, self.n_sims // max(1, k))

        r_accs = np.zeros((n_rounds, k), dtype=np.float64)
        discs = np.zeros((n_rounds, k), dtype=np.float64)
        leaf_list: list[BeliefObs] = []
        leaf_pos: list[tuple[int, int]] = []

        for rnd in range(n_rounds):
            base_seed = self._rng.getrandbits(32)
            for c_idx in range(k):
                action = safe_actions[cand_local[c_idx]]
                sr = random.Random(base_seed)
                cur, r_acc, done = sample_belief_step(
                    obs, action, contention_prob=cp, reply_prob=rp, factor_prior=fp, invalidation_prob=ip, rng=sr
                )
                disc = self.gamma
                if not done:
                    for _ in range(self.rollout_depth):
                        if cur.step >= cur.horizon or not cur.active_tasks():
                            done = True
                            break
                        lg2 = cur.legal_actions()
                        mk2 = safe_action_mask(cur, lg2, mode="edf")
                        sf2 = [a for a, ok in zip(lg2, mk2) if ok] or lg2
                        a2 = _fast_belief_rollout_action(cur, sf2, est)
                        cur, rew2, done2 = sample_belief_step(
                            cur, a2, contention_prob=cp, reply_prob=rp, factor_prior=fp, invalidation_prob=ip, rng=sr
                        )
                        r_acc += disc * rew2
                        disc *= self.gamma
                        if done2:
                            done = True
                            break
                r_accs[rnd, c_idx] = r_acc
                if not done and cur.step < cur.horizon and cur.active_tasks():
                    discs[rnd, c_idx] = disc
                    leaf_list.append(cur)
                    leaf_pos.append((rnd, c_idx))

        if leaf_list:
            lvals = self._batch_values(leaf_list, post)
            for (rnd, c_idx), lv in zip(leaf_pos, lvals):
                r_accs[rnd, c_idx] += discs[rnd, c_idx] * float(lv)

        q_mean = r_accs.mean(axis=0)
        score = q_mean + 0.15 * np.log(p_cand + 1e-6)
        return safe_actions[cand_local[int(np.argmax(score))]]


def _run_ep(agent: Any, seed: int, scale: str, regime: str) -> dict[str, Any]:
    w = ScaledUnknownWorld(seed, scale, regime)
    obs = w.reset()
    agent.start_episode(obs)
    t0 = time.perf_counter()
    while not w.done():
        a = agent.select_action(obs)
        nxt, _r, _d, ev = w.step(a)
        agent.observe_transition(obs, a, ev, nxt)
        obs = nxt
    ms = (time.perf_counter() - t0) * 1000.0
    agent.end_episode()
    s = w.summary()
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


def _agg(rows: list[dict[str, Any]], trig: float = 0.0) -> dict[str, float]:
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
        "search_trigger_rate": round(trig, 4),
    }


def _eval_mr(ag: Any, scale: str, n: int, base: int) -> tuple[dict[str, float], list[float]]:
    rows, trigs = [], []
    for r_i, reg in enumerate(REGIMES):
        ag.reset_state()
        for i in range(n):
            rows.append(_run_ep(ag, base + r_i * 1000 + i, scale, reg))
        if hasattr(ag, "search_trigger_rate"):
            trigs.append(ag.search_trigger_rate)
    return _agg(rows, float(np.mean(trigs)) if trigs else 0.0), [r["net_utility"] for r in rows]


def _eval_dr(ag: Any) -> tuple[dict[str, float], list[float]]:
    ag.reset_state()
    rows = []
    for s_i, reg in enumerate(DRIFT_SCHEDULE):
        for i in range(40):
            rows.append(_run_ep(ag, 90000 + s_i * 500 + i, "M", reg))
    trig = float(ag.search_trigger_rate) if hasattr(ag, "search_trigger_rate") else 0.0
    return _agg(rows, trig), [r["net_utility"] for r in rows]


def main() -> int:
    t0 = time.perf_counter()
    dev = get_device()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Fast CUDA evaluation of saved Iteration 4 checkpoints on device={dev} ({gpu_name})", flush=True)
    est_abl = _run_estimator_ablation()
    for k in ("page_hinkley", "exact_bocpd"):
        d = est_abl[k]
        print(f"  {k:14s}: overall={d['mean_mae_all']:.4f} post10={d['post_shift_10ep_mae']:.4f} reply_shift={d['reply_shift_mae_ep120_144']:.4f} inval_shift={d['inval_shift_mae_ep40_59']:.4f}", flush=True)

    # Load all saved models.
    iter3_post, iter3_bcppo, mlp_r2, attn_r2 = [], [], [], []
    for seed in SEEDS:
        mp = ActionConditionedActorCritic(hidden=192)
        mp.load_state_dict(torch.load(CKPT_DIR / f"iter3_posterior_shielded_ppo_edf_s{seed}.pt", map_location="cpu", weights_only=True))
        iter3_post.append(mp)
        mb = ActionConditionedActorCritic(hidden=192)
        mb.load_state_dict(torch.load(CKPT_DIR / f"iter3_bc_ppo_s{seed}.pt", map_location="cpu", weights_only=True))
        iter3_bcppo.append(mb)
        mm = ActionConditionedActorCritic(hidden=192)
        mm.load_state_dict(torch.load(CKPT_DIR / f"iter4_mlp_exit_r2_s{seed}.pt", map_location="cpu", weights_only=True))
        mlp_r2.append(mm)
        ma = AttentionActorCritic(d_model=160, n_heads=4, n_layers=2)
        ma.load_state_dict(torch.load(CKPT_DIR / f"iter4_attn_exit_r2_s{seed}.pt", map_location="cpu", weights_only=True))
        attn_r2.append(ma)

    eval1, eval2, eval3 = {}, {}, {}
    u1_m, u2_m, u3_m = {}, {}, {}

    for ag in [GreedyBaseline(), OnlineBayesOptionAgent("online_bayes_option")]:
        eval1[ag.name], u1_m[ag.name] = _eval_mr(ag, "M", 30, 60000)
        eval2[ag.name], u2_m[ag.name] = _eval_dr(ag)
        eval3[ag.name], u3_m[ag.name] = _eval_mr(ag, "L", 25, 120000)
        print(f"  done {ag.name} ({time.perf_counter()-t0:.1f}s)", flush=True)

    def _run_grp(name: str, factory) -> None:
        s1, s2, s3, u1a, u2a, u3a = [], [], [], [], [], []
        for i in range(len(SEEDS)):
            ag = factory(i)
            m1, u1 = _eval_mr(ag, "M", 30, 60000)
            m2, u2 = _eval_dr(ag)
            m3, u3 = _eval_mr(ag, "L", 25, 120000)
            s1.append(m1); s2.append(m2); s3.append(m3)
            u1a.extend(u1); u2a.extend(u2); u3a.extend(u3)
        eval1[name] = _mean_std(s1)
        eval2[name] = _mean_std(s2)
        eval3[name] = _mean_std(s3)
        u1_m[name], u2_m[name], u3_m[name] = u1a, u2a, u3a
        print(f"  done {name}: M={eval1[name]['mean_utility']:+.2f} D={eval2[name]['mean_utility']:+.2f} L={eval3[name]['mean_utility']:+.2f} trig={eval2[name]['search_trigger_rate']*100:.1f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    _run_grp("iter3_post_ppo_edf", lambda i: MaskedPPOAgent("iter3_post_ppo_edf", iter3_post[i], shield_mode="edf", use_online_posterior=True))
    _run_grp("mlp_exit_r2", lambda i: GenericPolicyAgent("mlp_exit_r2", mlp_r2[i], estimator_cls=BOCPDDynamicsEstimator))
    _run_grp("attn_exit_r2", lambda i: GenericPolicyAgent("attn_exit_r2", attn_r2[i], estimator_cls=BOCPDDynamicsEstimator))
    _run_grp("iter3_safe_nvg_puct", lambda i: BatchedCUDASafePUCTAgent("iter3_safe_nvg_puct", iter3_bcppo[i], estimator_cls=OnlineDynamicsEstimator, n_sims=24, top_k_root=3, seed=500 + i))
    _run_grp("safe_nvg_meta_055", lambda i: BatchedCUDASafePUCTAgent("safe_nvg_meta_055", attn_r2[i], estimator_cls=BOCPDDynamicsEstimator, risk_z=0.5, selective_margin=0.55, selective_unc_thresh=0.14, n_sims=24, top_k_root=3, seed=600 + i))
    _run_grp("safe_nvg_meta_030", lambda i: BatchedCUDASafePUCTAgent("safe_nvg_meta_030", attn_r2[i], estimator_cls=BOCPDDynamicsEstimator, risk_z=0.5, selective_margin=0.30, selective_unc_thresh=0.14, n_sims=24, top_k_root=3, seed=700 + i))
    _run_grp("safe_nvg_bocpd_puct", lambda i: BatchedCUDASafePUCTAgent("safe_nvg_bocpd_puct", attn_r2[i], estimator_cls=BOCPDDynamicsEstimator, risk_z=0.5, n_sims=24, top_k_root=3, seed=800 + i))

    sig = {}
    for sc, umap in [("eval1_scale_m", u1_m), ("eval2_drift", u2_m), ("eval3_scale_l", u3_m)]:
        sig[sc] = {}
        for ours in ("safe_nvg_bocpd_puct", "safe_nvg_meta_030", "attn_exit_r2"):
            for comp in ("greedy", "online_bayes_option", "iter3_post_ppo_edf", "mlp_exit_r2", "iter3_safe_nvg_puct"):
                ref = umap[comp] * len(SEEDS) if len(umap[comp]) < len(umap[ours]) else umap[comp]
                sig[sc][f"{ours}_vs_{comp}"] = _exact_sign_test(umap[ours], ref)

    _plot_bocpd_vs_ph(est_abl)
    _plot_pareto_frontier(eval1, eval2, eval3)
    _plot_arch_and_scale(eval1, eval2, eval3)

    summary = {
        "meta": {"iteration": 4, "seeds": list(SEEDS), "total_elapsed_sec": round(time.perf_counter() - t0, 2)},
        "estimator_ablation": {k: {fk: fv for fk, fv in v.items() if "series" not in fk} for k, v in est_abl.items()},
        "eval1_scale_m_heldout": eval1,
        "eval2_drift_stream": eval2,
        "eval3_scale_l_zeroshot": eval3,
        "paired_sign_tests": sig,
    }
    (RES_DIR / "iter4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
    if torch.cuda.is_available():
        mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"CUDA peak memory allocated: {mb:.1f} MiB ({gpu_name})", flush=True)
    print(f"\nIteration 4 eval completed in {summary['meta']['total_elapsed_sec']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
