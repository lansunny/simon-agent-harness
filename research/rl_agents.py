"""PyTorch RTX 3060 RL agents, Safe-NVG, and Expert-Iteration (Safe-NVG-ExIt).

Supports shield ablations (``none``, ``naive1step``, ``edf``), multi-seed GPU
PPO training with cosine LR scheduling, and search-to-policy/value distillation.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .online_bayes import OnlineDynamicsEstimator
from .scaled_env import (
    ACTION_DIM,
    REGIMES,
    STATE_DIM,
    Action,
    BeliefObs,
    ScaledUnknownWorld,
    extract_features,
    safe_action_mask,
    simulate_action_belief,
)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ActionConditionedActorCritic(nn.Module):
    """Variable-action-count actor-critic with pairwise state-action interaction."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden: int = 192,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.action_enc = nn.Sequential(
            nn.Linear(action_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward_batch(
        self,
        state_feats: torch.Tensor,
        action_feats: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_s = self.state_enc(state_feats)
        h_a = self.action_enc(action_feats)
        h_s_exp = h_s.unsqueeze(1).expand_as(h_a)
        inter = torch.cat([h_s_exp, h_a, h_s_exp * h_a], dim=-1)
        logits = self.actor_head(inter).squeeze(-1)
        logits = logits.masked_fill(~valid_mask, -1e9)

        m = valid_mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp_min(1.0)
        a_ctx = (h_a * m).sum(dim=1) / denom
        v_in = torch.cat([h_s, a_ctx], dim=-1)
        values = self.value_head(v_in).squeeze(-1)
        return logits, values

    @torch.no_grad()
    def act_and_value(
        self,
        state_feat: np.ndarray,
        action_feats: np.ndarray,
        mask: np.ndarray,
        device: torch.device,
    ) -> tuple[np.ndarray, float]:
        sf = torch.from_numpy(state_feat).unsqueeze(0).to(device)
        af = torch.from_numpy(action_feats).unsqueeze(0).to(device)
        vm = torch.from_numpy(mask).unsqueeze(0).to(device)
        logits, val = self.forward_batch(sf, af, vm)
        return logits[0].detach().cpu().numpy(), float(val[0].item())


@dataclass
class _Transition:
    state_feat: np.ndarray
    action_feats: np.ndarray
    mask: np.ndarray
    action_idx: int
    logp: float
    value: float
    reward: float
    done: bool


def _pad_and_stack(
    batch: list[_Transition],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(batch)
    max_a = max(t.action_feats.shape[0] for t in batch)
    sf = np.stack([t.state_feat for t in batch], axis=0)
    af = np.zeros((b, max_a, ACTION_DIM), dtype=np.float32)
    vm = np.zeros((b, max_a), dtype=bool)
    act_idx = np.zeros(b, dtype=np.int64)
    old_logp = np.zeros(b, dtype=np.float32)
    for i, t in enumerate(batch):
        na = t.action_feats.shape[0]
        af[i, :na] = t.action_feats
        vm[i, :na] = t.mask
        act_idx[i] = t.action_idx
        old_logp[i] = t.logp
    return (
        torch.from_numpy(sf).to(device),
        torch.from_numpy(af).to(device),
        torch.from_numpy(vm).to(device),
        torch.from_numpy(act_idx).to(device),
        torch.from_numpy(old_logp).to(device),
    )


def _compute_gae(
    transitions: list[_Transition],
    gamma: float = 0.98,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(transitions)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        tr = transitions[t]
        next_val = 0.0 if (tr.done or t == n - 1) else transitions[t + 1].value
        delta = tr.reward + gamma * next_val * (0.0 if tr.done else 1.0) - tr.value
        last_gae = delta + gamma * lam * (0.0 if tr.done else 1.0) * last_gae
        adv[t] = last_gae
    ret = adv + np.array([tr.value for tr in transitions], dtype=np.float32)
    return adv, ret


def train_ppo(
    *,
    name: str,
    shield_mode: str = "edf",
    use_online_posterior: bool = False,
    num_updates: int = 200,
    episodes_per_update: int = 10,
    ppo_epochs: int = 4,
    minibatch_size: int = 64,
    lr: float = 4e-4,
    gamma: float = 0.98,
    lam: float = 0.95,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.015,
    value_coef: float = 0.5,
    reward_scale: float = 0.2,
    hidden: int = 192,
    seed: int = 101,
    train_scales: tuple[str, ...] = ("S", "M"),
    checkpoint_path: Path | None = None,
    quiet: bool = False,
) -> tuple[ActionConditionedActorCritic, dict[str, Any]]:
    """Train an ActionConditionedActorCritic with clipped PPO on GPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = get_device()
    model = ActionConditionedActorCritic(hidden=hidden).to(device)
    cpu_device = torch.device("cpu")
    rollout_model = ActionConditionedActorCritic(hidden=hidden).to(cpu_device)
    rollout_model.load_state_dict(model.state_dict())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_updates, eta_min=lr * 0.1
    )
    rng = random.Random(seed + 77)
    ep_seed_counter = 10000 + seed * 1000

    estimator = OnlineDynamicsEstimator()
    current_regime = rng.choice(REGIMES)
    block_left = 0

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for upd in range(1, num_updates + 1):
        transitions: list[_Transition] = []
        ep_utils: list[float] = []
        ep_surv: list[float] = []
        ep_holds: list[float] = []

        rollout_model.load_state_dict(model.state_dict())
        rollout_model.eval()

        for _ in range(episodes_per_update):
            if block_left <= 0:
                current_regime = rng.choice(REGIMES)
                block_left = rng.randint(15, 28)
                if rng.random() < 0.35:
                    estimator.reset()
            block_left -= 1
            scale = rng.choice(train_scales)
            ep_seed = ep_seed_counter
            ep_seed_counter += 1
            world = ScaledUnknownWorld(ep_seed, scale, current_regime)
            obs = world.reset()
            if use_online_posterior:
                estimator.start_episode(obs)

            while not world.done():
                legal = obs.legal_actions()
                mask = np.array(
                    safe_action_mask(obs, legal, mode=shield_mode), dtype=bool
                )
                post = estimator.posterior_vector() if use_online_posterior else None
                sf, af = extract_features(obs, legal, post)

                logits_np, val = rollout_model.act_and_value(sf, af, mask, cpu_device)
                l_shift = logits_np - np.max(logits_np)
                exps = np.where(mask, np.exp(np.clip(l_shift, -30.0, 0.0)), 0.0)
                probs = exps / max(1e-12, float(exps.sum()))
                act_idx = int(np.random.choice(len(legal), p=probs))
                logp = float(math.log(max(1e-12, float(probs[act_idx]))))

                action = legal[act_idx]
                next_obs, reward, done, events = world.step(action)
                if use_online_posterior:
                    estimator.update_from_events(obs, action, events, next_obs)

                transitions.append(
                    _Transition(
                        state_feat=sf,
                        action_feats=af,
                        mask=mask,
                        action_idx=act_idx,
                        logp=logp,
                        value=val,
                        reward=reward * reward_scale,
                        done=done,
                    )
                )
                obs = next_obs

            if use_online_posterior:
                estimator.end_episode()
            s = world.summary()
            ep_utils.append(s.net_utility)
            ep_surv.append(s.critical_survived / float(max(1, s.critical_total)))
            ep_holds.append(float(s.holds_acquired))

        adv_np, ret_np = _compute_gae(transitions, gamma=gamma, lam=lam)
        adv_std = float(adv_np.std())
        if adv_std > 1e-6:
            adv_np = (adv_np - float(adv_np.mean())) / (adv_std + 1e-8)

        n_tr = len(transitions)
        indices = list(range(n_tr))
        model.train()
        p_losses: list[float] = []
        v_losses: list[float] = []
        ents: list[float] = []

        for _ in range(ppo_epochs):
            rng.shuffle(indices)
            for start in range(0, n_tr, minibatch_size):
                mb_idx = indices[start : start + minibatch_size]
                mb = [transitions[i] for i in mb_idx]
                sf_t, af_t, vm_t, act_t, old_lp_t = _pad_and_stack(mb, device)
                adv_t = torch.from_numpy(adv_np[mb_idx]).to(device)
                ret_t = torch.from_numpy(ret_np[mb_idx]).to(device)

                logits, values = model.forward_batch(sf_t, af_t, vm_t)
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                cur_lp = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)

                ratio = torch.exp((cur_lp - old_lp_t).clamp(-10.0, 10.0))
                surr1 = ratio * adv_t
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values, ret_t)
                entropy = -(probs * log_probs.clamp_min(-30.0)).sum(dim=-1).mean()

                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                ents.append(float(entropy.item()))

        scheduler.step()
        history.append(
            {
                "update": upd,
                "mean_utility": round(float(np.mean(ep_utils)), 4),
                "critical_survival": round(float(np.mean(ep_surv)), 4),
                "mean_holds": round(float(np.mean(ep_holds)), 3),
                "policy_loss": round(float(np.mean(p_losses)), 5),
                "value_loss": round(float(np.mean(v_losses)), 5),
                "entropy": round(float(np.mean(ents)), 5),
            }
        )
        if not quiet and (upd == 1 or upd % 50 == 0 or upd == num_updates):
            h = history[-1]
            print(
                f"[{name} s={seed}] upd {upd:3d}/{num_updates} | "
                f"util={h['mean_utility']:+6.2f} | surv={h['critical_survival']:.3f} | "
                f"hold={h['mean_holds']:.2f} | vloss={h['value_loss']:.4f} | "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)

    model.eval()
    return model, {
        "name": name,
        "seed": seed,
        "device": str(device),
        "elapsed_sec": round(elapsed, 2),
        "num_updates": num_updates,
        "episodes_per_update": episodes_per_update,
        "history": history,
    }


def train_exit_iteration(
    teacher: Any,
    init_model: ActionConditionedActorCritic | None = None,
    *,
    name: str = "exit",
    seed: int = 101,
    n_episodes: int = 260,
    distill_epochs: int = 25,
    distill_lr: float = 6e-4,
    ppo_updates: int = 120,
    ppo_lr: float = 1.5e-4,
    clip_eps: float = 0.15,
    gamma: float = 0.98,
    reward_scale: float = 0.2,
    hidden: int = 192,
    train_scales: tuple[str, ...] = ("S", "M"),
    checkpoint_path: Path | None = None,
    bc_checkpoint_path: Path | None = None,
) -> tuple[ActionConditionedActorCritic, ActionConditionedActorCritic, dict[str, Any]]:
    """AlphaZero-style Expert Iteration: soft-target search distillation + PPO polish."""
    t0 = time.perf_counter()
    rng = random.Random(seed + 9191)
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    current_regime = rng.choice(REGIMES)
    block_left = 0
    ep_seed_counter = 22000 + seed * 300
    ep_utils: list[float] = []

    for _ in range(n_episodes):
        if block_left <= 0:
            current_regime = rng.choice(REGIMES)
            block_left = rng.randint(15, 28)
            if rng.random() < 0.35 and hasattr(teacher, "reset_state"):
                teacher.reset_state()
        block_left -= 1
        scale = rng.choice(train_scales)
        world = ScaledUnknownWorld(ep_seed_counter, scale, current_regime)
        ep_seed_counter += 1
        obs = world.reset()
        teacher.start_episode(obs)
        ep_buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

        while not world.done():
            legal = obs.legal_actions()
            mask = np.array(safe_action_mask(obs, legal, mode="edf"), dtype=bool)
            post = teacher.estimator.posterior_vector() if getattr(teacher, "estimator", None) is not None else None
            sf, af = extract_features(obs, legal, post)
            chosen, pi_full = teacher.select_action_with_policy(obs)
            next_obs, reward, _, events = world.step(chosen)
            teacher.observe_transition(obs, chosen, events, next_obs)
            ep_buf.append((sf, af, mask, pi_full, reward * reward_scale))
            obs = next_obs
        teacher.end_episode()
        ep_utils.append(world.summary().net_utility)

        g = 0.0
        for sf, af, mask, pi_full, r in reversed(ep_buf):
            g = r + gamma * g
            samples.append((sf, af, mask, pi_full, g))

    device = get_device()
    student = ActionConditionedActorCritic(hidden=hidden).to(device)
    if init_model is not None:
        student.load_state_dict(init_model.state_dict())
    opt = torch.optim.AdamW(student.parameters(), lr=distill_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=distill_epochs, eta_min=distill_lr * 0.1)

    n = len(samples)
    batch_size = 64
    idxs = list(range(n))
    student.train()
    last_ce = 0.0
    last_mse = 0.0
    for _ in range(distill_epochs):
        rng.shuffle(idxs)
        ces, mses = [], []
        for start in range(0, n, batch_size):
            mb = [samples[i] for i in idxs[start : start + batch_size]]
            b = len(mb)
            max_a = max(x[1].shape[0] for x in mb)
            sf = np.stack([x[0] for x in mb], axis=0)
            af = np.zeros((b, max_a, ACTION_DIM), dtype=np.float32)
            vm = np.zeros((b, max_a), dtype=bool)
            tgt_p = np.zeros((b, max_a), dtype=np.float32)
            tgt_v = np.zeros(b, dtype=np.float32)
            for i, (_, af_i, vm_i, pi_i, vi) in enumerate(mb):
                na = af_i.shape[0]
                af[i, :na] = af_i
                vm[i, :na] = vm_i
                tgt_p[i, :na] = pi_i
                tgt_v[i] = vi
            sf_t = torch.from_numpy(sf).to(device)
            af_t = torch.from_numpy(af).to(device)
            vm_t = torch.from_numpy(vm).to(device)
            tp_t = torch.from_numpy(tgt_p).to(device)
            tv_t = torch.from_numpy(tgt_v).to(device)

            logits, vals = student.forward_batch(sf_t, af_t, vm_t)
            log_probs = F.log_softmax(logits, dim=-1)
            soft_ce = -(tp_t * log_probs.clamp_min(-30.0)).sum(dim=-1).mean()
            mse = F.mse_loss(vals, tv_t)
            loss = soft_ce + 0.5 * mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            opt.step()
            ces.append(float(soft_ce.item()))
            mses.append(float(mse.item()))
        sched.step()
        last_ce = float(np.mean(ces))
        last_mse = float(np.mean(mses))

    # Snapshot the pure BC+Value distilled model before PPO refinement for ablation.
    bc_model = ActionConditionedActorCritic(hidden=hidden).to(torch.device("cpu"))
    bc_model.load_state_dict({k: v.detach().cpu().clone() for k, v in student.state_dict().items()})
    bc_model.eval()
    if bc_checkpoint_path is not None:
        bc_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bc_model.state_dict(), bc_checkpoint_path)

    # Optional short online PPO refinement to surpass teacher!
    history: list[dict[str, float]] = []
    if ppo_updates > 0:
        cpu_device = torch.device("cpu")
        rollout_model = ActionConditionedActorCritic(hidden=hidden).to(cpu_device)
        opt_ppo = torch.optim.AdamW(student.parameters(), lr=ppo_lr, weight_decay=1e-4)
        sched_ppo = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_ppo, T_max=ppo_updates, eta_min=ppo_lr * 0.1
        )
        est_ppo = OnlineDynamicsEstimator()
        reg_p = rng.choice(REGIMES)
        blk_p = 0
        for upd_i in range(1, ppo_updates + 1):
            rollout_model.load_state_dict(student.state_dict())
            rollout_model.eval()
            transitions: list[_Transition] = []
            u_buf, h_buf = [], []
            for _ in range(10):
                if blk_p <= 0:
                    reg_p = rng.choice(REGIMES)
                    blk_p = rng.randint(15, 25)
                    if rng.random() < 0.35:
                        est_ppo.reset()
                blk_p -= 1
                scale = rng.choice(train_scales)
                w = ScaledUnknownWorld(ep_seed_counter, scale, reg_p)
                ep_seed_counter += 1
                obs = w.reset()
                est_ppo.start_episode(obs)
                while not w.done():
                    legal = obs.legal_actions()
                    mask = np.array(safe_action_mask(obs, legal, mode="edf"), dtype=bool)
                    post = est_ppo.posterior_vector()
                    sf, af = extract_features(obs, legal, post)
                    logits_np, val = rollout_model.act_and_value(sf, af, mask, cpu_device)
                    l_shift = logits_np - np.max(logits_np)
                    exps = np.where(mask, np.exp(np.clip(l_shift, -30.0, 0.0)), 0.0)
                    probs = exps / max(1e-12, float(exps.sum()))
                    act_idx = int(np.random.choice(len(legal), p=probs))
                    logp = float(math.log(max(1e-12, float(probs[act_idx]))))
                    a = legal[act_idx]
                    nxt, rew, done, ev = w.step(a)
                    est_ppo.update_from_events(obs, a, ev, nxt)
                    transitions.append(_Transition(sf, af, mask, act_idx, logp, val, rew * reward_scale, done))
                    obs = nxt
                est_ppo.end_episode()
                s_ep = w.summary()
                u_buf.append(s_ep.net_utility)
                h_buf.append(float(s_ep.holds_acquired))
            adv_np, ret_np = _compute_gae(transitions, gamma=gamma, lam=0.95)
            adv_std = float(adv_np.std())
            if adv_std > 1e-6:
                adv_np = (adv_np - float(adv_np.mean())) / (adv_std + 1e-8)
            n_tr = len(transitions)
            t_idxs = list(range(n_tr))
            student.train()
            for _ in range(3):
                rng.shuffle(t_idxs)
                for start in range(0, n_tr, 64):
                    mb_idx = t_idxs[start : start + 64]
                    mb = [transitions[i] for i in mb_idx]
                    sf_t, af_t, vm_t, act_t, old_lp_t = _pad_and_stack(mb, device)
                    adv_t = torch.from_numpy(adv_np[mb_idx]).to(device)
                    ret_t = torch.from_numpy(ret_np[mb_idx]).to(device)
                    logits, values = student.forward_batch(sf_t, af_t, vm_t)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    cur_lp = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)
                    ratio = torch.exp((cur_lp - old_lp_t).clamp(-10.0, 10.0))
                    pl = -torch.min(ratio * adv_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t).mean()
                    vl = F.mse_loss(values, ret_t)
                    ent = -(probs * log_probs.clamp_min(-30.0)).sum(dim=-1).mean()
                    loss = pl + 0.5 * vl - 0.008 * ent
                    opt_ppo.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
                    opt_ppo.step()
            sched_ppo.step()
            history.append({
                "update": upd_i,
                "mean_utility": round(float(np.mean(u_buf)), 4),
                "mean_holds": round(float(np.mean(h_buf)), 3),
            })

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(student.state_dict(), checkpoint_path)
    student.eval()
    return bc_model, student, {
        "name": name,
        "seed": seed,
        "n_episodes": n_episodes,
        "teacher_mean_utility": round(float(np.mean(ep_utils)), 4),
        "soft_ce": round(last_ce, 4),
        "value_mse": round(last_mse, 4),
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def distill_safe_nvg(
    base_model: ActionConditionedActorCritic,
    *,
    seed: int = 101,
    n_episodes: int = 120,
    epochs: int = 12,
    lr: float = 2e-4,
    gamma: float = 0.98,
    reward_scale: float = 0.2,
    train_scales: tuple[str, ...] = ("S", "M"),
    checkpoint_path: Path | None = None,
) -> ActionConditionedActorCritic:
    """Expert-Iteration (ExIt): distill Safe-NVG lookahead choices back into network."""
    rng = random.Random(seed + 5555)
    expert = SafeNeuralLookaheadAgent(
        base_model,
        depth=2,
        top_k=5,
        node_budget=24,
        gamma=gamma,
        reward_scale=reward_scale,
        shield_mode="edf",
    )
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]] = []
    current_regime = rng.choice(REGIMES)
    block_left = 0
    ep_seed_counter = 45000 + seed * 100

    for _ in range(n_episodes):
        if block_left <= 0:
            current_regime = rng.choice(REGIMES)
            block_left = rng.randint(15, 25)
            if rng.random() < 0.4:
                expert.reset_state()
        block_left -= 1
        scale = rng.choice(train_scales)
        world = ScaledUnknownWorld(ep_seed_counter, scale, current_regime)
        ep_seed_counter += 1
        obs = world.reset()
        expert.start_episode(obs)
        ep_buf: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]] = []

        while not world.done():
            legal = obs.legal_actions()
            mask = np.array(safe_action_mask(obs, legal, mode="edf"), dtype=bool)
            post = expert.estimator.posterior_vector()
            sf, af = extract_features(obs, legal, post)
            chosen = expert.select_action(obs)
            act_idx = legal.index(chosen)
            next_obs, reward, _, events = world.step(chosen)
            expert.observe_transition(obs, chosen, events, next_obs)
            ep_buf.append((sf, af, mask, act_idx, reward * reward_scale))
            obs = next_obs
        expert.end_episode()

        # Compute exact discounted Monte Carlo returns for value supervision.
        g = 0.0
        for sf, af, mask, act_idx, r in reversed(ep_buf):
            g = r + gamma * g
            samples.append((sf, af, mask, act_idx, g))

    device = get_device()
    student = ActionConditionedActorCritic(hidden=base_model.hidden).to(device)
    student.load_state_dict(base_model.state_dict())
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)

    n = len(samples)
    batch_size = 64
    idxs = list(range(n))
    student.train()
    for _ in range(epochs):
        rng.shuffle(idxs)
        for start in range(0, n, batch_size):
            mb = [samples[i] for i in idxs[start : start + batch_size]]
            b = len(mb)
            max_a = max(x[1].shape[0] for x in mb)
            sf = np.stack([x[0] for x in mb], axis=0)
            af = np.zeros((b, max_a, ACTION_DIM), dtype=np.float32)
            vm = np.zeros((b, max_a), dtype=bool)
            tgt_a = np.zeros(b, dtype=np.int64)
            tgt_v = np.zeros(b, dtype=np.float32)
            for i, (_, af_i, vm_i, ai, vi) in enumerate(mb):
                na = af_i.shape[0]
                af[i, :na] = af_i
                vm[i, :na] = vm_i
                tgt_a[i] = ai
                tgt_v[i] = vi
            sf_t = torch.from_numpy(sf).to(device)
            af_t = torch.from_numpy(af).to(device)
            vm_t = torch.from_numpy(vm).to(device)
            ta_t = torch.from_numpy(tgt_a).to(device)
            tv_t = torch.from_numpy(tgt_v).to(device)

            logits, vals = student.forward_batch(sf_t, af_t, vm_t)
            ce = F.cross_entropy(logits, ta_t)
            mse = F.mse_loss(vals, tv_t)
            loss = ce + 0.5 * mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            opt.step()

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(student.state_dict(), checkpoint_path)
    student.eval()
    return student


class MaskedPPOAgent:
    """Greedy/argmax inference wrapper for trained PPO actor-critic models."""

    def __init__(
        self,
        name: str,
        model: ActionConditionedActorCritic,
        *,
        shield_mode: str = "edf",
        use_online_posterior: bool = False,
    ) -> None:
        self.name = name
        self.device = get_device()
        self.model = ActionConditionedActorCritic(hidden=model.hidden).to(self.device)
        self.model.load_state_dict(model.state_dict())
        self.model.eval()
        self.shield_mode = shield_mode
        self.use_online_posterior = use_online_posterior
        self.estimator = OnlineDynamicsEstimator() if use_online_posterior else None

    def reset_state(self) -> None:
        if self.estimator is not None:
            self.estimator.reset()

    def start_episode(self, obs: BeliefObs) -> None:
        if self.estimator is not None:
            self.estimator.start_episode(obs)

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        if self.estimator is not None:
            self.estimator.update_from_events(obs_before, action, events, obs_after)

    def end_episode(self) -> None:
        if self.estimator is not None:
            self.estimator.end_episode()

    def select_action(self, obs: BeliefObs) -> Action:
        legal = obs.legal_actions()
        mask = np.array(
            safe_action_mask(obs, legal, mode=self.shield_mode), dtype=bool
        )
        post = self.estimator.posterior_vector() if self.estimator is not None else None
        sf, af = extract_features(obs, legal, post)
        logits, _ = self.model.act_and_value(sf, af, mask, self.device)
        return legal[int(np.argmax(logits))]


class SafeNeuralLookaheadAgent:
    """Safe-NVG: Online-Bayes world model + EDF Shield + Neural Prior & Value Head."""

    def __init__(
        self,
        model: ActionConditionedActorCritic,
        *,
        name: str = "safe_nvg_edf",
        depth: int = 2,
        top_k: int = 5,
        node_budget: int = 24,
        gamma: float = 0.98,
        reward_scale: float = 0.2,
        shield_mode: str = "edf",
    ) -> None:
        self.name = name
        self.device = get_device()
        self.model = ActionConditionedActorCritic(hidden=model.hidden).to(self.device)
        self.model.load_state_dict(model.state_dict())
        self.model.eval()
        self.estimator = OnlineDynamicsEstimator()
        self.depth = depth
        self.top_k = top_k
        self.node_budget = node_budget
        self.gamma = gamma
        self.inv_scale = 1.0 / reward_scale
        self.shield_mode = shield_mode
        self.last_nodes = 0

    def reset_state(self) -> None:
        self.estimator.reset()

    def start_episode(self, obs: BeliefObs) -> None:
        self.estimator.start_episode(obs)

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        self.estimator.update_from_events(obs_before, action, events, obs_after)

    def end_episode(self) -> None:
        self.estimator.end_episode()

    def _prior_and_value(self, obs: BeliefObs, post: np.ndarray) -> tuple[list[Action], np.ndarray, float]:
        legal = obs.legal_actions()
        mask = np.array(
            safe_action_mask(obs, legal, mode=self.shield_mode), dtype=bool
        )
        sf, af = extract_features(obs, legal, post)
        logits, v_scaled = self.model.act_and_value(sf, af, mask, self.device)
        safe_indices = [i for i, ok in enumerate(mask) if ok]
        if not safe_indices:
            safe_indices = list(range(len(legal)))
        safe_indices.sort(key=lambda i: -float(logits[i]))
        return [legal[i] for i in safe_indices], logits[safe_indices], v_scaled * self.inv_scale

    def _leaf_value(self, obs: BeliefObs, post: np.ndarray) -> float:
        if obs.step >= obs.horizon or not obs.active_tasks():
            return 0.0
        _, _, v = self._prior_and_value(obs, post)
        return v

    def select_action(self, obs: BeliefObs) -> Action:
        self._nodes = 0
        post = self.estimator.posterior_vector()
        est = self.estimator.point_estimates()
        cp = est["contention_prob"]
        rp = est["reply_prob"]
        fp = est["factor_prior"]
        ip = est["invalidation_prob"]

        safe_actions, _, _ = self._prior_and_value(obs, post)
        if len(safe_actions) == 1:
            self.last_nodes = 1
            return safe_actions[0]

        def search(o: BeliefObs, d: int) -> float:
            self._nodes += 1
            if d <= 0 or o.step >= o.horizon or not o.active_tasks() or self._nodes >= self.node_budget:
                return self._leaf_value(o, post)
            sf_actions, _, v_est = self._prior_and_value(o, post)
            best = v_est
            for a in sf_actions[: min(3, len(sf_actions))]:
                if self._nodes >= self.node_budget:
                    break
                branches = simulate_action_belief(
                    o,
                    a,
                    contention_prob=cp,
                    reply_prob=rp,
                    factor_prior=fp,
                    invalidation_prob=ip,
                )
                exp_v = sum(p * (r + self.gamma * search(no, d - 1)) for p, no, r in branches)
                if exp_v > best:
                    best = exp_v
            return best

        best_a = safe_actions[0]
        best_v = -1e18
        for a in safe_actions[: self.top_k]:
            if self._nodes >= self.node_budget and best_v > -1e17:
                break
            branches = simulate_action_belief(
                obs,
                a,
                contention_prob=cp,
                reply_prob=rp,
                factor_prior=fp,
                invalidation_prob=ip,
            )
            exp_v = sum(p * (r + self.gamma * search(no, self.depth - 1)) for p, no, r in branches)
            if exp_v > best_v:
                best_v = exp_v
                best_a = a
        self.last_nodes = self._nodes
        return best_a
