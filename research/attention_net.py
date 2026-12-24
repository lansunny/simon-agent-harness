"""Permutation-equivariant Set-Transformer Actor-Critic & KL-Anchored Round-2 ExIt.

Every legal action directly attends to all competing tasks, holds, asks, and
global belief context via Pre-Norm Multi-Head Self-Attention with exact padding
masking — enabling cross-task conflict reasoning that independent per-action
MLPs cannot express.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bocpd import BOCPDDynamicsEstimator
from .rl_agents import (
    ActionConditionedActorCritic,
    _Transition,
    _compute_gae,
    _pad_and_stack,
    get_device,
)
from .scaled_env import (
    ACTION_DIM,
    REGIMES,
    STATE_DIM,
    ScaledUnknownWorld,
    extract_features,
    safe_action_mask,
)


class _PreNormSelfAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class AttentionActorCritic(nn.Module):
    """Set-Transformer actor-critic with state [CLS] token and action cross-attention."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        d_model: int = 160,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden = d_model
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.type_emb = nn.Parameter(torch.zeros(2, d_model))
        self.blocks = nn.ModuleList(
            [_PreNormSelfAttnBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.ln_out = nn.LayerNorm(d_model)
        self.actor_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def clone_cpu(self) -> "AttentionActorCritic":
        copy_m = AttentionActorCritic(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
        ).to(torch.device("cpu"))
        copy_m.load_state_dict({k: v.detach().cpu().clone() for k, v in self.state_dict().items()})
        copy_m.eval()
        return copy_m

    def forward_batch(
        self,
        state_feats: torch.Tensor,   # [B, STATE_DIM]
        action_feats: torch.Tensor,  # [B, A, ACTION_DIM]
        valid_mask: torch.Tensor,    # [B, A] bool (True = legal)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = state_feats.shape[0]
        h_s = self.state_proj(state_feats).unsqueeze(1) + self.type_emb[0].view(1, 1, -1)
        h_a = self.action_proj(action_feats) + self.type_emb[1].view(1, 1, -1)
        tokens = torch.cat([h_s, h_a], dim=1)  # [B, 1+A, D]

        # Key padding mask: True = IGNORE. State token is NEVER masked.
        s_pad = torch.zeros((b, 1), dtype=torch.bool, device=valid_mask.device)
        kpm = torch.cat([s_pad, ~valid_mask], dim=1)  # [B, 1+A]

        for blk in self.blocks:
            tokens = blk(tokens, kpm)
        tokens = self.ln_out(tokens)

        h_s_out = tokens[:, 0, :]                      # [B, D]
        h_a_out = tokens[:, 1:, :]                     # [B, A, D]
        h_s_exp = h_s_out.unsqueeze(1).expand_as(h_a_out)
        inter = torch.cat([h_s_exp, h_a_out, h_s_exp * h_a_out], dim=-1)
        logits = self.actor_head(inter).squeeze(-1)    # [B, A]
        logits = logits.masked_fill(~valid_mask, -1e9)

        m = valid_mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp_min(1.0)
        a_ctx = (h_a_out * m).sum(dim=1) / denom
        values = self.value_head(torch.cat([h_s_out, a_ctx], dim=-1)).squeeze(-1)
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


def _build_fresh_model(arch: str) -> nn.Module:
    if arch == "attention":
        return AttentionActorCritic(d_model=160, n_heads=4, n_layers=2)
    return ActionConditionedActorCritic(hidden=192)


def _clone_cpu(model: nn.Module, arch: str) -> nn.Module:
    copy_m = _build_fresh_model(arch).to(torch.device("cpu"))
    copy_m.load_state_dict({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    copy_m.eval()
    return copy_m


def train_kl_anchored_exit(
    dataset: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    *,
    arch: str = "attention",
    name: str = "attn_exit_r2",
    seed: int = 101,
    distill_epochs: int = 28,
    distill_lr: float = 5e-4,
    ppo_updates: int = 60,
    ppo_lr: float = 1.0e-4,
    kl_coef: float = 0.05,
    clip_eps: float = 0.15,
    gamma: float = 0.98,
    reward_scale: float = 0.2,
    train_scales: tuple[str, ...] = ("S", "M"),
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train Set-Transformer or MLP from Round-2 search data + KL-anchored PPO.

    Crucial difference from Iter 3: explicit ``kl_coef * KL(pi_anchor || pi_theta)``
    prevents PPO refinement from forgetting the teacher's adaptive ``HOLD`` chains!
    """
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = get_device()
    rng = random.Random(seed + 4242)
    student = _build_fresh_model(arch).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=distill_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=distill_epochs, eta_min=distill_lr * 0.1)

    n = len(dataset)
    idxs = list(range(n))
    bs = 64
    student.train()
    last_ce = 0.0
    last_mse = 0.0
    for _ in range(distill_epochs):
        rng.shuffle(idxs)
        ces, mses = [], []
        for start in range(0, n, bs):
            mb = [dataset[i] for i in idxs[start : start + bs]]
            b = len(mb)
            max_a = max(x[1].shape[0] for x in mb)
            sf = np.stack([x[0] for x in mb], axis=0)
            af = np.zeros((b, max_a, ACTION_DIM), dtype=np.float32)
            vm = np.zeros((b, max_a), dtype=bool)
            tp = np.zeros((b, max_a), dtype=np.float32)
            tv = np.zeros(b, dtype=np.float32)
            for i, (_, af_i, vm_i, pi_i, vi) in enumerate(mb):
                na = af_i.shape[0]
                af[i, :na] = af_i
                vm[i, :na] = vm_i
                tp[i, :na] = pi_i
                tv[i] = vi
            sf_t = torch.from_numpy(sf).to(device)
            af_t = torch.from_numpy(af).to(device)
            vm_t = torch.from_numpy(vm).to(device)
            tp_t = torch.from_numpy(tp).to(device)
            tv_t = torch.from_numpy(tv).to(device)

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

    # Freeze distilled anchor for KL-regularized PPO refinement!
    anchor = _build_fresh_model(arch).to(device)
    anchor.load_state_dict(student.state_dict())
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    history: list[dict[str, float]] = []
    if ppo_updates > 0:
        cpu = torch.device("cpu")
        rollout_m = _clone_cpu(student, arch)
        opt_ppo = torch.optim.AdamW(student.parameters(), lr=ppo_lr, weight_decay=1e-4)
        sched_ppo = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ppo, T_max=ppo_updates, eta_min=ppo_lr * 0.1)
        est = BOCPDDynamicsEstimator()
        reg_p = rng.choice(REGIMES)
        blk = 0
        ep_seed = 33000 + seed * 500
        for upd in range(1, ppo_updates + 1):
            rollout_m.load_state_dict({k: v.detach().cpu() for k, v in student.state_dict().items()})
            rollout_m.eval()
            trs: list[_Transition] = []
            us, hs = [], []
            for _ in range(10):
                if blk <= 0:
                    reg_p = rng.choice(REGIMES)
                    blk = rng.randint(15, 25)
                    if rng.random() < 0.35:
                        est.reset()
                blk -= 1
                sc = rng.choice(train_scales)
                w = ScaledUnknownWorld(ep_seed, sc, reg_p)
                ep_seed += 1
                obs = w.reset()
                est.start_episode(obs)
                while not w.done():
                    legal = obs.legal_actions()
                    mask = np.array(safe_action_mask(obs, legal, mode="edf"), dtype=bool)
                    post = est.posterior_vector()
                    sf, af = extract_features(obs, legal, post)
                    logits_np, val = rollout_m.act_and_value(sf, af, mask, cpu)
                    ls = logits_np - np.max(logits_np)
                    exps = np.where(mask, np.exp(np.clip(ls, -30.0, 0.0)), 0.0)
                    probs = exps / max(1e-12, float(exps.sum()))
                    ai = int(np.random.choice(len(legal), p=probs))
                    lp = float(math.log(max(1e-12, float(probs[ai]))))
                    a = legal[ai]
                    nxt, rew, done, ev = w.step(a)
                    est.update_from_events(obs, a, ev, nxt)
                    trs.append(_Transition(sf, af, mask, ai, lp, val, rew * reward_scale, done))
                    obs = nxt
                est.end_episode()
                s_ep = w.summary()
                us.append(s_ep.net_utility)
                hs.append(float(s_ep.holds_acquired))

            adv_np, ret_np = _compute_gae(trs, gamma=gamma, lam=0.95)
            std = float(adv_np.std())
            if std > 1e-6:
                adv_np = (adv_np - float(adv_np.mean())) / (std + 1e-8)
            n_tr = len(trs)
            t_idxs = list(range(n_tr))
            student.train()
            for _ in range(3):
                rng.shuffle(t_idxs)
                for start in range(0, n_tr, 64):
                    mb_idx = t_idxs[start : start + 64]
                    mb = [trs[i] for i in mb_idx]
                    sf_t, af_t, vm_t, act_t, old_lp_t = _pad_and_stack(mb, device)
                    adv_t = torch.from_numpy(adv_np[mb_idx]).to(device)
                    ret_t = torch.from_numpy(ret_np[mb_idx]).to(device)
                    logits, values = student.forward_batch(sf_t, af_t, vm_t)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    with torch.no_grad():
                        anc_logits, _ = anchor.forward_batch(sf_t, af_t, vm_t)
                        anc_logp = F.log_softmax(anc_logits, dim=-1)
                        anc_p = anc_logp.exp()
                    # Reverse-free forward KL(anchor || student) keeps HOLD skills alive.
                    kl_div = (anc_p * (anc_logp.clamp_min(-30.0) - log_probs.clamp_min(-30.0))).sum(dim=-1).mean()
                    cur_lp = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)
                    ratio = torch.exp((cur_lp - old_lp_t).clamp(-10.0, 10.0))
                    pl = -torch.min(ratio * adv_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t).mean()
                    vl = F.mse_loss(values, ret_t)
                    ent = -(probs * log_probs.clamp_min(-30.0)).sum(dim=-1).mean()
                    loss = pl + 0.5 * vl + kl_coef * kl_div - 0.006 * ent
                    opt_ppo.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
                    opt_ppo.step()
            sched_ppo.step()
            history.append({
                "update": upd,
                "mean_utility": round(float(np.mean(us)), 4),
                "mean_holds": round(float(np.mean(hs)), 3),
            })

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(student.state_dict(), checkpoint_path)
    student.eval()
    return student, {
        "name": name,
        "arch": arch,
        "seed": seed,
        "soft_ce": round(last_ce, 4),
        "value_mse": round(last_mse, 4),
        "n_samples": n,
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


class GenericPolicyAgent:
    """Inference wrapper supporting both MLP and Set-Transformer models + pluggable estimator."""

    def __init__(
        self,
        name: str,
        model: nn.Module,
        *,
        estimator_cls=BOCPDDynamicsEstimator,
        shield_mode: str = "edf",
        use_online_posterior: bool = True,
    ) -> None:
        self.name = name
        self.device = get_device()
        self.model = model.to(self.device)
        self.model.eval()
        self.shield_mode = shield_mode
        self.estimator = estimator_cls() if use_online_posterior else None
        self.last_nodes = 0

    def reset_state(self) -> None:
        if self.estimator is not None:
            self.estimator.reset()

    def start_episode(self, obs) -> None:
        if self.estimator is not None:
            self.estimator.start_episode(obs)

    def observe_transition(self, obs_before, action, events, obs_after) -> None:
        if self.estimator is not None:
            self.estimator.update_from_events(obs_before, action, events, obs_after)

    def end_episode(self) -> None:
        if self.estimator is not None:
            self.estimator.end_episode()

    def select_action(self, obs) -> Any:
        legal = obs.legal_actions()
        mask = np.array(safe_action_mask(obs, legal, mode=self.shield_mode), dtype=bool)
        post = self.estimator.posterior_vector() if self.estimator is not None else None
        sf, af = extract_features(obs, legal, post)
        logits, _ = self.model.act_and_value(sf, af, mask, self.device)
        return legal[int(np.argmax(logits))]
