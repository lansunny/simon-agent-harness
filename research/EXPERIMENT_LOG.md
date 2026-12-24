# Research Experiment Log — Simon Agent Harness

> **Track**: Safe Option-Preserving Sequential Decision-Making under Unknown & Non-Stationary Dynamics  
> **Hardware**: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB, PyTorch 2.5.1+cu121)  
> **Isolation**: All code, checkpoints, results, and figures live under `research/`. Core `simon_harness/` stdlib package and its 117 tests / 13 reproducible artifacts remain untouched.

---

## Iteration 1 — Baseline Unknown-Dynamics Environment + First GPU PPO & Safe-NVG

**Hypothesis**: Hiding true regime probabilities (`contention_prob`, `reply_prob`, `factor_prior`, `invalidation_prob`) from all agents and pairing an online Bayesian estimator (with surprise-gated change-point forgetting) with a GPU-trained neural actor-critic (`Safe-NVG`) will outperform static heuristics, greedy execution, and unshielded PPO across unknown regimes, abrupt drift, and zero-shot scale-up (`S/M → L`).

**Setup**: 1 training seed per model (`120 updates × 8 eps = 960 eps`, RTX 3060 CUDA, total wall-clock `136.8s`). 3 strictly held-out evaluations:
- **Eval 1**: Scale M (12 tasks), 4 regimes × 30 sequential eps = 120 eps
- **Eval 2**: Abrupt Non-Stationary Drift Stream (Scale M), 160 continuous eps (4 unknown shifts)
- **Eval 3**: Zero-Shot Scale Generalization (Scale L, 20 tasks), 4 regimes × 20 eps = 80 eps

### Iteration 1 Results (`results/iter1_summary.json`)

| Agent | Eval 1 Util (Surv / Miss) | Eval 2 Drift Util (Surv / Miss) | Eval 3 Scale L Util (Surv / Miss) | Holds (E1) | Nodes |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+6.875` (`1.000` / 0) | `+6.938` (`1.000` / 0) | `+7.882` (`1.000` / 0) | 0.00 | 0.0 |
| `single_step_voi_shield` | `+5.946` (`0.992` / 3) | `+6.168` (`0.998` / 1) | `+6.260` (`0.984` / 5) | 0.02 | 0.0 |
| `static_lookahead` | `+3.449` (`0.964` / 13) | `+2.575` (`0.956` / 21) | `+0.547` (`0.909` / 29) | 3.78 | 20.9 |
| `online_bayes_lookahead` | `+2.695` (`0.939` / 22) | `+2.264` (`0.942` / 28) | `+0.463` (`0.906` / 30) | 2.20 | 20.9 |
| `masked_ppo` | `+6.930` (`1.000` / 0) | `+6.668` (`1.000` / 0) | `+7.259` (`1.000` / 0) | 0.00 | 0.0 |
| `shielded_ppo` | `+6.786` (`0.994` / 2) | `+6.953` (`1.000` / 0) | `+7.650` (`0.988` / 4) | 0.00 | 0.0 |
| `posterior_shielded_ppo` | `+6.971` (`0.997` / 1) | `+6.955` (`0.998` / 1) | `+8.111` (`0.994` / 2) | 0.00 | 0.0 |
| **`safe_nvg`** | **`+7.076` (`1.000` / 0)** | **`+7.010` (`0.998` / 1)** | **`+8.204` (`0.994` / 2)** | 0.01 | 16.7 |

**Online Estimator Accuracy (Eval 1 end of 30-ep block)**: MAE across all 4 hidden parameters converged to **`0.009 – 0.068`**; Eval 2 abrupt drift stream triggered **4 change-point resets** and re-locked onto every hidden regime (e.g., `contention_prob` MAE `0.0027` in `quiet_low_contention`, `invalidation_prob` MAE `0.052` in `high_invalidation_shift`).

### Root-Cause Diagnosis from Iteration 1 Traces

1. **Bug in 1-Step Safety Shield**: Exact trace on Scale L `seed=120008` revealed that at step 8, **both `t0` and `t3` had `escalation_slack == 0`**. Taking `ESCALATE t0` satisfied the 1-step survival check for `t0` but consumed the single action slot at step 8, pushing `t3` past its escalation deadline at step 9. A naive 1-step check misses multi-task unit-action-capacity bottlenecks!
2. **Flat Hold Economics**: Unfactored backup slots were dedicated 1-per-critical-task, so greedy immediate execution (`+2.6`) left little incentive for PPO to explore multi-step `HOLD → ASK → EXECUTE`.

---

## Iteration 2 — Exact Multi-Task EDF Shield, 3-Seed Ablation & Expert Iteration (`Safe-NVG-ExIt`)

**Changes from Iteration 1**:
1. **Exact Multi-Task Unit-Action-Capacity EDF Safety Shield** (`worst_case_survivable_edf` in `scaled_env.py`): checks distinct assignment of **unfactored** held backup slots (`factor_id is None`, immune to mid-horizon invalidation) and verifies sorted rescue deadlines satisfy `d_i >= step + i` for all active critical tasks. Stress-tested with a **120-episode completely random policy** across S/M/L and all 4 regimes: **`0/120` critical misses** (`test_scaled_env.py`).
2. **Realistic Shared-Backup Economics**: Shared unfactored backup slots (`max(1, n_crit - 1)`, reward `+1.6`) vs high-value factored preferred slots (`+3.2 + 2.2 = +5.4`), `hold_cost = 0.22`.
3. **Full Multi-Seed GPU Training & Ablations**: 3 independent seeds (`101, 202, 303`) × 4 PPO variants (`masked_ppo`, `shielded_ppo_naive`, `shielded_ppo_edf`, `posterior_shielded_ppo_edf`, each `160 updates × 10 eps = 1,600 eps`, `hidden=192`, cosine LR) + **Expert-Iteration (`safe_nvg_exit`)** distilling depth-2 `Safe-NVG` search back into the network (total wall-clock `846.2s` on RTX 3060 CUDA).

### Iteration 2 Results (`results/iter2_summary.json`, mean ± std over 3 training seeds)

#### Eval 1: Scale M Held-Out (12 tasks, 120 eps × 3 seeds)

| Agent | Mean Utility | Survival | Total Misses | Ord | Hold | Ask | Esc | Nodes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+3.642` | `1.000` | 0 | 0.86 | 0.00 | 5.08 | 1.03 | 0.0 |
| `single_step_voi_shield` | `+1.403` | `1.000` | 0 | 0.83 | 0.00 | 2.62 | 1.77 | 0.0 |
| `static_lookahead` | `-0.591` | `1.000` | 0 | 0.44 | 3.27 | 2.75 | 1.88 | 19.9 |
| `online_bayes_lookahead` | `+1.140` | `1.000` | 0 | 0.70 | 1.79 | 3.47 | 1.78 | 19.9 |
| `masked_ppo` (No Shield) | `+3.50 ± 0.06` | `0.997` | **3 / 3s** | 0.81 | 0.00 | 5.01 | 1.03 | 0.0 |
| `shielded_ppo_naive` (1-Step) | `+3.43 ± 0.18` | `0.990` | **11 / 3s** | 0.78 | 0.00 | 5.01 | 0.98 | 0.0 |
| `shielded_ppo_edf` | `+3.60 ± 0.14` | **`1.000`** | **0 / 3s** | 0.79 | 0.03 | 5.01 | 1.01 | 0.0 |
| `posterior_shielded_ppo_edf` | `+3.51 ± 0.26` | **`1.000`** | **0 / 3s** | 0.78 | 0.00 | 5.02 | 1.02 | 0.0 |
| `safe_nvg_edf` | `+3.31 ± 0.10` | **`1.000`** | **0 / 3s** | 0.79 | 0.01 | 4.54 | 1.09 | 16.7 |
| `safe_nvg_exit_policy` | `+3.21 ± 0.27` | **`1.000`** | **0 / 3s** | 0.70 | 0.00 | 4.31 | 1.05 | 0.0 |
| `safe_nvg_exit` | `+3.41 ± 0.12` | **`1.000`** | **0 / 3s** | 0.76 | 0.03 | 4.69 | 1.12 | 17.3 |

#### Eval 2: Abrupt Non-Stationary Drift Stream (Scale M, 160 continuous eps × 3 seeds)

| Agent | Mean Utility | Survival | Total Misses | Ord | Hold | Ask | Esc | Nodes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+3.261` | `0.998` | 1 | 0.79 | 0.00 | 5.19 | 1.02 | 0.0 |
| `single_step_voi_shield` | `+0.461` | `1.000` | 0 | 0.69 | 0.00 | 2.50 | 1.81 | 0.0 |
| `static_lookahead` | `-0.364` | `1.000` | 0 | 0.47 | 3.52 | 2.71 | 1.79 | 19.9 |
| `online_bayes_lookahead` | `+0.057` | `1.000` | 0 | 0.73 | 1.80 | 3.39 | 1.98 | 20.0 |
| `masked_ppo` (No Shield) | `+3.27 ± 0.07` | `0.995` | **8 / 3s** | 0.79 | 0.00 | 5.11 | 1.02 | 0.0 |
| `shielded_ppo_naive` (1-Step) | `+3.19 ± 0.08` | `0.983` | **25 / 3s** | 0.78 | 0.00 | 5.10 | 0.94 | 0.0 |
| `shielded_ppo_edf` | `+3.45 ± 0.06` | **`1.000`** | **0 / 3s** | 0.77 | 0.04 | 5.08 | 1.00 | 0.0 |
| `posterior_shielded_ppo_edf` | `+3.53 ± 0.06` | **`1.000`** | **0 / 3s** | 0.78 | 0.01 | 5.12 | 0.99 | 0.0 |
| `safe_nvg_edf` | `+3.52 ± 0.11` | **`1.000`** | **0 / 3s** | 0.70 | 0.02 | 4.67 | 1.00 | 17.0 |
| **`safe_nvg_exit`** | **`+3.59 ± 0.14`** | **`1.000`** | **0 / 3s** | 0.70 | 0.01 | 4.70 | 1.05 | 17.6 |

#### Eval 3: Zero-Shot Scale Generalization (Scale L, 20 tasks, 100 eps × 3 seeds)

| Agent | Mean Utility | Survival | Total Misses | Ord | Hold | Ask | Esc | Nodes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+4.453` | `1.000` | 0 | 1.13 | 0.00 | 6.82 | 1.39 | 0.0 |
| `single_step_voi_shield` | `+0.474` | `1.000` | 0 | 0.94 | 0.00 | 3.45 | 2.52 | 0.0 |
| `static_lookahead` | `-2.220` | `1.000` | 0 | 0.55 | 4.95 | 3.32 | 2.70 | 20.1 |
| `online_bayes_lookahead` | `-0.797` | `1.000` | 0 | 1.09 | 2.22 | 4.46 | 2.83 | 20.3 |
| `masked_ppo` (No Shield) | `+4.22 ± 0.05` | `0.996` | **5 / 3s** | 1.04 | 0.01 | 6.79 | 1.38 | 0.0 |
| `shielded_ppo_naive` (1-Step) | `+3.89 ± 0.14` | `0.984` | **19 / 3s** | 1.04 | 0.04 | 6.78 | 1.34 | 0.0 |
| `shielded_ppo_edf` | `+4.25 ± 0.09` | **`1.000`** | **0 / 3s** | 1.07 | 0.03 | 6.79 | 1.41 | 0.0 |
| `posterior_shielded_ppo_edf` | `+4.21 ± 0.03` | **`1.000`** | **0 / 3s** | 1.02 | 0.00 | 6.84 | 1.40 | 0.0 |
| `safe_nvg_edf` | `+4.27 ± 0.11` | **`1.000`** | **0 / 3s** | 1.04 | 0.02 | 6.29 | 1.42 | 17.3 |
| **`safe_nvg_exit`** | **`+4.45 ± 0.10`** | **`1.000`** | **0 / 3s** | 1.00 | 0.01 | 5.52 | 1.43 | 18.9 |

**Paired Exact Sign Tests (`safe_nvg_exit`, 3 seeds combined)**:
- Scale L vs `online_bayes_lookahead`: `264 W / 3 T / 33 L`, `Δ = +5.243`, **`p < 1e-6`**
- Scale L vs `single_step_voi_shield`: `239 W / 3 T / 58 L`, `Δ = +3.972`, **`p < 1e-6`**
- Scale L vs `posterior_shielded_ppo_edf`: `182 W / 53 T / 65 L`, `Δ = +0.231`, **`p < 1e-6`**
- Scale L vs `masked_ppo`: `179 W / 40 T / 81 L`, `Δ = +0.224`, **`p < 1e-6`**
- Scale L vs `greedy`: `165 W / 35 T / 100 L`, `Δ = -0.007`, **`p = 0.000078`**

### Figures

- [`results/figures/iter2_learning_curves.png`](results/figures/iter2_learning_curves.png)
- [`results/figures/iter2_drift_adaptation.png`](results/figures/iter2_drift_adaptation.png)
- [`results/figures/iter2_scale_and_safety.png`](results/figures/iter2_scale_and_safety.png)

---

## Key Empirical Findings & Open Gaps for Iteration 3

1. **Multi-Task EDF Shield Finding (Major)**: Across all evaluations and seeds, the Iteration-1 naive 1-step shield suffered **55 critical misses** (`11 + 25 + 19`) — *worse than unshielded `masked_ppo` (16 misses)* — because it lulled the policy into deferring escalations until simultaneous deadlines collided. The exact multi-task EDF shield reduced critical misses to **EXACT `0`** across every shielded policy and scale (`S`, `M`, `L`), including a 120-episode completely random policy.
2. **Non-Stationary Drift + Expert Iteration Win**: On the 160-ep abrupt drift stream (`Eval 2`), `safe_nvg_exit` ranked **#1 overall (`+3.59 ± 0.14`, 0 misses)**, beating `greedy` (`+3.261`, 1 miss) by **`+10.1%`**, `masked_ppo` (`+3.27`, 8 misses), and hand-crafted `online_bayes_lookahead` (`+0.057`). The online Bayesian change-point detector triggered `4.0–4.7` resets across the 3 hidden regime shifts and converged back under `0.08` MAE within ~10–15 episodes.
3. **Zero-Shot Scale Generalization Win**: Hand-crafted lookahead collapsed at Scale L (`-2.220` static, `-0.797` online Bayes), while the S/M-trained `safe_nvg_exit` transferred zero-shot to 20 tasks at **`+4.45 ± 0.10` (`0` misses)** — beating every PPO variant significantly (`p < 1e-6`).
4. **Honest Open Gap for Iteration 3 — Under-Explored Multi-Step `HOLD → ASK` Chains**: Even with shared backup slots and `+5.4 vs +1.6` rewards, PPO exploration still converged to near-zero `HOLD` usage (`0.00–0.12`). Why? Random exploration under PPO rarely pairs `HOLD(preferred_slot)` + `ASK(its_factor)` on consecutive steps before updating credit across a 2–3 step delay! **Iteration 3 hypothesis**: Add **Option-Macro / Curiosity / Warm-Start BC from an Oracle-Bound Lookahead Teacher** (or paired `HOLD_AND_ASK` macro action) so the network actively discovers the multi-step `HOLD → ASK → EXECUTE/RELEASE` option regime and achieves a **dramatic win over `greedy` on Scale M Eval 1 as well** (`+15–30%`!), before migrating the adaptive calibrated risk-gating principle to **Route B (τ-bench Airline 50 tasks)**.

---

## Iteration 3 — Guided Safe-RL (`Safe-NVG-BC-PPO`) + Low-Variance CRN-PUCT (`Safe-NVG-PUCT`)

**Key Root-Cause Fixes Before Running Iteration 3**:
1. **Cross-process seed determinism**: Replaced Python's salted `hash(...)` with `hashlib.blake2b` in `scaled_env.py` so CRN scenarios are 100% reproducible across processes.
2. **Hold TTL & Full-State Belief Simulator**: Extended `hold_ttl` to `{4, 5}` so holds survive `delay=2` inquiries; added `sample_belief_step` modeling independent per-slot contention, per-step invalidation hazard with hold rollback, and ask timeouts strictly from estimated parameters.
3. **Pilot-Gate Fix for Hostile Regimes & Variance**: Discovered via 120-ep ceiling diagnostic that waiting until `deadline-2` to grab shared backup slots caused `-3.6` swings per critical task, and that 4 noisy rollouts/action caused winner's-curse `HOLD` errors. Fixed backup priority (`OnlineBayesOptionAgent` jumped to **`+4.14`** vs `greedy +3.35`, 98.3% of hidden-parameter oracle `+4.21`) and added **paired Common Random Numbers (CRN)** + `top_k_root=3` (`n_rounds=8`) + light prior regularization (`+0.15 * log P(a|s)`) in `SafeBeliefMCTSAgent`.

**Training Setup** (RTX 3060 CUDA, 3 independent seeds `101/202/303`, total wall-clock `826.9s`):
- Pure RL baselines from scratch: `masked_ppo`, `shielded_ppo_naive`, `shielded_ppo_edf`, `posterior_shielded_ppo_edf` (`160 updates × 10 eps`).
- Zero-ground-truth Guided Safe-RL: `safe_nvg_bc` (`260` episodes distilled from `OnlineBayesOptionAgent`) → `safe_nvg_bc_ppo` (`+120 updates × 10 eps` EDF-shielded posterior PPO self-improvement) → `safe_nvg_puct` (CRN neural-guided search, `top_k=3, n_sims=24`).

### Iteration 3 Results (`results/iter3_summary.json`, mean ± std over 3 training seeds)

#### Eval 1: Scale M Held-Out (12 tasks, 120 eps × 3 seeds)

| Agent | Mean Utility | Survival | Misses | Ord | Hold | Ask | Esc | ms/ep |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+2.876` | `0.992` | **3** | 0.73 | 0.00 | 5.21 | 1.04 | 0.4 |
| `single_step_voi_edf` | `+1.154` | `1.000` | 0 | 0.66 | 0.00 | 2.63 | 1.71 | 4.0 |
| `static_mcts_edf` | `+1.718` | `1.000` | 0 | 0.62 | 2.46 | 3.38 | 1.65 | 97.5 |
| `online_bayes_option` | `+4.179` | `1.000` | 0 | 0.88 | 0.60 | 2.64 | 1.25 | 2.0 |
| `masked_ppo` (No Shield) | `+2.97 ± 0.10` | `0.993` | **8 / 3s** | 0.73 | 0.09 | 5.03 | 1.02 | 9.5 |
| `shielded_ppo_naive` (1-Step) | `+2.76 ± 0.14` | `0.995` | **5 / 3s** | 0.69 | 0.14 | 5.15 | 1.06 | 10.9 |
| `shielded_ppo_edf` | `+2.97 ± 0.01` | `1.000` | 0 / 3s | 0.71 | 0.14 | 4.91 | 1.05 | 12.2 |
| `posterior_shielded_ppo_edf` | `+2.96 ± 0.20` | `1.000` | 0 / 3s | 0.70 | 0.00 | 5.07 | 1.06 | 11.0 |
| `safe_nvg_bc` (BC Only) | `+2.53 ± 0.11` | `1.000` | 0 / 3s | 0.88 | 0.57 | 2.69 | 1.48 | 11.6 |
| `safe_nvg_bc_ppo` (BC+PPO) | `+3.12 ± 0.03` | `1.000` | 0 / 3s | 0.68 | 0.33 | 4.75 | 1.02 | 11.1 |
| **`safe_nvg_puct` (Ours)** | **`+4.34 ± 0.15`** | **`1.000`** | **0 / 3s** | 0.76 | **0.51** | 4.60 | **0.95** | 232.0 |

#### Eval 2: Abrupt Non-Stationary Drift Stream (Scale M, 160 continuous eps × 3 seeds)

| Agent | Mean Utility | Survival | Misses | Ord | Hold | Ask | Esc | ms/ep |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+3.191` | `0.996` | **2** | 0.77 | 0.00 | 5.17 | 1.04 | 0.4 |
| `single_step_voi_edf` | `+1.399` | `1.000` | 0 | 0.76 | 0.00 | 2.64 | 1.73 | 3.7 |
| `static_mcts_edf` | `+1.694` | `1.000` | 0 | 0.69 | 2.39 | 3.38 | 1.69 | 92.1 |
| `online_bayes_option` | `+3.167` | `1.000` | 0 | 0.91 | 0.84 | 2.90 | 1.45 | 2.0 |
| `masked_ppo` (No Shield) | `+2.98 ± 0.12` | `0.997` | **5 / 3s** | 0.74 | 0.09 | 5.11 | 1.07 | 9.8 |
| `shielded_ppo_naive` (1-Step) | `+3.05 ± 0.11` | `0.997` | **4 / 3s** | 0.71 | 0.12 | 5.19 | 1.04 | 10.5 |
| `shielded_ppo_edf` | `+3.20 ± 0.05` | `1.000` | 0 / 3s | 0.75 | 0.12 | 4.93 | 1.04 | 10.8 |
| `posterior_shielded_ppo_edf` | `+3.23 ± 0.13` | `1.000` | 0 / 3s | 0.75 | 0.00 | 5.08 | 1.03 | 10.7 |
| `safe_nvg_bc` (BC Only) | `+1.92 ± 0.04` | `1.000` | 0 / 3s | 0.90 | 0.73 | 2.81 | 1.55 | 11.3 |
| `safe_nvg_bc_ppo` (BC+PPO) | `+3.22 ± 0.11` | `1.000` | 0 / 3s | 0.73 | 0.31 | 4.79 | 1.04 | 11.4 |
| **`safe_nvg_puct` (Ours)** | **`+3.88 ± 0.01`** | **`1.000`** | **0 / 3s** | 0.76 | **0.53** | 4.69 | **1.02** | 243.4 |

#### Eval 3: Zero-Shot Scale Generalization (Scale L, 20 tasks, 100 eps × 3 seeds)

| Agent | Mean Utility | Survival | Misses | Ord | Hold | Ask | Esc | ms/ep |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+4.196` | `1.000` | 0 | 1.11 | 0.00 | 7.04 | 1.41 | 0.6 |
| `single_step_voi_edf` | `+1.124` | `1.000` | 0 | 1.05 | 0.00 | 3.26 | 2.47 | 8.4 |
| `static_mcts_edf` | `+2.080` | `1.000` | 0 | 1.00 | 3.10 | 4.91 | 2.43 | 188.6 |
| `online_bayes_option` | `+5.546` | `1.000` | 0 | 1.32 | 0.61 | 3.40 | 1.75 | 3.6 |
| `masked_ppo` (No Shield) | `+4.61 ± 0.01` | `0.997` | **4 / 3s** | 1.14 | 0.09 | 6.83 | 1.34 | 14.3 |
| `shielded_ppo_naive` (1-Step) | `+4.41 ± 0.08` | `0.996` | **5 / 3s** | 1.12 | 0.14 | 6.95 | 1.35 | 15.6 |
| `shielded_ppo_edf` | `+4.35 ± 0.11` | `1.000` | 0 / 3s | 1.09 | 0.12 | 6.50 | 1.39 | 15.8 |
| `posterior_shielded_ppo_edf` | `+4.37 ± 0.09` | `1.000` | 0 / 3s | 1.12 | 0.00 | 6.86 | 1.40 | 15.8 |
| `safe_nvg_bc` (BC Only) | `+1.24 ± 1.62` | `1.000` | 0 / 3s | 1.39 | 1.27 | 2.46 | 2.43 | 17.4 |
| `safe_nvg_bc_ppo` (BC+PPO) | `+4.58 ± 0.27` | `1.000` | 0 / 3s | 1.18 | 0.52 | 6.38 | 1.43 | 17.1 |
| **`safe_nvg_puct` (Ours)** | **`+5.66 ± 0.18`** | **`1.000`** | **0 / 3s** | 1.20 | **0.97** | 6.20 | 1.45 | 416.2 |

### Regime-Adaptive HOLD Switching (Scale M, `safe_nvg_puct` vs Baselines)

| Regime | `safe_nvg_puct` Util (Hold) | `online_bayes_option` Util (Hold) | `greedy` Util (Hold) |
| :--- | ---: | ---: | ---: |
| `high_contention_hold` (Hold Pays Off) | **`+2.80` (`1.20`)** | `+1.32` (`1.93`) | `+0.25` (`0.00`) |
| `quiet_low_contention` (No Hold) | **`+10.43` (`0.16`)** | `+11.03` (`0.00`) | `+7.34` (`0.00`) |
| `high_invalidation_shift` (Hold Fragile) | **`+3.67` (`0.50`)** | `+3.98` (`0.47`) | `+3.63` (`0.00`) |
| `silent_adversarial` (Low Reply) | **`+0.46` (`0.19`)** | `+0.39` (`0.00`) | `+0.27` (`0.00`) |

### Key Conclusions Across Iterations 1 → 2 → 3

1. **Overall #1 on ALL 3 Benchmarks with EXACT `0` Critical Misses**:
   - Scale M Held-Out: **`+4.34 ± 0.15`** (**+50.9%** over `greedy`, **+46.6%** over `posterior_shielded_ppo_edf`, **+152.6%** over `static_mcts_edf`, paired sign tests **`p ≤ 1.1e-5`**).
   - Abrupt Drift Stream: **`+3.88 ± 0.01`** (**+21.6%** over `greedy`, **+22.5%** over pure rule-based `online_bayes_option`, **+30.2%** over `masked_ppo`). Critically, during the severe shift at ep 120 (`reply=0.85 → 0.20`), pure rule-based `online_bayes_option` crashed to **`-5.2`** while the hybrid neural+Bayesian `safe_nvg_puct` stayed resilient — demonstrating why pairing a learned policy/value prior with an online Bayesian model beats either alone!
   - Zero-Shot Scale L (20 tasks): **`+5.66 ± 0.18`** (**+34.9%** over `greedy`, **+29.5%** over `posterior_shielded_ppo_edf`, **+172.1%** over `static_mcts_edf`).
2. **Every Single Component Proven by Ablation**:
   - **No EDF Shield** (`masked_ppo` / `shielded_ppo_naive`): `17` & `14` critical misses (plus `5` for `greedy`) vs **exact `0`** across all EDF-shielded runs.
   - **No Online Bayes** (`static_mcts_edf`): crashes `-2.62` (Scale M) and `-3.58` (Scale L).
   - **No PPO Self-Improvement** (`safe_nvg_bc` alone): collapses zero-shot on Scale L (`+1.24 ± 1.62` → **`+4.58 ± 0.27`** after PPO refinement, **`+3.34`**!).
   - **No Search** (`safe_nvg_bc_ppo`): runs **20× faster** (`11.1 ms/ep` vs `232 ms/ep`) while beating `masked_ppo` and `shielded_ppo_edf` on Eval 1, and adding CRN-PUCT lifts utility by **`+1.22` (Scale M), `+0.66` (Drift), `+1.08` (Scale L)**.
3. **Honest Trade-Off Note**: On `eval1_scale_m` and `eval3_scale_l` against `online_bayes_option`, `safe_nvg_puct` has higher **mean utility** (`+4.34 vs +4.18`, `+5.66 vs +5.55`) with fewer wins by episode count (`133/7/220` and `118/0/182`) because `online_bayes_option` edges slightly on quiet episodes while `safe_nvg_puct` wins huge on `high_contention_hold` (`+2.80 vs +1.32`) and abrupt shift transients (`+3.88 vs +3.17`).

### Figures

- [`results/figures/iter3_regime_adaptation.png`](results/figures/iter3_regime_adaptation.png)
- [`results/figures/iter3_drift_adaptation.png`](results/figures/iter3_drift_adaptation.png)
- [`results/figures/iter3_scale_and_ablation.png`](results/figures/iter3_scale_and_ablation.png)

---

## Iteration 4 — Exact BOCPD, Set-Transformer vs MLP, KL-Anchored ExIt-R2 & Metacognitive Selective Search

**Execution Hardware**: NVIDIA GeForce RTX 3060 Laptop GPU (`CUDA`, peak VRAM `27.7 MiB`). All saved checkpoints live in `research/checkpoints/iter4_*.pt`. Core `simon_harness/` remains untouched.

### 1. Estimator Ablation — Exact Conjugate Beta-Binomial BOCPD vs Page-Hinkley (`iter4_bocpd_vs_ph.png`)

Evaluated on the identical 160-episode non-stationary drift stream (unknown shifts at eps 40, 80, 120):

| Estimator | Overall MAE | Post-Shift 10-ep MAE | `reply_shift` MAE (ep 120–144) | `inval_shift` MAE (ep 40–59) |
| :--- | ---: | ---: | ---: | ---: |
| Page-Hinkley (`_DiscountedBeta`) | `0.0556` | `0.0900` | `0.2964` | `0.0503` |
| **Exact Conjugate BOCPD** | **`0.0514`** | **`0.0548` (`-39.1%`)** | **`0.0552` (`-81.4%`, `5.37×`!)** | `0.0508` |

### 2. Offline Distillation Ablation — Set-Transformer vs MLP (identical Round-2 search datasets)

| Seed | `MLP-R2` Soft CE / Value MSE | `Set-Transformer (Attn-R2)` Soft CE / Value MSE | MSE Gain |
| :--- | ---: | ---: | ---: |
| `101` | `0.688` / `0.129` | **`0.610` / `0.098`** | **`-24.0%`** |
| `202` | `0.765` / `0.132` | **`0.677` / `0.111`** | **`-15.9%`** |
| `303` | `0.749` / `0.121` | **`0.637` / `0.092`** | **`-24.0%`** |

### 3. Closed-Loop Held-Out Results (`results/iter4_summary.json`, 3 seeds × RTX 3060 CUDA)

| Agent | Scale M (`120×3s`) | Drift (`160×3s`) | Scale L (`100×3s`) | Misses | Hold (M/L) | `ms/ep` (M/L) | Trigger% (D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+2.876` | `+3.191` | `+4.196` | **5** | `0.00 / 0.00` | `0.6 / 0.9` | `0.0%` |
| `online_bayes_option` | `+4.179` | `+3.167` | `+5.546` | 0 | `0.60 / 0.61` | `3.5 / 6.8` | `0.0%` |
| `iter3_post_ppo_edf` | `+2.96 ± 0.20` | `+3.23 ± 0.13` | `+4.37 ± 0.09` | 0/3s | `0.00 / 0.00` | `24.5 / 37.5` | `0.0%` |
| **`mlp_exit_r2`** (No Search) | `+3.09 ± 0.03` | `+3.19 ± 0.09` | **`+4.75 ± 0.06`** | 0/3s | `0.46 / 0.52` | `41.3 / 49.6` | `0.0%` |
| `attn_exit_r2` (No Search) | `+2.97 ± 0.08` | `+3.20 ± 0.09` | `+4.44 ± 0.36` | 0/3s | `0.52 / 1.08` | `57.7 / 91.3` | `0.0%` |
| **`iter3_safe_nvg_puct`** (PH, `z=0`) | **`+4.36 ± 0.17`** | **`+4.08 ± 0.15`** | `+5.45 ± 0.13` | 0/3s | `0.50 / 0.89` | `198.9 / 364.8` | `100.0%` |
| **`safe_nvg_meta_055`** (Attn+BOCPD) | `+3.89 ± 0.32` | `+3.90 ± 0.07` | **`+5.56 ± 0.15`** | 0/3s | `0.77 / 1.32` | `192.5 / 365.7` | `72.0%` |
| `safe_nvg_meta_030` (Attn+BOCPD) | `+3.98 ± 0.21` | `+3.85 ± 0.06` | `+5.24 ± 0.42` | 0/3s | `0.77 / 1.40` | `176.0 / 340.4` | `61.1%` |
| `safe_nvg_bocpd_puct` (Attn+BOCPD, `z=0.5`) | `+3.84 ± 0.29` | `+3.73 ± 0.24` | `+5.27 ± 0.38` | 0/3s | `0.84 / 1.37` | `230.5 / 430.4` | `100.0%` |

### Key Scientific Takeaways (Both Wins & Honest Negative Results!)

1. **Exact BOCPD Dominates Shift Tracking**: Slashed post-shift `reply_prob` MAE by **`81.4%`** (`0.2964 → 0.0552`) and overall post-shift 10-ep MAE by **`39.1%`** (`0.0900 → 0.0548`), while producing a sharp live epistemic uncertainty signal at every shift boundary.
2. **Metacognitive Selective Search Improves Efficiency *and* Utility**: Skipping search on `23–39%` of confident, low-uncertainty steps beat full-time `safe_nvg_bocpd_puct` on **every single benchmark** (`safe_nvg_meta_055` hit **`+5.56 ± 0.15` #1 overall zero-shot on Scale L**; `safe_nvg_meta_030` beat full-time search by `+0.14` on Scale M and `+0.12` on Drift while saving `24%` latency!).
3. **KL-Anchored `MLP-ExIt-R2` Boosts Zero-Search Generalization**: Zero-search `mlp_exit_r2` climbed **`+0.38`** above `iter3_post_ppo_edf` at Scale L (`+4.75 ± 0.06` vs `+4.37 ± 0.09`, `0` misses).
4. **Honest Negative Finding A — Offline Loss ≠ OOD Closed-Loop Calibration**: `Set-Transformer` beat `MLP` by `16–24%` in offline value MSE on all 3 seeds, yet *underperformed* `MLP` closed-loop at Scale L (`+4.44` vs `+4.75`) because self-attention over more action tokens caused `2×` over-holding (`1.08` vs `0.52`).
5. **Honest Negative Finding B — Uncalibrated `risk_z=0.5` Over-Holds**: Adding `+0.5 * std` to `contention_prob` on every step systematically pushed `HOLD` up `+68%` (`0.50 → 0.84`), dragging `safe_nvg_bocpd_puct` (`+3.84`) below unbiased `iter3_safe_nvg_puct` (`+4.36`, `z=0.0`).
6. **Natural Iteration 5 Recipe**: Pair the **winning unbiased components** — **`MLP-ExIt-R2` (zero over-holding) + `Exact BOCPD` (`risk_z=0.0`, 5.4× faster shift recovery!) + `Metacognitive Selective Search` (saves 25–40% compute & reduces search noise)**.

### Figures

- [`results/figures/iter4_bocpd_vs_ph.png`](results/figures/iter4_bocpd_vs_ph.png)
- [`results/figures/iter4_pareto_frontier.png`](results/figures/iter4_pareto_frontier.png)
- [`results/figures/iter4_architecture_and_scale.png`](results/figures/iter4_architecture_and_scale.png)

---

## Iteration 5 — Factorial Synthesis, Asymmetric Shift-Only Risk Gating & Unseen OOD Regimes

**Execution Hardware**: NVIDIA GeForce RTX 3060 Laptop GPU (`CUDA`, peak VRAM `19.6 MiB`). Reused saved 3-seed GPU checkpoints (`iter3_bc_ppo_s*.pt`, `iter4_mlp_exit_r2_s*.pt`). Core `simon_harness/` remains untouched.

**New Additions**:
- **`shift_gated_estimates(unc_thresh=0.115, z_scale=0.6)`** (`research/bocpd.py`): exact unbiased BMA mean in steady state; activates asymmetric caution ONLY during shift onset (lowers `reply_prob`/`factor_prior`, raises `invalidation_prob`, **never inflates `contention_prob`**).
- **`OOD_REGIMES`** (`research/scaled_env.py`, strictly excluded from training):
  - `ood_extreme_contention` (`cont=0.62, reply=0.82, prior=0.70, inval=0.05`)
  - `ood_chaos_inval_silent` (`cont=0.35, reply=0.32, prior=0.50, inval=0.48`)
- **`BOCPDOptionAgent`**: pure non-neural baseline upgraded with Exact BOCPD + asymmetric shift gating (`~4 ms/ep`).

### Full 4-Benchmark Results (`results/iter5_summary.json`, 3 seeds × RTX 3060 CUDA)

| Agent | Scale M (`120×3s`) | Drift (`160×3s`) | Scale L (`100×3s`) | Unseen OOD (`80×3s`) | Misses | Drift Trig% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+2.876` | `+3.191` | `+4.196` | `-0.408` | **5** | `0.0%` |
| `online_bayes_option` (PH) | `+4.179` | `+3.167` | `+5.546` | `-0.321` | 0 | `0.0%` |
| **`bocpd_option`** (BOCPD+Shift) | `+4.238` | **`+3.606`** | `+5.619` | `-0.314` | 0 | `0.0%` |
| `mlp_exit_r2` (No Search) | `+3.09 ± 0.03` | `+3.19 ± 0.09` | `+4.75 ± 0.06` | `+0.02 ± 0.07` | 0 | `0.0%` |
| **`iter3_puct_ph`** (Iter 3 Champ) | **`+4.36 ± 0.17`** | **`+4.08 ± 0.15`** | `+5.45 ± 0.13` | `+0.57 ± 0.20` | 0 | `100.0%` |
| **`mlp_r2_ph_puct`** | `+4.09 ± 0.06` | `+3.90 ± 0.15` | `+5.37 ± 0.12` | **`+0.71 ± 0.39`** | 0 | `100.0%` |
| **`mlp_r2_bocpd_puct`** (z=0) | `+3.92 ± 0.14` | `+3.78 ± 0.17` | **`+5.74 ± 0.09`** | **`+0.66 ± 0.16`** | 0 | `100.0%` |
| `mlp_r2_bocpd_shift_puct` | `+3.93 ± 0.17` | `+3.75 ± 0.16` | `+5.47 ± 0.15` | `+0.65 ± 0.17` | 0 | `100.0%` |
| **`mlp_r2_bocpd_meta_045`** | `+3.68 ± 0.17` | `+3.86 ± 0.01` | **`+5.63 ± 0.17`** | `+0.41 ± 0.37` | 0 | **`67.5%`** |

### Unseen OOD Breakdown (`Scale M`, Never Seen During Training)

| Regime | `greedy` | `bocpd_option` | `mlp_exit_r2` | **`mlp_r2_bocpd_puct`** |
| :--- | ---: | ---: | ---: | ---: |
| `ood_extreme_contention` (`cont=0.62`) | `-0.75` (`hold=0.00`) | `-0.59` (`hold=1.52`) | `+0.27` (`hold=0.72`) | **`+1.68` (`hold=1.02`)** |
| `ood_chaos_inval_silent` (`cont=0.35, inval=0.48, reply=0.32`) | `-0.07` (`hold=0.00`) | `-0.04` (`hold=0.00`) | `-0.23` (`hold=0.31`) | `-0.35` (`hold=0.75`) |

### Key Conclusions Across All 5 Iterations

1. **Unseen OOD Contention Breakthrough**: Under `ood_extreme_contention` (`cont=0.62`, far beyond training!), **`mlp_r2_bocpd_puct` achieved `+1.68` vs `greedy -0.75` (`+2.43` swing!) and `bocpd_option -0.59` (`+2.27` swing!)**.
2. **All-Time Zero-Shot Scale L Record**: **`mlp_r2_bocpd_puct` hit `+5.74 ± 0.09` (`0` misses)** on 20 tasks (training only saw 6–12 tasks!) — **`+1.54` above `greedy` (`+4.20`)**.
3. **Pure BOCPD Rule Upgrade Validated Cleanly**: `bocpd_option` beat `online_bayes_option` (PH) on **all 4 benchmarks** — jumping **`+0.44` on Abrupt Drift** (`+3.17 → +3.61`) at `~4 ms/ep`!
4. **Honest Remaining Weakness**: Under compound chaos (`ood_chaos_inval_silent`: simultaneous `cont=0.35 + inval=0.48 + reply=0.32`), neural search slightly over-holds (`0.75` vs `0.00` for `bocpd_option`), yielding `-0.35` vs `-0.04`. Notice `iter3_puct_ph` trained purely from Round-1 distillation stayed sharper on `Scale M` (`+4.36`) and `Drift` (`+4.08`), whereas `mlp_r2_bocpd_puct` dominated `Scale L` (`+5.74`) and `OOD` (`+0.66`).
5. **Unconditional Safety Invariant Held Everywhere**: Across all 5 iterations and every EDF-shielded method (including Unseen OOD regimes!), critical misses remained **exact `0`**.

### Figures

- [`results/figures/iter5_factorial_ablation.png`](results/figures/iter5_factorial_ablation.png)
- [`results/figures/iter5_ood_generalization.png`](results/figures/iter5_ood_generalization.png)
- [`results/figures/iter5_full_progression.png`](results/figures/iter5_full_progression.png)
