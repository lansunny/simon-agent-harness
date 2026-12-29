<p align="center">
  <img src="docs/assets/cover.svg" alt="Simon：面向长程不确定决策的自主规划与可验证 Agent Harness" width="100%">
</p>

**面向长程不确定决策的自主规划与可验证 Agent Harness —— 融合多任务安全护盾、在线变点追踪、安全强化学习与按需信念搜索。**

[核心能力](#核心能力) · [系统架构](#系统架构) · [安全强化学习与信念搜索实验](#安全强化学习与信念搜索实验) · [基准验证](#基准验证) · [模块与源码](#模块与源码) · [快速开始](#快速开始)

---

## 核心能力

在信息不完整、环境会突变、资源相互竞争且存在不可逆损失的长程任务中，Simon 将**执行、可逆占位、主动询问、等待、升级介入**纳入同一决策空间，并将研究策略直接接入持久化运行时：

| 核心问题 | 对应机制 | 关键验证读数 |
| :--- | :--- | :--- |
| **多任务并发下如何守住截止线并察觉环境突变？** | 多任务 EDF 安全护盾（`worst_case_survivable_edf`）+ 在线变点检测（`BOCPDDynamicsEstimator`） | 突变后回复率追踪误差下降 **81.4%** · 跨规模较单步护盾（**55** 次违约）实现 **0 次关键违约** |
| **如何在延迟奖励与未知抢占下学会适时占位？** | 贝叶斯引导 PPO + 低方差共同随机数信念搜索（CRN-PUCT） | 12 任务 / 漂移流效用由 `+2.88 / +3.19` 提升至 **`+4.36 / +4.08`** · 低竞争下冗余占位减少 **87%** |
| **小规模训练策略能否零样本迁移并控制搜索开销？** | 尺度无关 24+24 动作条件表征 + 置信度门控按需搜索 | 20 任务 / 未见极端竞争场景效用由 `+4.20 / -0.75` 提升至 **`+5.74 / +1.68`** · 漂移流减少 **32.5%** 搜索调用且 20 任务维持 **`+5.63`** |
| **研究策略如何落进真实多会话并防止误提交？** | 统一 `AdaptiveDecisionEngine` 接入 SQLite `SessionManager` + `EvidenceState` 证书 + `VerifiableArbiter` | Natural Plan 最早时段可证明率 **`24/96 → 78/96`** · τ-bench Airline 违规 **`7/30 → 0/30`** · 多智能体真实撞车 **`12 → 0`** |

## 系统架构

> 交互式架构蓝图（支持点击 38 个模块查看设计契约与路径高亮）：[docs/architecture_visual.html](docs/architecture_visual.html)（下载后可直接用浏览器打开）；完整形式化定义见 [docs/architecture.md](docs/architecture.md)。

<a href="docs/assets/simon-layered-arch.svg"><img src="docs/assets/simon-layered-arch.svg" alt="Simon Agent Harness 分层架构图：L1 Entry、L2 Memory/Planning/Verification、L3 Arbitration/Durable Runtime、L4 Trace 与在线 BOCPD 反馈环、跨层记忆撤回级联" width="100%"></a>

核心包之间由两条不变量贯穿：
1. **统一决策闭环**：`bocpd.py` 与 `adaptive_policy.py` 直接接管 `SessionManager` 多会话运行时的占位/等待/释放/升级决策；`meta.bocpd_state` 与 `decision_json` 持久化在 SQLite 中，重启后保留对环境竞争与失效概率的在线估计。`mode="live"` 严格透传至 `parse_task_prompt` / `parse_user_reply` 做 JSON Schema 校验，仅在显式 `--fallback-local` 时回退本地解析器。
2. **跨层记忆撤回级联**：任何 `retract_memory(ep)` 在同一逻辑边界内同步撤销 `ExperienceWiki` 依赖、将内核活跃修订置 `active = 0`，并将依赖会话置为 `REVOKED`（到点 0 次执行）。

### 统一决策引擎信号流

<a href="docs/assets/simon-decision-engine.svg"><img src="docs/assets/simon-decision-engine.svg" alt="统一决策引擎信号流：DecisionState、BOCPDDynamicsEstimator、Multi-Task EDF Safety Shield、Action-Conditioned Actor-Critic、Selective Search Gate 与 Belief-Space CRN-PUCT" width="100%"></a>

- **多任务安全护盾 + 在线变点追踪**：`worst_case_survivable_edf()` 对每步候选动作做最坏情况前推，并按截止线检验全部未完成关键任务的救援可行性，不安全动作直接屏蔽；`BOCPDDynamicsEstimator` 在线维护竞争率、回复率、可用先验与失效率四路精确 Beta-Binomial 后验。
- **尺度无关策略 + 按需信念搜索**：24+24 动作条件 Actor-Critic 将任务特征与环境后验映射至固定维度，置信度门控仅在动作边际不足、认知不确定度升高或 EDF 裕量吃紧时按需触发低方差共同随机数信念搜索（CRN-PUCT）。

### 证据证书与风险门控主动询问

<a href="docs/assets/simon-verify-voi.zh.svg"><img src="docs/assets/simon-verify-voi.zh.svg" alt="结构化抽取、确定性求解、EvidenceState 最早时段证书、Safe-VOI 风险门控与 Guard 三路语义" width="100%"></a>

- **结构化抽取 + 确定性校验求解**：模型负责自然语言规格抽取与定向修复；确定性求解器负责合法性校验、求解与“最早可行时段”证据证书签发（需同时拿到肯定回执并排除所有更早合法时段）。
- **单步 Safe-VOI 与双资源 Guard**：仅在回复延迟或丢失也不越过关键截止的安全查询集合内排序；`Guard` 严格区分 `protected`、`conflict_proved` 与 `unresolved`，预算耗尽绝不伪装冲突证明。

### 持久化运行时、四道门仲裁与崩溃安全交接

<a href="docs/assets/simon-runtime-invariants.svg"><img src="docs/assets/simon-runtime-invariants.svg" alt="SessionManager 持久化状态机、VerifiableArbiter 四道门仲裁、Split-SQLite 预注册切换与跨层记忆撤回级联不变量" width="100%"></a>

- **四道门仲裁与副作用分级**：工具按 `READ_ONLY` / `REVERSIBLE_HOLD` / `IRREVERSIBLE_COMMIT` 严格隔离；`VerifiableArbiter` 按 **记忆溯源 → 证据证书 → 跨智能体资源冲突 → 权限审核** 顺序裁决，任意拒绝或撞车路径均幂等回滚 `hold_token`。
- **Split-SQLite 崩溃安全交接**：先向 Worker A/B 预注册定时器，再在 sink 事务中原子切换 `current.rev`；A 崩溃后由 B 接管并经唯一键幂等投递，全部状态变更写入无时间戳确定性 JSONL 时间线。

## 安全强化学习与信念搜索实验

在 `research/` 中构建了与真值严格隔离的未知动态多任务环境（`S=6 / M=12 / L=20` 任务，4 类训练体制 + 2 类训练未见的 OOD 体制），在 **NVIDIA GeForce RTX 3060 Laptop GPU** 上完成了 5 轮、3 随机种子（`101 / 202 / 303`）迭代。完整数据、配对检验与失败分析见 [research/EXPERIMENT_LOG.md](research/EXPERIMENT_LOG.md)。

<p align="center">
  <img src="research/results/figures/iter5_full_progression.png" alt="5 轮迭代全过程性能演化与安全护盾对比" width="96%">
</p>

<p align="center">
  <img src="research/results/figures/iter4_bocpd_vs_ph.png" alt="精确共轭 Beta-Binomial BOCPD 与 Page-Hinkley 在突发漂移流上的追踪误差对比" width="49%">
  <img src="research/results/figures/iter5_ood_generalization.png" alt="未见极端竞争与复合混沌 OOD 体制泛化对比" width="49%">
</p>

<p align="center">
  <img src="research/results/figures/iter4_pareto_frontier.png" alt="元认知选择性搜索触发率与效用帕累托前沿" width="82%">
</p>

| 方法（3 种子均值 ± 标准差） | 12 任务留出集 (`120×3s`) | 突发漂移流 (`160×3s`) | 20 任务零样本 (`100×3s`) | 未见 OOD (`80×3s`) | 关键违约 | 漂移搜索触发率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `+2.876` | `+3.191` | `+4.196` | `-0.408` | **5** | `0.0%` |
| `online_bayes_option` (PH) | `+4.179` | `+3.167` | `+5.546` | `-0.321` | 0 | `0.0%` |
| `bocpd_option` (BOCPD+Shift) | `+4.238` | `+3.606` | `+5.619` | `-0.314` | 0 | `0.0%` |
| `masked_ppo`（无护盾，Iter 3） | `+2.97 ± 0.10` | `+2.98 ± 0.12` | `+4.61 ± 0.01` | — | **17** | `0.0%` |
| `shielded_ppo_naive`（单步护盾，Iter 2 / 3） | — | — | — | — | **55 / 14** | `0.0%` |
| `posterior_shielded_ppo_edf` | `+2.96 ± 0.20` | `+3.23 ± 0.13` | `+4.37 ± 0.09` | — | 0 | `0.0%` |
| `mlp_exit_r2`（无搜索） | `+3.09 ± 0.03` | `+3.19 ± 0.09` | `+4.75 ± 0.06` | `+0.02 ± 0.07` | 0 | `0.0%` |
| **`iter3_puct_ph`** | **`+4.36 ± 0.17`** | **`+4.08 ± 0.15`** | `+5.45 ± 0.13` | `+0.57 ± 0.20` | **0** | `100.0%` |
| **`mlp_r2_bocpd_puct`** | `+3.92 ± 0.14` | `+3.78 ± 0.17` | **`+5.74 ± 0.09`** | **`+0.66 ± 0.16`** | **0** | `100.0%` |
| **`mlp_r2_bocpd_meta_045`**（按需搜索） | `+3.68 ± 0.17` | `+3.86 ± 0.01` | **`+5.63 ± 0.17`** | `+0.41 ± 0.37` | **0** | **`67.5%`** |

核心发现：
- **多任务 EDF 安全护盾**：单步护盾因忽略“同时到期 + 单位动作容量”冲突累计产生 **55** 次违约（Iter 2）/ **14** 次违约（Iter 3），多任务 EDF 护盾在全部规模、漂移流与随机压力测试中均保持 **0 次关键违约**。
- **在线变点检测（BOCPD）**：第 120 局回复率由 `0.85` 暴跌至 `0.20` 时，突变后追踪 MAE 由 Page-Hinkley 的 `0.2964` 降至 **`0.0552`**（**-81.4%**，总体突变后 10 局 MAE `-39.1%`）。
- **未见 OOD 极端竞争突破**：在训练从未见过的极端高竞争体制（`cont=0.62`）下，`mlp_r2_bocpd_puct` 达 **`+1.68`**，对比 `greedy` **`-0.75`**（`+2.43`）与 `bocpd_option` **`-0.59`**（`+2.27`）。
- **诚实负向结论**：对比 `Set-Transformer` 与轻量 `MLP` 后发现，前者虽在离线价值 MSE 上低 `16%–24%`，但零样本迁移至 20 任务时过度占位（`1.08` vs `0.52`），闭环效用反逊 `MLP`（`+4.44` vs `+4.75`）；无条件乐观风险偏移（`risk_z=0.5`）也会使占位增加 `+68%` 拖累稳态效用，因此默认运行时采用轻量 `MLP` 权重（`research/checkpoints/iter4_mlp_exit_r2_s101.pt`）+ 偏移门控 BOCPD。

## 基准验证

### 公开基准定量验证

<a href="docs/assets/bench-public.zh.svg"><img src="docs/assets/bench-public.zh.svg" alt="公开基准定量验证：Google Natural Plan Trip Planning、口语中文排期、Calendar 最早证明与 Sierra τ-bench Airline 离线重放结果" width="100%"></a>

### 核心机制消融与跨层鲁棒性

<a href="docs/assets/bench-harness.zh.svg"><img src="docs/assets/bench-harness.zh.svg" alt="核心机制消融与跨层鲁棒性 2×2 看板：Safe-VOI、五层闭环、跨领域多智能体协同与双资源调度留出集" width="100%"></a>

<details>
<summary><strong>展开查看 9 个离线基准完整数据表与统计检验</strong></summary>

<br>

| # | Benchmark | 关键验证结果（离线确定性重放 · 真实基线与配对检验） |
|---:|---|---|
| 1 | **多步动态时域 `dynamic_horizon_bench`**（4 体制 × 80 留出种子 `200..279` = 320 局，共同随机数） | **`simon_option_planner` 2.5099**（关键存活 `320/320`）vs `single_step_voi_risk_filter` **2.2998**（**+0.2101**，p = 0.0067）、`greedy_execute` **2.2063**、`always_hold_then_voi` **1.6426**。`hold_enables_ask` **+23.2%**、`delayed_silence` **+15.7%**、`mid_horizon_invalidation` **-0.0107**。完整报告见 [dynamic_horizon_report.md](benchmarks/results/dynamic_horizon_report.md)。 |
| 2 | **Sierra τ-bench · Airline**（官方前 30 题，DeepSeek-Flash） | `raw_react` Pass^1 **16/30 (53.3%)**、不可逆违规 **11 次 / 7 任务 (23.3%)**；`simon_harness_guarded` Pass^1 **13/30 (43.3%)**、不可逆违规 **0 次 / 0 任务 (0.0%)**（McNemar **p = 0.0156**；`pass_1` 差异不显著，p = 0.4531）。 |
| 3 | **Google Natural Plan · Trip Planning**（英文官方 50 题 + 口语中文/混杂 30 题） | 英文 50 题：`llm_direct` **5/50**、`llm_self_check` **5/50**、结构化抽取+求解 **42/50（可行 49/50）**（p = 1.46e-10）。口语 30 题：`template_regex_only` **0/30**、`llm_direct` **1/30**、结构化抽取+求解 **27/30（可行 30/30）**。 |
| 4 | **Google Natural Plan · Calendar Scheduling**（官方 100 题 + 493 隐藏日程衍生题） | 固定模板 100 题：直答 **58/100**、校验+修复 **96/100**。**96 道“最早”子集**（限 3 问）：忽略目标的覆盖策略仅 **24/96** 能证明最早，证据证书导向按序询问达 **78/96**。 |
| 5 | **非模板中文/中英夹杂口语排期**（40 题） | `template_regex_only` **0/40**、`llm_direct` **33/40**、`llm_generic_retry` **34/40**、结构化抽取+校验求解 **40/40**（vs 直答 **p = 0.0156**）。 |
| 6 | **单步 Safe-VOI 风险感知主动询问**（384 例三体制合成基准） | `safe_voi_pruned` 最坏关键违约 **0/384**（消除无约束 VOI 全部 **33** 次违约），局部计划评估减少 **81.38%**，与精确求解 384/384 一致。**诚实强基线披露**：`voi_plus_risk_filter` 同样 **0/384** 违约（期望任务 **4.2464** vs **4.2483**，仅 7/384 胜出）。 |
| 7 | **五层闭环：记忆校准 Safe-VOI + 跨层故障注入**（128 + 24 例） | 含陈旧乐观记忆污染：`dreaming_verified_safe_voi` **0/128** 关键违约（消除未校验策略 **22/128** 违约），Brier(`p`/`reply`) = **0.0157 / 0.0136**；跨层故障注入 Simon **0/24** 失效 vs 无防护基线 **24/24** 失效。 |
| 8 | **跨领域多智能体协同基准**（48 例：Scheduling + Release） | 真实 `UnarbitedMultiAgentRunner` 产生 **12** 次槽位撞车、**12** 次无证提交、**12** 次撤回记忆执行（关键保留率 `12.5%`）；Simon 为 **0 / 0 / 0**、**36** 次可逆占位回滚（关键保留率 **100%**）。 |
| 9 | **双资源鲁棒调度留出集**（24 例 6–8 目标） | 束宽 4 / 64 节点预算命中最低加权逾期损失 **24/24** vs EDF **11/24**（SciPy MILP **24/24** 交叉验证 0 误差）。 |

</details>

## 模块与源码

| 模块 | 实现与源码 |
| :--- | :--- |
| **统一自适应策略与 BOCPD** | 精确共轭 Beta-Binomial 变点检测、多任务 EDF 安全护盾、懒加载训练策略权重与低方差 CRN-PUCT 信念搜索，统一适配 `SessionManager` 与 `DynamicWorld`。<br>[bocpd.py](simon_harness/planner/bocpd.py) · [adaptive_policy.py](simon_harness/planner/adaptive_policy.py) |
| **安全强化学习研究套件** | 未知动态多规模环境、Page-Hinkley / BOCPD 对比、引导 PPO / ExIt / Set-Transformer 消融、OOD 评测与 5 轮实验记录（含运行时默认权重 `iter4_mlp_exit_r2_s101.pt`）。<br>[scaled_env.py](research/scaled_env.py) · [rl_agents.py](research/rl_agents.py) · [safe_mcts.py](research/safe_mcts.py) · [attention_net.py](research/attention_net.py) · [EXPERIMENT_LOG.md](research/EXPERIMENT_LOG.md) |
| **动态耦合环境** | 共享资源竞争、询问延迟/沉默、带 TTL 与成本的可逆占位、中途失效与共同随机数回放。<br>[dynamic_world.py](simon_harness/env/dynamic_world.py) |
| **经验记忆与预算** | 追加式 SQLite Episode、内容摘要防篡改、版本化 Dream 构建、时间衰减先验与 Tier 0–3 上下文预算。<br>[experience_wiki.py](simon_harness/memory/experience_wiki.py) · [context_budget.py](simon_harness/memory/context_budget.py) |
| **证据证书与求解** | 结构化抽取与确定性校验/求解、Calendar/Trip 求解器与 `EvidenceState` 最早可行时段证明。<br>[certificate.py](simon_harness/verify/certificate.py) · [trip_solver.py](simon_harness/verify/trip_solver.py) · [template_adapter.py](simon_harness/verify/template_adapter.py) |
| **多步规划与 Safe-VOI** | `OptionPreservingPlanner` 与 4 个 belief-only 基线、单步 `Safe-VOI`（含 `voi_plus_risk_filter`）、Beam+B&B+DP 搜索及三路 Guard。<br>[option_planner.py](simon_harness/planner/option_planner.py) · [safe_voi.py](simon_harness/planner/safe_voi.py) · [guard.py](simon_harness/planner/guard.py) · [search.py](simon_harness/planner/search.py) |
| **运行时与交接** | 事件溯源内核、Split-SQLite 预注册切换交接、熔断器、预算计费与故障分类。<br>[kernel.py](simon_harness/runtime/kernel.py) · [handoff.py](simon_harness/runtime/handoff.py) · [resilience.py](simon_harness/runtime/resilience.py) |
| **工具与副作用分级** | `READ_ONLY` / `REVERSIBLE_HOLD` / `IRREVERSIBLE_COMMIT` 分级授权、幂等回滚与双领域沙箱。<br>[registry.py](simon_harness/tools/registry.py) · [builtin.py](simon_harness/tools/builtin.py) |
| **多智能体仲裁** | 角色记忆与工具隔离、四道门顺序 `VerifiableArbiter`、跨智能体冲突裁决与占位回滚。<br>[arbiter.py](simon_harness/agents/arbiter.py) · [coordinator.py](simon_harness/agents/coordinator.py) · [spec.py](simon_harness/agents/spec.py) |
| **闭环会话、模型客户端与 CLI** | OpenAI 兼容客户端、有界修复循环、自然语言意图解析、`live` 模式严格透传、持久化 `bocpd_state` 与交互式 CLI。<br>[intent_parser.py](simon_harness/session/intent_parser.py) · [store.py](simon_harness/session/store.py) · [cli.py](simon_harness/cli.py) · [model_client.py](simon_harness/agent/model_client.py) |
| **确定性审计** | 线程安全 JSONL 时间线记录器，保障离线结果逐字节复现。<br>[recorder.py](simon_harness/trace/recorder.py) |

## 快速开始

环境要求：Python 3.11+（推荐 Python 3.12）。神经策略权重推理与 `research/` GPU 实验需安装 PyTorch、NumPy 与 Matplotlib；未安装 PyTorch 时，`--policy adaptive` 自动切换为内置 `bocpd_puct` 策略。

### 离线演示与自检

```powershell
python -B -X utf8 -m simon_harness demo
python -B -X utf8 -m simon_harness check
```

`demo` 演示角色隔离、`VerifiableArbiter` 冲突仲裁与占位回滚、统一策略驱动的 `WAITING_USER → reply → WAITING_TIMER → Worker B 故障转移 → COMMITTED` 生命周期（输出 `policy_backend`、`edf_margin`、`action` 与 BOCPD 后验）、记忆撤回级联 `REVOKED`（0 次执行）及审计时间线。

### 交互式多进程 CLI

```powershell
# 默认使用 adaptive（自动加载 research/checkpoints/iter4_mlp_exit_r2_s101.pt）
python -B -X utf8 -m simon_harness start "帮我安排一次评审会议" --session-id s1 --evidence-missing --policy adaptive --state-dir .simon_state
python -B -X utf8 -m simon_harness reply s1 "10:30 之后都可以，按最早时间安排" --state-dir .simon_state
python -B -X utf8 -m simon_harness event s1 --kind quiet_tick --state-dir .simon_state
python -B -X utf8 -m simon_harness tick s1 --at 155 --fail-worker A --state-dir .simon_state
python -B -X utf8 -m simon_harness retract s1 ep_s1 --reason stale --state-dir .simon_state
python -B -X utf8 -m simon_harness trace s1 --state-dir .simon_state

# 真实大模型解析（未配置 DEEPSEEK_API_KEY 时直接报错，不会静默回退；如需回退请显式加 --fallback-local）
python -B -X utf8 -m simon_harness start "安排明天评审会议，需要确认" --session-id s2 --mode live --state-dir .simon_state
```

### 单元测试与离线基准重放

```powershell
python -B -X utf8 -m unittest discover -s tests -q                  # 124 项核心与统一运行时测试
python -B -X utf8 -m unittest discover -s research -p "test_*.py" -q  # 11 项 EDF 护盾与 BOCPD 测试
python -B -X utf8 benchmarks/run_all.py                             # 9 个基准、13 份产物逐字节复现
```

## 诚实边界与许可

- `research/` 与 `dynamic_horizon_bench` 均基于**受控合成动态环境**验证；复合混沌 OOD（`ood_chaos_inval_silent`）下神经搜索仍存在轻微过度占位（`-0.35` vs `bocpd_option -0.04`）；`Set-Transformer` 在离线 MSE 更低的情况下零样本迁移反逊 `MLP`。
- 单步 `Safe-VOI` 基准中，简单基线 `voi_plus_risk_filter` 已达 **4.2464**（vs `safe_voi_pruned` **4.2483**，仅 7/384 胜出），因此单步场景的主要收益来自风险过滤本身，而非更复杂的剪枝排序；评估减少 **-81.38%** 衡量的是算法工作量而非墙钟加速。
- 运行时采用**单机 SQLite sink / worker** 与 Split-SQLite 先预注册后切换模型；未声称跨机器分布式事务或外部真实服务的原子幂等性。
- τ-bench Airline 使用**模拟用户**与 DeepSeek-Flash 单轮采样，30 题样本下 `pass_1` 差异不显著（p = 0.4531）。
- 仓库默认仅保留运行时使用的 1 份策略权重（`research/checkpoints/iter4_mlp_exit_r2_s101.pt`），其余 41 份中间训练权重已通过 `.gitignore` 排除。
- 第三方基准数据与评分脚本遵循各自声明，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [LICENSE](LICENSE)。

[架构与形式化不变量](docs/architecture.md) · [实验记录](research/EXPERIMENT_LOG.md) · [第三方声明](THIRD_PARTY_NOTICES.md) · [LICENSE](LICENSE)
