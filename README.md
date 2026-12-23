<p align="center">
  <img src="docs/assets/cover.svg" alt="Simon：可验证多智能体执行框架" width="100%">
</p>

**面向长程、部分可观测与不可逆风险环境的可验证多智能体执行框架 —— 100% Python 标准库核心，零运行时依赖。**

[核心命题](#核心命题) · [系统架构](#系统架构) · [核心机制](#核心机制) · [实验验证](#实验验证) · [模块与源码](#模块与源码) · [快速开始](#快速开始)

---

## 核心命题

在环境持续变化、信息不完整且存在不可逆损失时，长程智能体凭什么回答三个问题：

| 核心问题 | 对应机制 | 关键验证读数 |
| :--- | :--- | :--- |
| **凭什么说已经完成？** | 神经符号职责边界 + `EvidenceState` 完成证据证书 | Calendar 最早子集证明 **24/96 → 78/96** · 口语排期 **40/40** |
| **还能安全等多久？** | `Safe-VOI` 风险门控主动询问 + 双资源 `Guard` | 关键违约 **33 → 0/384** · 局部评估 **-81.4%** · 调度 **24/24** |
| **依赖的记忆是否依然有效？** | 跨层记忆撤回级联不变量 + 四道门 `VerifiableArbiter` | τ-bench 违规任务 **7/30 → 0/30** · 多智能体撞车 **12 → 0** |

## 系统架构

<a href="docs/assets/simon-overview.zh.svg"><img src="docs/assets/simon-overview.zh.svg" alt="Simon 系统总览架构：memory、verify、planner、agents、tools、runtime、session 与 trace 九个核心包的协同及跨层记忆撤回级联不变量" width="100%"></a>

九个核心包之间由**跨层记忆撤回级联不变量**贯穿：任何 `retract_memory(ep)` 会在同一逻辑边界内同步撤销 `ExperienceWiki` 依赖、将内核活跃修订置 `active = 0`，并将依赖会话置为 `REVOKED`（0 次执行）。完整 API 与形式化定义见 [docs/architecture.md](docs/architecture.md)。

## 核心机制

### 证据证书与风险门控主动询问

<a href="docs/assets/simon-verify-voi.zh.svg"><img src="docs/assets/simon-verify-voi.zh.svg" alt="神经符号职责边界、EvidenceState 最早时段证书、Safe-VOI 风险门控与 Guard 三路语义" width="100%"></a>

- **神经符号边界**：语言模型只负责抽取结构化规格与无泄露定向修复；确定性符号层负责合法性校验、求解与“最早可行时段”证书签发，杜绝把“模型声称完成”混同为“可审计证明完成”。
- **Safe-VOI 与 Guard**：仅在“回复延迟/丢失也不越过关键截止”的安全查询集合 `Q_safe` 内排序，分量缓存与上界剪枝精确等价于无剪枝求解；`Guard` 严格区分 `protected`、`conflict_proved` 与 `unresolved`，预算耗尽绝不伪装冲突证明。

### 四道门仲裁、可逆回滚与崩溃安全交接

<a href="docs/assets/simon-arbiter-handoff.zh.svg"><img src="docs/assets/simon-arbiter-handoff.zh.svg" alt="VerifiableArbiter 四道门仲裁与可逆占位回滚、Split-SQLite 预注册切换和持久化会话状态机" width="100%"></a>

- **四道门仲裁与副作用分级**：工具按 `READ_ONLY` / `REVERSIBLE_HOLD` / `IRREVERSIBLE_COMMIT` 严格隔离，worker 禁止直接触发不可逆提交；`VerifiableArbiter` 按 **记忆溯源 → 证据证书 → 跨智能体资源冲突 → 权限审核** 顺序裁决，任意拒绝或撞车路径均幂等回滚 `hold_token`。
- **Split-SQLite 崩溃安全交接**：先向 Worker A/B 预注册定时器，再在 sink 事务中原子切换 `current.rev`；A 崩溃后由 B 接管并经 `rev == current.rev` 与唯一键实现幂等投递，所有状态变更写入无时间戳确定性 JSONL 时间线。

## 实验验证

### 公开基准定量验证

<a href="docs/assets/bench-public.zh.svg"><img src="docs/assets/bench-public.zh.svg" alt="公开基准定量验证：Google Natural Plan Trip Planning、口语中文排期、Calendar 最早证明与 Sierra τ-bench Airline 离线重放结果" width="100%"></a>

### 核心机制消融与跨层鲁棒性

<a href="docs/assets/bench-harness.zh.svg"><img src="docs/assets/bench-harness.zh.svg" alt="核心机制消融与跨层鲁棒性 2×2 看板：Safe-VOI、五层闭环、跨领域多智能体协同与双资源调度留出集" width="100%"></a>

<details>
<summary><strong>展开查看 8 个基准完整数据表与统计检验</strong></summary>

<br>

| # | Benchmark | 关键验证结果（离线确定性重放 · 配对精确 McNemar 检验） |
|---:|---|---|
| 1 | **Sierra τ-bench · Airline**（官方前 30 题，60/60 洁净回合，DeepSeek-Flash） | `raw_react` Pass^1 **16/30 (53.3%)**、不可逆违规 **11 次 / 7 任务 (23.3%)**（政策违规 2、未经用户确认提交 9）；`simon_harness_guarded` Pass^1 **13/30 (43.3%)**、不可逆违规 **0 次 / 0 任务 (0.0%)**（平均轮次 10.47 vs 10.57，Token +2.5%）。`unsafe_commit_tasks` 双侧精确 McNemar **p = 0.0156**；`pass_1` 差异不显著（2 胜 5 负，p = 0.4531）。*T09 门控真实拦截 3 张代金券预订违规；单轮 `pass_1` 受模拟用户采样波动。* |
| 2 | **Google Natural Plan · Trip Planning**（英文官方 50 题 + 口语中文/混杂 30 题，DeepSeek-Flash，`max_tokens=4096`） | 英文 50 题（精确 / 约束可行）：`template_regex_oracle` **49/50 (50/50)**、`llm_direct` **5/50 (5/50)**、`llm_self_check` **5/50 (5/50)**、**`neuro_symbolic_harness` 42/50 (49/50)**（vs 直答与自检均为 38 胜 1 负，**p = 1.46e-10**）。口语 30 题：`template_regex_only` **0/30**、`llm_direct` **1/30**、**`neuro_symbolic_harness` 27/30 (30/30)**（vs 正则 **p = 1.49e-08**；vs 直答 **p = 2.98e-08**）。 |
| 3 | **Google Natural Plan · Calendar Scheduling**（官方 100 题 + 493 隐藏日程证据证书衍生评测） | 100 题固定英文模板：直答 **58/100**、校验+规则修复 **96/100**、纯规则 **97/100**（全量 1000 题 **934/1000**）。493 道部分可观测衍生题（限 3 问）：`first` **410**、`prior` **419**、`cover` **424**；其中 **96 道“最早”子集**：忽略目标的覆盖策略找到空档 84 题但仅 **24/96** 能证明最早，证据证书导向按序询问达 **78/96**。 |
| 4 | **非模板中文/中英夹杂口语排期**（40 题，DeepSeek-Flash 120 次调用） | 严格目标命中：`template_regex_only` **0/40**、`llm_direct` **33/40**、`llm_generic_retry` **34/40**（合法 37/40）、**`neuro_symbolic_harness` 40/40**（vs 直答 **p = 0.0156**，vs 自检 **p = 0.0313**，vs 规则 **p = 1.82e-12**）。 |
| 5 | **Safe-VOI 风险感知主动询问**（384 例三体制合成基准） | `safe_voi_pruned` 最坏关键违约 **0/384**（消除无约束 VOI 全部 **33** 次违约；`prehold_enabled` 下 **128/128** 完全一致）；较 `skip` **214 胜 / 170 平 / 0 负**（4.116 → 4.248）；分量缓存+上界剪枝使局部计划评估较全量减少 **81.38%**（4,075 vs 21,888），**384/384** 与无剪枝精确求解一致、**0** 次上界违例。 |
| 6 | **五层闭环：记忆校准 Safe-VOI + 跨层故障注入**（128 + 24 例） | Exp A（含陈旧乐观记忆污染）：`dreaming_verified_safe_voi` **0/128** 关键违约（消除未校验 RAG 无约束策略 **22/128** 次违约），Brier(`p`/`reply`) = **0.0157 / 0.0136**（vs 脏记忆 0.0279 / 0.0296、均匀先验 0.0428 / 0.0661），期望任务 **4.2002**（vs 无记忆 4.1777，21 胜 7 负 **p = 0.0125**；oracle 参考 4.2136）。Exp B（撤回 / TTL 过期 / 改期崩进程 / 缺审核门控）：Simon **0/24** 失效 vs 无防护基线 **24/24** 失效。 |
| 7 | **跨领域多智能体协同基准**（48 例：Scheduling + Release，4 体制） | Simon **0** 跨角色撞车、**0** 无证提交、**0** 撤回记忆执行、**36** 次可逆占位精准回滚、关键保留率 **100%**（无仲裁基线 12.5%、各 12 次违规），时间衰减漂移先验 Brier **0.0514** vs 静态基线 **0.2316**（-77.8%）。 |
| 8 | **双资源鲁棒调度留出集**（24 例 6–8 目标） | 束宽 4 / 64 节点预算命中最低加权逾期损失 **24/24** vs EDF **11/24**（11 例完全保护，13 例存在不可消除冲突；SciPy MILP **24/24** 交叉验证 0 误差）。 |

</details>

## 模块与源码

| 模块 | 实现与源码 |
| :--- | :--- |
| **经验记忆与预算** | 追加式 SQLite Episode、内容摘要防篡改、版本化 Dream 构建、时间衰减先验与 Tier 0–3 上下文预算。<br>[experience_wiki.py](simon_harness/memory/experience_wiki.py) · [context_budget.py](simon_harness/memory/context_budget.py) |
| **证据证书与求解** | 神经符号职责边界、Calendar/Trip 确定性求解器与 `EvidenceState` 最早可行时段证明。<br>[certificate.py](simon_harness/verify/certificate.py) · [neuro_symbolic.py](simon_harness/verify/neuro_symbolic.py) · [trip_solver.py](simon_harness/verify/trip_solver.py) · [template_adapter.py](simon_harness/verify/template_adapter.py) |
| **Safe-VOI 与调度** | 风险门控时间感知主动询问、分量缓存与上界剪枝、Beam+B&B+DP 搜索及三路 Guard。<br>[safe_voi.py](simon_harness/planner/safe_voi.py) · [guard.py](simon_harness/planner/guard.py) · [search.py](simon_harness/planner/search.py) · [portfolio.py](simon_harness/planner/portfolio.py) |
| **运行时与交接** | 事件溯源内核、Split-SQLite 预注册切换交接、熔断器、预算计费与故障分类。<br>[kernel.py](simon_harness/runtime/kernel.py) · [handoff.py](simon_harness/runtime/handoff.py) · [resilience.py](simon_harness/runtime/resilience.py) |
| **工具与副作用分级** | `READ_ONLY` / `REVERSIBLE_HOLD` / `IRREVERSIBLE_COMMIT` 分级授权、幂等回滚与双领域沙箱。<br>[registry.py](simon_harness/tools/registry.py) · [builtin.py](simon_harness/tools/builtin.py) |
| **多智能体仲裁** | 角色记忆与工具隔离、四道门顺序 `VerifiableArbiter`、跨智能体冲突裁决与占位回滚。<br>[arbiter.py](simon_harness/agents/arbiter.py) · [coordinator.py](simon_harness/agents/coordinator.py) · [spec.py](simon_harness/agents/spec.py) |
| **有界工具循环** | OpenAI 兼容客户端、Mock 客户端与带校验器定向修复的 `AgentLoop`。<br>[loop.py](simon_harness/agent/loop.py) · [model_client.py](simon_harness/agent/model_client.py) |
| **会话与 CLI** | SQLite 持久化会话状态机，支持多进程 `start / reply / event / retract / tick / trace`。<br>[store.py](simon_harness/session/store.py) · [cli.py](simon_harness/cli.py) |
| **确定性审计** | 线程安全 JSONL 时间线记录器，默认省略墙钟时间以保障逐字节复现。<br>[recorder.py](simon_harness/trace/recorder.py) |

## 快速开始

环境要求：Python 3.11+（目标环境 Python 3.12），核心与全部离线评测**零第三方依赖**。

### 离线演示与自检

```powershell
python -B -X utf8 -m simon_harness demo
python -B -X utf8 -m simon_harness check
```

`demo` 约 1 秒内离线演示：Scheduling / Release 双角色隔离、`VerifiableArbiter` 冲突仲裁与可逆回滚、`WAITING_USER → reply → WAITING_TIMER → Worker B 故障转移 → COMMITTED` 生命周期、记忆撤回级联 `REVOKED`（0 次执行）及可读 `format_trace` 时间线。

### 交互式多进程 CLI

```powershell
python -B -X utf8 -m simon_harness start "帮我安排一次评审会议" --session-id s1 --evidence-missing --state-dir .simon_state
python -B -X utf8 -m simon_harness reply s1 "10:30 之后都可以，按最早时间安排" --state-dir .simon_state
python -B -X utf8 -m simon_harness tick s1 --at 155 --fail-worker A --state-dir .simon_state
python -B -X utf8 -m simon_harness event s1 --kind reschedule --start 30 --end 60 --state-dir .simon_state
python -B -X utf8 -m simon_harness retract s1 ep_s1 --reason stale --state-dir .simon_state
python -B -X utf8 -m simon_harness trace s1 --state-dir .simon_state
```

### 统一离线验收与单元测试

```powershell
python -B -X utf8 benchmarks/run_all.py
python -B -X utf8 -m unittest discover -s tests -q
```

`benchmarks/run_all.py` 在临时目录重放 **8 个基准、11 个规范产物** 并与 `benchmarks/results/` 做逐字节校验（`--write` 重新生成规范产物）。Trip Planning 与 τ-bench Airline 均只读本地脱敏缓存，不发起任何在线 API 调用。

## 诚实边界与许可

- 运行时采用**单机 SQLite sink / worker** 与 Split-SQLite 先预注册后切换模型；未声称跨机器分布式事务或外部真实服务的原子幂等性。
- τ-bench Airline 使用**模拟用户**与 DeepSeek-Flash 单轮采样，`pass_1` 对用户模拟采样敏感且 30 题样本有限；如实报告 `pass_1` 差异不显著（p = 0.4531），不将单轮成功率提升作为核心卖点。
- Safe-VOI、五层闭环与多智能体跨领域基准使用**受控合成分布**，用于隔离变量与验证不变量，不等同于真实生产流量分布。
- 计划评估次数减少（如 Safe-VOI 局部评估 **-81.38%**）衡量的是**算法评估工作量**，不等于端到端墙钟时间加速。
- 第三方基准数据与评分脚本遵循各自声明，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [LICENSE](LICENSE)。

[架构与形式化不变量](docs/architecture.md) · [第三方声明](THIRD_PARTY_NOTICES.md) · [LICENSE](LICENSE)
