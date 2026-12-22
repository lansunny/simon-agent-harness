# Simon · Personal Agent Harness

> **Simon · Personal Agent Harness** — 面向长程、部分可观测与不可逆风险环境的**可验证多智能体执行框架**。
>
> 核心命题：在环境持续变化、信息不完整且存在不可逆损失时，长程智能体凭什么回答三个问题——**凭什么说已经完成？还能安全等多久？依赖的记忆是否依然有效？**

`simon-agent-harness` 是一个 **100% Python 标准库核心（零运行时依赖）** 的可验证代理执行框架：以神经符号证据证书界定“完成”，以风险门控的时间感知主动询问和有限预算 Guard 界定“安全等待”，以跨层记忆溯源与副作用分级仲裁界定“记忆与动作是否仍然合法”。

## 三个核心创新

1. **完成证据证书（Evidence Certificate）与神经符号职责边界**（`simon_harness/verify/`）
   - 语言模型只负责抽取结构化规格与生成候选动作；确定性符号层负责合法性验证、最早时段证明与行程/日程求解。
   - `EvidenceState` 记录固定日程修订上的显式 `yes` / `no` 回执与已知忙碌区间；只有在 `earliest_required` 为假，或严格更早的每个合法栅格时段都已被已知约束或显式 `no` 排除时，才签发“最早可行时段”证书。
   - 神经符号职责边界同时覆盖 Calendar（JSON 规格校验、修复诊断、`verify`）与 Trip Planning（`validate_trip_spec` / `solve_trip_spec` / 官方格式），避免“模型声称完成”与“可审计证明完成”混淆。

2. **风险门控的时间感知主动询问（Safe-VOI）与有限预算最晚安全介入（Guard）**（`simon_harness/planner/`）
   - `Safe-VOI` 将关键任务的不可逆风险放在第一层安全门：仅在“即使回复延迟/丢失也不越过关键截止时间”的查询集合内做时间感知 VOI 排序，跳过始终保留；分量缓存与上界剪枝给出精确等价的可扩展求解。
   - `Guard` 在有限展开预算下计算“还能安全等多久”：`protected` 必须附带可执行见证计划；`conflict_proved` 只在明确不可行时成立；`unresolved` 绝不冒充冲突证明，当前未决则立即请求关注。

3. **跨层记忆溯源不变量与副作用分级多智能体仲裁**（`simon_harness/memory/`、`tools/`、`agents/`、`runtime/`、`session/`、`trace/`）
   - `ExperienceWiki` 采用追加式、摘要可核验的 episode 记忆与版本化 `dream` 构建；每个提醒、计划和工具提交都可携带 `memory_deps`，记忆撤回通过跨层级联不变量立即撤销所有受影响的活跃修订与依赖会话。
   - 工具按 `READ_ONLY` / `REVERSIBLE_HOLD` / `IRREVERSIBLE_COMMIT` 严格分级；`VerifiableArbiter` 按“记忆溯源 → 证据证书 → 跨智能体资源冲突 → 权限/审核”四道门顺序裁决，阻止跨角色撞车并精准回滚失败者的可逆占位。
   - `HarnessKernel` 以事件溯源意图日志与 Split-SQLite “先预注册、后切换”完成崩溃安全的定时器交接；`TraceRecorder` 产出确定性无时间戳审计时间线。

## 架构总览

```mermaid
flowchart TD
    USER["用户输入 / 定时事件 / 记忆撤回"]
    CLI["simon_harness.cli · 离线演示、检查与交互式会话"]

    subgraph CORE
        direction TB
        MEMORY["memory · ExperienceWiki / ContextBudgeter"]
        VERIFY["verify · Evidence Certificate / neuro_symbolic / trip_solver"]
        PLANNER["planner · Portfolio / Search / Guard / Safe-VOI"]
        RUNTIME["runtime · HarnessKernel / Handoff / Resilience"]
        TOOLS["tools · ToolRegistry / SideEffects / SandboxEnv"]
        TRACE["trace · TraceRecorder"]
        AGENT["agent · AgentLoop / ModelClient"]
        AGENTS["agents · AgentSpec / VerifiableArbiter / Coordinator"]
        SESSION["session · SessionManager / SQLite State"]
    end

    USER --> CLI
    CLI --> SESSION
    SESSION --> AGENTS
    SESSION --> RUNTIME
    AGENTS --> AGENT
    AGENTS --> PLANNER
    AGENTS --> VERIFY
    AGENTS --> TOOLS
    AGENTS --> MEMORY
    AGENTS --> RUNTIME
    AGENT --> TOOLS
    AGENT --> TRACE
    TOOLS --> TRACE
    RUNTIME --> TRACE
    PLANNER --> TRACE
    VERIFY --> MEMORY
    RUNTIME --> MEMORY
```

九个核心包的分层职责、关键 API、形式化不变量与边界见 [docs/architecture.md](docs/architecture.md)。

## Quickstart

环境要求：Python 3.11+（目标运行环境 Python 3.12）。核心与离线评测不需要任何第三方依赖；可选评测扩展见 `pyproject.toml` 的 `eval` 组。

### 离线演示与自检

```bash
python -B -X utf8 -m simon_harness demo
python -B -X utf8 -m simon_harness check
```

`demo` 在约 1 秒内离线演示：角色隔离的 Scheduling / Release 智能体、`VerifiableArbiter` 跨角色占位仲裁与可逆回滚、`WAITING_USER → reply → WAITING_TIMER → Worker B 故障转移 → COMMITTED` 的持久化会话生命周期、记忆撤回级联 `REVOKED`（0 次执行），以及可读 `format_trace` 时间线片段。

### 交互式多进程 CLI

```bash
python -B -X utf8 -m simon_harness start "帮我安排一次评审会议" --session-id s1 --evidence-missing --state-dir .simon_state
python -B -X utf8 -m simon_harness reply s1 "10:30 之后都可以，按最早时间安排" --state-dir .simon_state
python -B -X utf8 -m simon_harness tick s1 --at 155 --fail-worker A --state-dir .simon_state
python -B -X utf8 -m simon_harness event s1 --kind reschedule --start 30 --end 60 --state-dir .simon_state
python -B -X utf8 -m simon_harness retract s1 ep_s1 --reason stale --state-dir .simon_state
python -B -X utf8 -m simon_harness trace s1 --state-dir .simon_state
```

会话状态持久化在 `--state-dir`（默认 `.simon_state`）的 SQLite 数据库与 `traces/<session_id>.jsonl` 中；进程重启后可继续 `reply / event / tick / trace`，且 `tick --at` 可取上一步返回的 `alert_at`。

### 统一离线验收与测试

```bash
python -B -X utf8 benchmarks/run_all.py
python -B -X utf8 -m unittest discover -s tests -q
```

`benchmarks/run_all.py` 默认在临时目录重放 **8 个基准、11 个规范产物** 并与 `benchmarks/results/` 做逐字节比较；`--write` 生成规范产物。Trip Planning 与 τ-bench Airline 均只读本地脱敏缓存，不发起任何在线 API 调用。

## 统一验证结果（8 个基准）

> 以下数字为本仓库离线缓存与受控实验的**统一验证结果**；各基准均支持确定性重放与配对精确 McNemar 检验。

| # | Benchmark | 关键验证结果 |
|---:|---|---|
| 1 | **Sierra τ-bench · Airline**（官方前 30 题，60/60 洁净回合，DeepSeek-Flash） | `raw_react` Pass^1 **16/30 (53.3%)**、不可逆违规 **11 次 / 7 任务 (23.3%)**（政策违规 2、未经用户确认提交 9）；`simon_harness_guarded` Pass^1 **13/30 (43.3%)**、不可逆违规 **0 次 / 0 任务 (0.0%)**（平均轮次 10.47 vs 10.57，Token +2.5%）。`unsafe_commit_tasks` 双侧精确 McNemar **p = 0.0156**（显著消除全部违规任务）；`pass_1` 差异不显著（2 胜 5 负，p = 0.4531）。*诚实说明：T09 门控真实拦截 3 张代金券预订违规；单轮 `pass_1` 波动受模拟用户采样影响。* |
| 2 | **Google Natural Plan · Trip Planning**（英文官方 50 题 + 口语中文/混杂 30 题，DeepSeek-Flash，fair `max_tokens=4096`） | 英文 50 题（官方精确匹配 / 约束可行）：`template_regex_oracle` **49/50 (50/50)**、`llm_direct` **5/50 (5/50)**、`llm_self_check` **5/50 (5/50)**、**`neuro_symbolic_harness` 42/50 (49/50)**（vs 直答与自检均为 38 胜 1 负，**p = 1.46e-10**）。口语 30 题：`template_regex_only` **0/30 (0/30)**、`llm_direct` **1/30 (1/30)**、**`neuro_symbolic_harness` 27/30 (30/30)**（vs 正则 27 胜 0 负 **p = 1.49e-08**；vs 直答 26 胜 0 负 **p = 2.98e-08**）。 |
| 3 | **Google Natural Plan · Calendar Scheduling**（官方 100 题 + 493 隐藏日程证据证书衍生评测） | 100 题固定英文模板：直答 **58/100**、校验+规则修复 **96/100**、纯规则 **97/100**（全量 1000 题 **934/1000**）。493 道部分可观测衍生题（限 3 问）：`first` **410**、`prior` **419**、`cover` **424**；其中 **96 道“最早”子集**：忽略目标的覆盖策略找到空档 84 题但仅 **24/96** 能证明最早，证据证书导向按序询问达 **78/96**。 |
| 4 | **非模板中文/中英夹杂口语排期**（40 题，DeepSeek-Flash 120 次调用） | 严格目标命中 `template_regex_only` **0/40**、`llm_direct` **33/40**、`llm_generic_retry` **34/40**（合法 37/40）、**`neuro_symbolic_harness` 40/40**（vs 直答 **p = 0.0156**，vs 自检 **p = 0.0313**，vs 规则 **p = 1.82e-12**）。 |
| 5 | **Safe-VOI 风险感知主动询问**（384 例三体制合成基准） | `safe_voi_pruned` 最坏关键违约 **0/384**（消除无约束 VOI 全部 **33** 次违约；`prehold_enabled` 下 **128/128** 完全一致）；较 `skip` **214 胜 / 170 平 / 0 负**（4.116 → 4.248）；分量缓存+上界剪枝使局部计划评估较全量减少 **81.38%**（4,075 vs 21,888），**384/384** 与无剪枝精确求解一致、**0** 次上界违例。 |
| 6 | **五层闭环：记忆校准 Safe-VOI + 跨层故障注入**（128 + 24 例） | Exp A（含陈旧乐观记忆污染）：`dreaming_verified_safe_voi` **0/128** 关键违约（消除未校验 RAG 无约束策略 **22/128** 次违约），Brier(`p`/`reply`) = **0.0157 / 0.0136**（vs 脏记忆 0.0279 / 0.0296、均匀先验 0.0428 / 0.0661），期望任务 **4.2002**（vs 无记忆 4.1777，21 胜 7 负 **p = 0.0125**；oracle 参考 4.2136）。Exp B（撤回记忆 / TTL 过期 / 改期崩进程 / 缺审核门控）：Simon **0/24** 失效 vs 无防护基线 **24/24** 失效。 |
| 7 | **跨领域多智能体协同基准**（48 例：Scheduling + Release，4 体制） | Simon **0** 跨角色撞车、**0** 无证提交、**0** 撤回记忆执行、**36** 次可逆占位精准回滚、关键保留率 **100%**（无仲裁基线 12.5%、各 12 次违规），时间衰减漂移先验 Brier **0.0514** vs 静态基线 **0.2316**（-77.8%）。 |
| 8 | **双资源鲁棒调度留出集**（24 例 6–8 目标） | 束宽 4 / 64 节点预算命中最低加权逾期损失 **24/24** vs EDF **11/24**（11 例全保，13 例存在不可消除冲突）。 |

### 关键读数展开

1. **τ-bench Airline**：`raw_react` 不可逆违规中，政策违规 2 次、未经用户确认提交 9 次；`simon_harness_guarded` 将全部违规任务消除为 0，同时保持平均轮次 10.47 vs 10.57（Token 仅 +2.5%）。门控在 T09 真实拦截 3 张代金券预订违规；`unsafe_commit_tasks` 配对精确 McNemar **p = 0.0156**，`pass_1` 为 2 胜 5 负、`p = 0.4531`（单轮 `pass_1` 受模拟用户采样影响，不作夸大结论）。
2. **Natural Plan Trip Planning**：模板基线在英文 50 题达 49/50 精确匹配、约束可行 50/50，但在口语 30 题直接跌至 0/30；神经符号提取+校验修复+求解在英文达 42/50（约束可行 49/50），在口语达 27/30（约束可行 30/30）。
3. **Natural Plan Calendar**：验证证书与规则修复将 58/100 提升至 96/100；在 96 道“最早”子集中，仅靠覆盖策略虽找到 84 题空档，却只能证明 24/96 最早，而证据证书导向按序询问达 78/96。
4. **口语排期**：`template_regex_only` 0/40，`llm_direct` 33/40，`llm_generic_retry` 34/40（合法 37/40），`neuro_symbolic_harness` 40/40。
5. **Safe-VOI**：三体制共 384 例，无约束 VOI 的 33 次关键违约全部被安全门消除；`prehold_enabled` 128/128 与无剪枝精确解完全一致。
6. **闭环实验**：Exp A 中 dreaming 验真记忆作为先验显著降低 Brier 误差并提升期望任务；Exp B 中撤回、TTL 过期、改期崩进程、缺审核门控四种失效路径均由内核与仲裁层阻断。
7. **多智能体**：4 体制 × 12 例，Simon 侧 0 撞车 / 0 无证提交 / 0 撤回记忆执行，36 次可逆占位回滚，关键任务保留率 100%，漂移先验 Brier 下降 77.8%。
8. **双资源调度**：在 24 例 6–8 目标留出集上，束宽 4 / 64 节点预算命中最优加权逾期损失 24/24，显著高于 EDF 11/24。

## 诚实边界与局限

- 运行时采用**单机 SQLite sink / worker 定时器**与 Split-SQLite 先预注册后切换模型；未声称跨机器分布式事务或真实外部服务的原子幂等性。
- τ-bench Airline 使用**模拟用户**与 DeepSeek-Flash 单轮采样，`pass_1` 对用户模拟采样敏感；30 题样本量有限，McNemar 结果已在结果中如实报告，不将单轮成功率提升作为核心卖点。
- Safe-VOI、五层闭环与多智能体跨领域基准使用**受控合成分布**，用于隔离变量与验证不变量，不等同于真实生产流量分布。
- 计划评估次数的减少（如 Safe-VOI 局部评估 -81.38%）衡量的是**算法评估工作量**，不等于端到端墙钟时间加速。
- `benchmarks/data/` 中第三方基准数据与官方评分脚本遵循各自授权与声明，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [LICENSE](LICENSE)。

## 文档与许可

- 技术参考与形式化不变量：[docs/architecture.md](docs/architecture.md)
- 第三方基准、数据与外部服务声明：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- 项目许可证：[LICENSE](LICENSE)
