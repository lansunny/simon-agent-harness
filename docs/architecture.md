# Simon 架构与形式化不变量

本文档是 `simon-agent-harness` 的技术参考：说明核心包（包括 `env/` 动态耦合环境、`bocpd.py` 在线变点检测、`adaptive_policy.py` 多任务 EDF 护盾与神经引导 CRN-PUCT、`option_planner.py` 多步前瞻规划器与 `intent_parser.py` 闭环意图解析）的职责、关键 API、跨层不变量，以及当前真实边界与开放研究方向。`benchmarks/` 中的评测脚本与脱敏缓存可离线重放；`research/` 目录包含 5 轮 GPU 实验代码、结果与图表。

## 1. 核心包

### 1.0 `simon_harness/env/`

**职责**：确定性多步耦合资源动态环境，支撑 `{HOLD, RELEASE, ASK, EXECUTE, WAIT, ESCALATE}` 统一动作空间。

**关键 API**（`dynamic_world.py`）

- `REGIMES = ("hold_enables_ask", "shared_contention", "delayed_silence", "mid_horizon_invalidation")`
- `ActionKind`：`HOLD`、`RELEASE`、`ASK`、`EXECUTE`、`WAIT`、`ESCALATE`；`BeliefState` 仅包含智能体可观测状态，不泄露隐藏真值。
- `DynamicWorld(seed, regime)` 与 `generate_scenario(seed, regime)`：按种子预采样外生竞争、询问回复/沉默与中途事实失效时间表（共同随机数），在事实失效时自动回滚依赖该事实的 `hold`。
- `EpisodeResult`：记录净效用、关键任务存活、普通任务完成数、非法提交、升级、占位次数与询问次数。

### 1.1 `simon_harness/memory/`

**职责**：可审计经验记忆、版本化 Dream 构建、先验估计、依赖校验与有界上下文装配。

**关键 API**

- `ExperienceWiki`：SQLite 持久化或 `:memory:` 模式。
  - `record_episode(episode_id, scene, domain, method_text, outcome, feedback_text, observed_avail, observed_reply, ts)`：追加式记录；相同 `episode_id` 仅允许完全相同的重放，内容被篡改则拒绝；内部维护 `source_rev` / `memory_revision` 与内容摘要。
  - `dream(now_ts, ttl_days, ...)`：仅从 `retracted = 0` 且 TTL 内 episode 构建新的 `wiki_version` 页面，过滤负向/注入标记；返回 `DreamResult`。
  - `query_page(scene, domain, wiki_version, now_ts)`：返回 `WikiPage`（策略、反例、过期状态）。
  - `estimate_priors(scene, domain, now_ts, alpha, beta, decay_half_life_days)`：返回 `PriorEstimate`；当 `decay_half_life_days` 给定时按 `weight = 0.5 ** (age_days / half_life_days)` 做加权 Laplacian 平滑，旧历史自然衰减。
  - `validate_dependencies(dep_refs, now_ts, require_latest)`：校验 `episode_ids` 存在且未撤回、`wiki_version` 存在且未过期。
  - `retract_episode(episode_id, reason, now_ts)`：幂等标记撤回并递增版本。
- `ContextBudgeter(context_budget)`、`ContextItem(key, text, tier, ...)`、`AssembledContext`、`ContextBudgetError`、`estimate_units`、`bound_tool_result`：按 Tier 0–3 的硬约束/活跃状态/验证记忆/可选历史确定性预算裁剪，保证上下文有界且高优先级信息不被低优先级挤占。

**设计不变量**

- 记忆条目不可静默改写：相同 ID 不同内容即拒绝；撤回是显式事件，旧构建不会因撤回被伪造。
- 先验只从当前有效构建窗口内的未撤回 episode 聚合；TTL 过期或撤回后相关依赖立即失效。

### 1.2 `simon_harness/verify/`

**职责**：结构化抽取与确定性求解职责边界、严格规格校验、可行解求解、证据证书与 Natural Plan 适配。

**关键 API**

- `certificate.py`：`EvidenceState`、`GRID_STEP=30`、`select_first`、`select_prior`、`select_scene_cover`。
- `neuro_symbolic.py`（历史文件名，职责为结构化抽取校验与确定性求解）：`parse_json_spec`、`validate_spec`、`solve_spec`、`check_slot_against_spec`、`verify(tool, initial, retry=None) -> Decision`、`format_slot`、`format_time`、`merge_intervals`、`parse_time`、`strip_code_fences`、`Tool`、`Decision`。
- `template_adapter.py`：`parse_template`、`parse`、`Calendar`、`TemplateCalendarTool`。
- `trip_solver.py`：`validate_trip_spec`、`solve_trip_spec`、`parse_trip_template`、`diagnose_trip_response`、`parse_json_spec`；Trip 规格满足 `sum(city.days) - (len(cities) - 1) == total_days`（航班日共享），固定窗口要求完整落在城市停留区间内，直接航班规范化为无向边并做可行性回溯求解。

**证据证书形式化定义**

固定日程修订 $r$ 上，令合法开始时刻栅格集合为

$$
S_r = \{\, s \in [w_{\text{start}},\, w_{\text{end}} - d] \mid (s - w_{\text{start}})\bmod \Delta = 0 \,\}
$$

其中 $d$ 为会议时长（`duration_min`），$\Delta = 30$ 分钟。已知忙碌区间与显式 `no` 回执定义“已排除”谓词 $R(s)$；显式 `yes` 回执集合为 $Y \subseteq S_r$。令 $Y^\ast = \{s \in Y \mid \neg R(s)\}$。证书签发函数 `has_certificate()` 返回 $(ok, slot, reason)$：

- 若 $Y^\ast = \varnothing$：不签发；
- 若 `earliest_required = false`：取 $s^\ast = \min Y^\ast$，签发可行确认证书；
- 若 `earliest_required = true`：必须取 $s^\ast = \min Y^\ast$ 且满足
  $$\forall s' \in S_r,\ s' < s^\ast \implies R(s')$$
  即所有严格更早的合法栅格时段均已被已知忙碌约束或显式 `no` 排除，才证明 $s^\ast$ 为最早可行时段。

**结构化抽取与确定性求解职责边界**：模型负责自然语言 → 结构化规格与候选动作/重试；确定性求解层负责合法性验证、修复反馈与求解；`verify` 在初稿失败时最多使用一次无泄露的校验反馈修复。`check_slot_against_spec` 独立检查格式、合法性、可行性与严格目标匹配。

### 1.3 `simon_harness/planner/`

**职责**：有限时域调度组合优化、预算搜索、双资源最晚安全等待 Guard、Safe-VOI 风险感知主动询问。

**关键 API**

- `portfolio.py`：`Goal`、`Case`、`Plan`、`World`、`Window`、`CORNER`、`RESERVE`、`STEP`、`VERIFY`、`evaluate`、`select`、`advise`、`bound`、`mean`、`cvar`、`dro`、`simulate`、`exact_schedule`、`exact_schedule_score`、`plans`、`window`、`describe`、`independent`。
- `search.py`：`Config(width=4, defer=True)`、`Engine`、`Result`、`replay`；束搜索 + 分支定界 + DP 精确校验，用于双资源调度。
- `guard.py`：`Advice(alert_at, status, witness, conflict_by, expanded, probes, unknown)` 与 `guard(case, now, budget, cfg, reserve=False)`。
- `safe_voi.py`：`SafeVoiCase`、`select_safe_voi`、`safe_voi_pruned`、`safe_voi_exact`、`voi_plus_risk_filter`（普通 VOI + 风险过滤基线）、`worst_case_critical`、`worst_case_critical_action`、`evaluate_policy_action`、`choose_best`、`timed_voi_unconstrained`、`run_benchmark`、`BASE_SEEDS`、`REGIMES`。
- `option_planner.py`：`worst_case_survivable`、`action_preserves_survival`、`OptionPreservingPlanner`、`OptionAgentController`、`run_episode`，以及 4 个真实 belief-only 基线（`GreedyExecuteAgent`、`SingleStepVoiAgent`、`SingleStepVoiRiskFilterAgent`、`AlwaysHoldThenVoiAgent`）。
- `bocpd.py`：`ConjugateBetaBOCPD` 与 `BOCPDDynamicsEstimator`（精确 Beta-Binomial 在线变点检测，独立追踪 `contention_prob`、`reply_prob`、`factor_prior`、`invalidation_prob`），支持 `shift_gated_estimates()`、`epistemic_uncertainty()` 与 `to_dict()` / `from_dict()` SQLite 持久化。
- `adaptive_policy.py`：`DecisionState`、`min_edf_margin`、`worst_case_survivable_edf`、`safe_action_mask`、`NeuralPolicyScorer`（按需懒加载 `research/checkpoints/iter4_mlp_exit_r2_s101.pt`）、`AdaptiveDecisionEngine`（`adaptive` / `neural_puct` / `bocpd_puct` / `legacy` 四模式 + 选择性 CRN-PUCT 搜索）、`AdaptivePolicyAgent` 与 `sessions_to_decision_state`。

**Safe-VOI 安全门与上界公式**

每个 `SafeVoiCase` 含 6 个独立隐藏二元因子（先验 $p_q$、回复概率 $r_q$、延迟 $d_q$），以及关键截止时间 $\tau_{\text{crit}}$ 与可选的 `prehold`。活跃查询集合先经过最坏情形关键安全门：

$$
Q_{\text{safe}} = \left\{\, q \mid \text{prehold} \lor (d_q + 1 \le \tau_{\text{crit}}) \lor (d_q \le \tau_{\text{crit}} \land r_q = 1.0) \,\right\}
$$

`skip`（动作 0）始终保留。对 $q \in Q_{\text{safe}}$，定义无信息基线价值 $V_\varnothing(t)$、时间 $t$ 下因子 $q$ 的探索宽度

$$
B(q, t) = \sum_{s \in \{0,1\}} \min\bigl(|\text{Jobs}_{s}(q,t)|,\ |\text{Slots}_{s}(q,t)|\bigr)
$$

则 $q$ 的期望任务上界为

$$
U(q) = (1 - r_q)\, V_\varnothing(d_q + 1)
       + r_q \Bigl[ V_\varnothing(d_q) + p_q (1 - p_q)\, B(q, d_q) \Bigr].
$$

实现中按 `key = (-U(q), q)` 确定性排序评估；当 $U(q) + \text{PRUNE\_TOL} < \text{best\_score}$ 时安全剪枝（`PRUNE_TOL = 1e-9`），否则精确计算 `query_score`；`stats` 记录 `full_scored` 与 `safe_voi_pruned_scored` 等局部计划评估次数。安全门只允许不牺牲关键任务的查询，因此消除无约束 VOI 的 33 次关键违约，并保持与无剪枝精确求解 384/384 一致、0 次上界违例。

**双资源 Guard 三路语义**

`guard(case, now, budget)` 在每个探测点 `t` 上调用 `Engine.advance`，总展开预算在全部探测点间共享：

- `protected`：在 `alert_at` 存在覆盖全部目标的可行见证计划 `witness`；只有 `protected` 才能给出正等待时间。未来探测得到 `unresolved` 只会缩短安全区间，**不证明不可行**。
- `conflict_proved`：在 `alert_at` 已证明不可行（已知冲突点 `conflict_by`，不一定是首个冲突点）。
- `unresolved`：预算耗尽仍未能证明可行或不可行；若 `now` 当前即未决，返回 `alert_at = now` 立即请求关注，绝不静默等待。`Advice.exact` 在 `conflict_proved` 或 `witness` 且 `conflict_by` 恰为 `alert_at` 后一栅格点时成立。

### 1.4 `simon_harness/runtime/`

**职责**：故障分类与弹性原语、Split-SQLite 可崩溃恢复的定时器交接、统一事件溯源内核。

**关键 API**

- `resilience.py`：`FailureKind`、`DependencyFailure`、`classify_failure`、`CircuitBreaker`、`BudgetMeter`、`ExecutionScope`（取消/超时/预算/熔断检查）。
- `handoff.py`：`Alarm(job, rev, target, limit, memory_deps)`、`ConflictError`、`db(path)`、`ensure_sink`、`ensure_worker`、`check_reminder`、`publish_reminder`、`revoke_reminder`、`invalidate_by_memory`、`fire_reminder`、`effects`、`WorkerStore`、`LocalPair`、`uncovered_scope`、`switch_order_experiment`。
- `kernel.py`：`HarnessKernel(root_dir, context_budget=512)`，表 `event_log` / `consumed_events` / `intents`；方法 `submit_plan`、`approve_plan`、`retract_memory`、`tick`、`record_feedback`、`estimate_priors`、`assemble_context`、`solve_spec`、`validate_spec`、`check_slot`、`verify_proposal`、`select_safe_voi`、`effects`、`close` 与上下文管理器。

**Split-SQLite 先预注册后切换（Pre-Register-Before-Switch）不变量**

`sink`（当前修订 `current`、效果 `effects`、审计 `events`）与每个 worker 的本地定时器表位于分离的 SQLite 文件，不依赖跨库事务：

1. `HarnessKernel.submit_plan` 先计算 `guard` 的 `alert_at` 与 `witness`，分配单调递增 `rev`，并调用 `pair.arm(alarm)` 将新修订的定时器**预注册**到两个 worker 的本地存储；
2. 随后才在 sink 的 `BEGIN IMMEDIATE` 事务中调用 `publish_reminder` 原子切换 `current`：`check_reminder` 校验前驱活跃、修订号严格递增、target/limit 匹配且尚无已投递 effect；若提供 `memory_validator` 还必须通过记忆依赖校验；
3. 若预注册后、切换前发生崩溃，旧 `current` 仍保持活跃，新 worker 行因 `rev` 与旧 `current` 不匹配而无法投递；若切换后 worker 触发，`fire_reminder` 在同一事务中再次核验 `active = 1`、`rev == current.rev`、记忆依赖、`at <= limit` 与 `effects` 唯一性后才插入唯一效果。

这一顺序把“定时器提前写入”与“活跃修订原子切换”解耦：最坏情况是丢失尚未发布的修订（可重试），而不会出现“旧修订被误触发”或“新修订泄露前驱效果”。

### 1.5 `simon_harness/tools/`

**职责**：工具副作用分级、参数校验、可逆占位/回滚、不可逆提交的仲裁授权。

**关键 API**

- `SideEffectLevel`：`READ_ONLY`、`REVERSIBLE_HOLD`、`IRREVERSIBLE_COMMIT`。
- `ToolSpec(name, description, side_effect, handler, rollback_handler, domain, schema)`、`ToolCallResult`、`ToolRegistry`。
- `ToolRegistry.register / schemas(allowed_tools) / execute(call_id, name, args, allowed_tools, allow_irreversible, agent_id) / rollback(hold_token) / active_holds / rollback_all / get / names`。
- 副作用语义：
  - `READ_ONLY` 可直接执行；
  - `REVERSIBLE_HOLD` 返回唯一 `hold_token`，在提交前可被 `rollback` 幂等撤销；
  - `IRREVERSIBLE_COMMIT` 在 `allow_irreversible=False` 时返回 `denied=True, error="irreversible_requires_arbiter"`，必须由仲裁层显式授权。
- `builtin.py`：`SandboxEnv` 与 `build_default_registry` 注册 6 个离线领域工具（Scheduling：`read_calendar`、`hold_slot`、`book_slot`；Release：`inspect_release_checks`、`stage_release_draft`、`publish_release`）。

### 1.6 `simon_harness/trace/`

**职责**：确定性结构化审计时间线。

**关键 API**：`TraceEvent(seq, event_type, session_id, agent_id, payload, ts=None)`、`TraceRecorder(path, session_id, deterministic=True)` 的 `record/events()`、`read_trace(path)`、`format_trace(events)`。JSONL 追加写入；确定性模式默认不写入墙钟时间，保证离线结果可逐字节复现。

### 1.7 `simon_harness/agent/`

**职责**：模型客户端抽象与有界工具使用循环。

**关键 API**

- `model_client.py`：`ToolCall`、`ModelResponse`、`ModelClient` 协议、`OpenAICompatibleClient`（OpenAI 兼容 `/chat/completions`，密钥脱敏，支持 `from_simon_env`）、`MockModelClient`；与 `ExecutionScope/CircuitBreaker/BudgetMeter` 集成。
- `loop.py`：`AgentLoop(model_client, registry, agent_id, allowed_tools, allow_irreversible, context_budget, max_turns, max_repairs, validator, trace, scope)` 与 `AgentLoopResult`（状态 `ok / invalid / denied / budget_exceeded / max_turns / error`）；工具结果经 `bound_tool_result` 截断；校验器反馈作为精确修复消息回灌，最多 `max_repairs` 次。

### 1.8 `simon_harness/agents/`

**职责**：角色隔离规格、可验证多提案仲裁、跨领域协调。

**关键 API**

- `AgentSpec(agent_id, role, domain, allowed_tools, memory_scenes, context_budget=384, allow_irreversible=False)`；`AgentProposal`；`ArbiterVerdict`；`CoordinationReport`。
- `VerifiableArbiter(wiki, registry, trace).arbitrate(proposals, now_ts, shared_busy_slots, require_review_for_critical)`。
- `MultiAgentCoordinator(kernel, registry, trace, parallel)`：`read_agent_memory(spec)` 严格按 `spec.domain + spec.memory_scenes` 隔离读取；`run_workers(specs, worker_fn)` 捕获 worker 异常写入 trace；`coordinate(...)` 运行 worker → 仲裁 → 可选提交已批准动作/提交 Guarded Alarm（含待审核意图）。

**副作用分级与 `VerifiableArbiter` 四道门顺序**

每个提案依次通过：

1. **记忆溯源门**：若 `memory_deps` 非空，调用 `wiki.validate_dependencies(memory_deps, now_ts)`；失败 → `rejected_memory`，并回滚其 `hold_token`；
2. **证据证书门**：`certificate_ok=False` → `clarify`（附 `certificate_reason`），并回滚 `hold_token`；
3. **跨智能体资源冲突门**：剩余提案按确定性键 `(not is_critical, deadline_min, -confidence, agent_id)` 排序；`claimed_slots = set(shared_busy_slots)`；若 `resource_slot` 已被占用 → `deferred_conflict`、`collisions_prevented += 1` 并回滚 `hold_token`；否则占用槽位；
4. **权限/审核门**：`requires_review` 或关键提案触发 `require_review_for_critical` → `awaiting_review`；否则 `approved`。

关键顺序性质：无效记忆/缺证提案在占用共享槽位前就被拒绝；关键任务因排序键优先获得冲突资源；所有冲突失败者和其他拒绝路径均回滚可逆占位，`holds_rolled_back` 计数真实成功回滚；每条裁决写入 trace。

### 1.9 `simon_harness/session/`

**职责**：面向交互式用户与跨进程恢复的持久化会话生命周期。

**关键 API**

- 状态常量 `CREATED`、`RUNNING`、`WAITING_USER`、`WAITING_TIMER`、`RESUMED`、`COMMITTED`、`REVOKED`、`FAILED`（`SessionState`）。
- `intent_parser.py`：将自然语言回复确定性解析为 `approve / cancel / defer / empty / revise / provide_time` 意图与结构化时间/证据更新，避免会话入口忽略用户回复内容。
- `SessionManager(root_dir, *, model_client=None, fallback_to_local=False, policy="adaptive", checkpoint_path=None)`：复用 `HarnessKernel(root_dir / "kernel")`，会话表 `root_dir/sessions.sqlite`（含 `decision_json` 自动迁移），`meta.bocpd_state` 持久化在线变点后验，每会话审计 `root_dir/traces/<session_id>.jsonl`。
  - `start_session(prompt, session_id, mode, now_min, now_ts, requires_review, memory_deps, evidence_missing, resource_slot, model_client=None, fallback_to_local=None)`：`mode="live"` 严格透传至 `parse_task_prompt(..., mode="live")`（缺密钥或畸形 JSON 直接报错，仅在显式 `fallback_to_local=True` 时回退）；进入 `WAITING_USER` 前调用 `AdaptiveDecisionEngine` 决定是否先执行 `HOLD`，避免低竞争或高失效环境下的冗余占位；
  - `reply_session(session_id, reply_text, now_min, now_ts, model_client=None, fallback_to_local=None)`：依据持久化 `mode` 调用 `parse_user_reply`，更新 BOCPD 回复/因子后验并驱动约束更新、授权判断与状态转移（`approve` 且证据完备 → `WAITING_TIMER`；`cancel` → `REVOKED`；`defer / empty` → 保持 `WAITING_USER`）；跨进程重启可恢复；
  - `inject_event(session_id, event_dict, now_min, now_ts)`：支持 `reschedule`（重排并原子发布 `rev + 1`）及 `slot_taken / contention / quiet_tick / slot_survived / reply_timeout / fact_invalidated` 等反馈事件实时更新 BOCPD 并重评占位决策（`fact_invalidated` 会释放当前脆弱占位）；
  - `retract_session_memory(session_id, episode_id, reason, now_ts)`：撤回记忆、记录失效观测并级联使依赖会话进入 `REVOKED`；
  - `tick_session(session_id, at_min, fail_worker, now_ts)`：触发到期提醒；Worker A 故障时由 Worker B 幂等投递；转入 `COMMITTED` 时记录成功存活观测；已撤回保持 `REVOKED` 且 0 次执行；
  - `get_session / get_dynamics_state / get_trace / close`。
- 所有 SQLite 连接以 `contextlib.closing` 管理，避免 Windows 文件句柄泄漏；CLI 子命令 `start/reply/event/retract/tick/trace` 提供多进程交互入口。

### 1.10 跨层记忆撤回级联不变量（Memory-Retraction Cascade Invariant）

对任意 episode $e$ 的撤回事件 `retract_memory(e)`，以下三处必须在同一逻辑边界内成立：

1. **记忆层**：`ExperienceWiki.retract_episode(e)` 将 $e$ 标记 `retracted = 1` 并递增 `source_rev` / `memory_revision`；未来 `validate_dependencies` 对引用 $e$ 的依赖返回 `retracted:e`。
2. **运行层**：`HarnessKernel.retract_memory` 调用 `invalidate_by_memory(sink, {e}, memory_validator=...)`，在 sink 的 `BEGIN IMMEDIATE` 事务中扫描所有 `active = 1` 的 `current` 行：若其 `memory_deps` 引用 $e$（或 validator 拒绝），原子置 `active = 0` 并写入 `invalidate` 审计事件。即使未扫描到活跃行，`fire_reminder` 仍在执行前再次调用 `memory_validator`，拒绝已撤回依赖；因此不存在“撤回后旧定时器仍执行”的窗口。
3. **会话层**：`SessionManager.retract_session_memory` 对依赖该 episode 的会话置 `REVOKED` 并写入 `session_revoked` 轨迹；后续 `tick_session` 对该会话保持 `REVOKED` 且投递 0 个 effect。

由此得到跨层不变量：**任何最终进入效果的提交，其依赖的 episode 与 wiki 版本在提交时刻必然仍有效；任何撤回会立即撤销所有引用它的活跃计划、定时器与会话状态，并留下可审计原因。**

## 2. 离线验证面

`benchmarks/run_all.py` 离线重放并逐字节验证 9 个基准、13 个规范产物：Dynamic Horizon、Closed-Loop、Multi-Agent（`UnarbitedMultiAgentRunner` 真实沙箱执行对比）、Safe-VOI Guard（含 `voi_plus_risk_filter` 基线）、口语排期、Natural Plan Calendar、Scheduler、Natural Plan Trip Planning、τ-bench Airline。Trip/Airline 仅读取 `benchmarks/data/caches/` 中的脱敏缓存；不发起 live API 调用、不输出时间戳或密钥。

## 3. 诚实边界与开放研究方向

- **在线校准**：当前 Safe-VOI 的回复率/可用率先验来自离线 episode 或合成分布；真实部署中延迟、回复率与会话中断率随时间漂移，需要在线贝叶斯更新、衰减半衰期自适应与分布漂移告警。
- **用户研究**：τ-bench Airline 使用模拟用户，且 30 题单轮 `pass_1` 受采样方差影响；需要多日真实用户试验评估跨天澄清、信任与确认疲劳。
- **分布式外部服务**：当前 Split-SQLite 先预注册后切换保证单机崩溃安全，但不假定外部服务支持幂等；真实支付/订票/消息系统需要外部幂等键、补偿事务与跨系统对账。
- **规模与真实计算成本**：Safe-VOI 的 81.38% 是局部计划评估次数减少，并非墙钟加速；更大规模场景仍需增量求解与真实硬件延迟测量。
- **自适应策略与安全学习**：证据证书、Safe-VOI 与仲裁规则目前是可审计显式策略；如何在保持可验证性与可解释性的前提下从真实反馈中学习规则/先验，是后续核心方向。
