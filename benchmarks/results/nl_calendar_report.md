# Non-Template Colloquial Neuro-Symbolic Scheduling Benchmark

40 条中文/中英夹杂口语化会议排期场景。严格目标命中定义为：输出是单一 "Weekday, HH:MM - HH:MM" 格式的合法可行时段（星期、时长、工作时段、不与 busy/avoid 冲突）；若 `earliest_required=true`，还必须是 ground truth 最早可行时段。所有提示词与重试触发均不使用 ground truth。`llm_generic_retry` 是无泄露的 1 轮 self-check，对全部 40 题要求复查所有约束、修订、排除项与最早要求后只输出最终 slot。`neuro_symbolic_harness` 的 `spec_exact_match` 表示提取 spec 产生的可行集合与最早时段均与 ground truth 一致；CSV 中该方法的 `certificate` 列给出 solver 对最早可行时段及更早被阻塞时段的证书。

| method | format_ok | legal_feasible | strict_target_match | spec_exact_match | repair_used |
|---|---:|---:|---:|---:|---:|
| template_regex_only | 0/40 | 0/40 | 0/40 | - | - |
| llm_direct | 40/40 | 33/40 | 33/40 | - | - |
| llm_generic_retry | 40/40 | 37/40 | 34/40 | - | - |
| neuro_symbolic_harness | 40/40 | 40/40 | 40/40 | 40/40 | 0/40 |

## 配对双侧精确 McNemar 检验（指标：strict_target_match）

- neuro_symbolic_harness vs llm_direct: 仅前者的命中 7，仅后者的命中 0，双侧精确 p = 0.015625。
- neuro_symbolic_harness vs llm_generic_retry: 仅前者的命中 6，仅后者的命中 0，双侧精确 p = 0.03125。
- neuro_symbolic_harness vs template_regex_only: 仅前者的命中 40，仅后者的命中 0，双侧精确 p = 1.81899e-12。

缓存 API 记录数：120；输入 token：22715；输出 token：3562。离线复评输出不含时间戳。
