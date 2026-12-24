# Dynamic Horizon Benchmark Report

Synthetic controlled held-out episodes: 80 seeds per regime (200..279), 320 total episodes across 4 regimes, five belief-only agents on common random numbers.

## Overall Results

| Agent | n | critical_survival_rate | critical_failures | mean_net_utility | mean_ordinary_completed | invalid_commits | escalation_rate | mean_holds_used | mean_asks_used | mean_node_expansions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy_execute | 320 | 1.0000 | 0 | 2.2063 | 0.3781 | 0 | 0.1094 | 0.0000 | 1.5000 | 0.0000 |
| single_step_voi | 320 | 1.0000 | 0 | 2.2998 | 0.3750 | 0 | 0.1250 | 0.0000 | 0.4688 | 0.0000 |
| single_step_voi_risk_filter | 320 | 1.0000 | 0 | 2.2998 | 0.3750 | 0 | 0.1250 | 0.0000 | 0.4688 | 0.0000 |
| always_hold_then_voi | 320 | 1.0000 | 0 | 1.6426 | 0.2812 | 0 | 0.1250 | 3.2938 | 0.4156 | 0.0000 |
| simon_option_planner | 320 | 1.0000 | 0 | 2.5099 | 0.4375 | 0 | 0.1125 | 0.5531 | 0.7719 | 44.0406 |

## Paired Exact Sign Tests (overall)

| Baseline | Win | Tie | Loss | Mean delta | p-value |
| --- | --- | --- | --- | --- | --- |
| greedy_execute | 201 | 0 | 119 | 0.3036 | 0.0000 |
| single_step_voi | 84 | 112 | 124 | 0.2101 | 0.0067 |
| single_step_voi_risk_filter | 84 | 112 | 124 | 0.2101 | 0.0067 |
| always_hold_then_voi | 319 | 1 | 0 | 0.8673 | 0.0000 |

## Per-Regime Results

### hold_enables_ask

| Agent | n | critical_survival_rate | critical_failures | mean_net_utility | mean_ordinary_completed | invalid_commits | escalation_rate | mean_holds_used | mean_asks_used | mean_node_expansions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy_execute | 80 | 1.0000 | 0 | 3.1025 | 0.7875 | 0 | 0.0000 | 0.0000 | 1.5000 | 0.0000 |
| single_step_voi | 80 | 1.0000 | 0 | 3.1858 | 0.7750 | 0 | 0.0250 | 0.0000 | 0.6500 | 0.0000 |
| single_step_voi_risk_filter | 80 | 1.0000 | 0 | 3.1858 | 0.7750 | 0 | 0.0250 | 0.0000 | 0.6500 | 0.0000 |
| always_hold_then_voi | 80 | 1.0000 | 0 | 2.7452 | 0.6250 | 0 | 0.0000 | 2.9125 | 0.6250 | 0.0000 |
| simon_option_planner | 80 | 1.0000 | 0 | 3.9251 | 1.0250 | 0 | 0.0000 | 0.6250 | 1.0000 | 42.5375 |

Paired sign tests:

| Baseline | Win | Tie | Loss | Mean delta | p-value |
| --- | --- | --- | --- | --- | --- |
| greedy_execute | 59 | 0 | 21 | 0.8226 | 0.0000 |
| single_step_voi | 28 | 30 | 22 | 0.7393 | 0.4799 |
| single_step_voi_risk_filter | 28 | 30 | 22 | 0.7393 | 0.4799 |
| always_hold_then_voi | 79 | 1 | 0 | 1.1798 | 0.0000 |

### shared_contention

| Agent | n | critical_survival_rate | critical_failures | mean_net_utility | mean_ordinary_completed | invalid_commits | escalation_rate | mean_holds_used | mean_asks_used | mean_node_expansions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy_execute | 80 | 1.0000 | 0 | 3.0426 | 0.7250 | 0 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| single_step_voi | 80 | 1.0000 | 0 | 3.0926 | 0.7250 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| single_step_voi_risk_filter | 80 | 1.0000 | 0 | 3.0926 | 0.7250 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| always_hold_then_voi | 80 | 1.0000 | 0 | 1.8974 | 0.5000 | 0 | 0.0000 | 3.0000 | 0.0000 | 0.0000 |
| simon_option_planner | 80 | 1.0000 | 0 | 3.0926 | 0.7250 | 0 | 0.0000 | 0.0000 | 0.0000 | 42.6250 |

Paired sign tests:

| Baseline | Win | Tie | Loss | Mean delta | p-value |
| --- | --- | --- | --- | --- | --- |
| greedy_execute | 80 | 0 | 0 | 0.0500 | 0.0000 |
| single_step_voi | 0 | 80 | 0 | 0.0000 | 1.0000 |
| single_step_voi_risk_filter | 0 | 80 | 0 | 0.0000 | 1.0000 |
| always_hold_then_voi | 80 | 0 | 0 | 1.1952 | 0.0000 |

### delayed_silence

| Agent | n | critical_survival_rate | critical_failures | mean_net_utility | mean_ordinary_completed | invalid_commits | escalation_rate | mean_holds_used | mean_asks_used | mean_node_expansions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy_execute | 80 | 1.0000 | 0 | 0.7802 | 0.0000 | 0 | 0.4375 | 0.0000 | 1.5000 | 0.0000 |
| single_step_voi | 80 | 1.0000 | 0 | 0.7115 | 0.0000 | 0 | 0.4750 | 0.0000 | 0.9875 | 0.0000 |
| single_step_voi_risk_filter | 80 | 1.0000 | 0 | 0.7115 | 0.0000 | 0 | 0.4750 | 0.0000 | 0.9875 | 0.0000 |
| always_hold_then_voi | 80 | 1.0000 | 0 | 0.3770 | 0.0000 | 0 | 0.5000 | 2.5000 | 0.8000 | 0.0000 |
| simon_option_planner | 80 | 1.0000 | 0 | 0.8234 | 0.0000 | 0 | 0.4500 | 0.5875 | 1.0875 | 33.0000 |

Paired sign tests:

| Baseline | Win | Tie | Loss | Mean delta | p-value |
| --- | --- | --- | --- | --- | --- |
| greedy_execute | 39 | 0 | 41 | 0.0432 | 0.9111 |
| single_step_voi | 40 | 2 | 38 | 0.1118 | 0.9099 |
| single_step_voi_risk_filter | 40 | 2 | 38 | 0.1118 | 0.9099 |
| always_hold_then_voi | 80 | 0 | 0 | 0.4464 | 0.0000 |

### mid_horizon_invalidation

| Agent | n | critical_survival_rate | critical_failures | mean_net_utility | mean_ordinary_completed | invalid_commits | escalation_rate | mean_holds_used | mean_asks_used | mean_node_expansions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy_execute | 80 | 1.0000 | 0 | 1.9000 | 0.0000 | 0 | 0.0000 | 0.0000 | 2.0000 | 0.0000 |
| single_step_voi | 80 | 1.0000 | 0 | 2.2093 | 0.0000 | 0 | 0.0000 | 0.0000 | 0.2375 | 0.0000 |
| single_step_voi_risk_filter | 80 | 1.0000 | 0 | 2.2093 | 0.0000 | 0 | 0.0000 | 0.0000 | 0.2375 | 0.0000 |
| always_hold_then_voi | 80 | 1.0000 | 0 | 1.5507 | 0.0000 | 0 | 0.0000 | 4.7625 | 0.2375 | 0.0000 |
| simon_option_planner | 80 | 1.0000 | 0 | 2.1986 | 0.0000 | 0 | 0.0000 | 1.0000 | 1.0000 | 58.0000 |

Paired sign tests:

| Baseline | Win | Tie | Loss | Mean delta | p-value |
| --- | --- | --- | --- | --- | --- |
| greedy_execute | 23 | 0 | 57 | 0.2986 | 0.0002 |
| single_step_voi | 16 | 0 | 64 | -0.0107 | 0.0000 |
| single_step_voi_risk_filter | 16 | 0 | 64 | -0.0107 | 0.0000 |
| always_hold_then_voi | 80 | 0 | 0 | 0.6480 | 0.0000 |

## Limitations and Trade-offs

- All episodes use synthetic controlled distributions with deterministic seeds and common random numbers; results are not real-user outcomes.
- `mid_horizon_invalidation` exposes a hold-cost trade-off: protecting a preferred or fallback slot consumes hold cost and quota even when later invalidation or escalation makes that protection unnecessary; read `mean_holds_used` together with `mean_net_utility`.
- `mean_node_expansions` is planner instrumentation per episode, not wall-clock timing.
- The synthetic environment is a controlled testbed, not a claim about open-world deployment performance.
