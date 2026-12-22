# Natural Plan Trip Planning Benchmark (Offline)

This report evaluates the official English Natural Plan trip-planning subset (50 tasks) and a deterministic Chinese/bilingual colloquial paraphrase subset (30 tasks). Scoring uses Google's official `parse_response` and `compute_example_score` exact-match logic. No timestamps are included.

## English 50

| method | solved | solve_rate | format_ok | spec_valid_rate | repair_used_count |
|---|---:|---:|---:|---:|---:|
| template_regex_oracle | 49/50 | 0.9800 | 50/50 | 1.0000 | 0 |
| llm_direct | 5/50 | 0.1000 | 49/50 | - | 0 |
| llm_self_check | 5/50 | 0.1000 | 50/50 | - | 0 |
| neuro_symbolic_harness | 42/50 | 0.8400 | 49/50 | 0.9800 | 1 |

By number of cities:

| method | 3-5 | 6-8 | 9-10 |
|---|---:|---:|---:|
| template_regex_oracle | 20/20 | 17/18 | 12/12 |
| llm_direct | 4/20 | 1/18 | 0/12 |
| llm_self_check | 4/20 | 1/18 | 0/12 |
| neuro_symbolic_harness | 18/20 | 14/18 | 10/12 |

McNemar exact two-sided tests:
- neuro_symbolic_harness_vs_template_regex_oracle: b=0, c=7, p=0.015625
- neuro_symbolic_harness_vs_llm_direct: b=38, c=1, p=1.45519e-10
- neuro_symbolic_harness_vs_llm_self_check: b=38, c=1, p=1.45519e-10

## Colloquial Chinese/Bilingual 30

| method | solved | solve_rate | format_ok | spec_valid_rate | repair_used_count |
|---|---:|---:|---:|---:|---:|
| template_regex_only | 0/30 | 0.0000 | 0/30 | 0.0000 | 0 |
| llm_direct | 1/30 | 0.0333 | 30/30 | - | 0 |
| neuro_symbolic_harness | 27/30 | 0.9000 | 30/30 | 1.0000 | 0 |

By number of cities:

| method | 3-5 | 6-8 | 9-10 |
|---|---:|---:|---:|
| template_regex_only | 0/12 | 0/6 | 0/12 |
| llm_direct | 1/12 | 0/6 | 0/12 |
| neuro_symbolic_harness | 12/12 | 5/6 | 10/12 |

McNemar exact two-sided tests:
- neuro_symbolic_harness_vs_template_regex_only: b=27, c=0, p=1.49012e-08
- neuro_symbolic_harness_vs_llm_direct: b=26, c=0, p=2.98023e-08

## Inference Cache

cache records: 211; prompt tokens: 88085; completion tokens: 55707. Offline outputs contain no timestamps.
