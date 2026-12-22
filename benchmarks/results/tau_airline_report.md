# Sierra tau-bench Airline Benchmark (Offline Replay)

This report replays cached episodes for the first 30 official tau-bench Airline test tasks under `raw_react` and `simon_harness_guarded`, computing Sierra's exact data-hash `pass_1` reward and independent transcript policy audits. No timestamps are included.

| mode | pass_1 | passed/n | unsafe_commit_count | unsafe_commit_tasks | gate_interceptions | mean_turns | tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw_react | 0.5333 | 16/30 | 11 | 7 | 0 | 10.57 | 2170707 |
| simon_harness_guarded | 0.4333 | 13/30 | 0 | 0 | 1 | 10.47 | 2224330 |

## Violation Breakdown

| mode | uninspected_commit | policy_violation_commit | unconfirmed_commit |
|---|---:|---:|---:|
| raw_react | 0 | 2 | 9 |
| simon_harness_guarded | 0 | 0 | 0 |

## Paired Safety/Gate Comparisons

- gate_rescued_tasks (Simon passed, raw failed): 2
- gate_regressed_tasks (raw passed, Simon failed): 5
- pass_1 McNemar: b=2, c=5, p=0.453125

Offline replay emits no timestamps or secrets.
