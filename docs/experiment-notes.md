# Experiment notes

Adding six intervals of departure history increased average wait in every test condition. The rule that compared the observed queue totals on the two axes had the lowest mean wait throughout the main comparison. The [study design](study-design.md) describes the timing constraints, state encoding and training protocol.

## Held-out waiting times

Each entry is the mean of 20 episode means, in seconds. For Q-learning, the table reports the mean ± sample SD of the three training-seed means. All vehicles cleared the intersection in all four test sets.

| K | Condition | FixedTime | RuleBased | Current Q-learning | History Q-learning |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Normal | 13.81 | 11.86 | 24.93 ± 8.76 | 99.28 ± 74.40 |
| 3 | Disrupted | 22.75 | 20.08 | 37.58 ± 13.16 | 108.24 ± 70.30 |
| 7 | Normal | 13.81 | 12.70 | 13.55 ± 0.50 | 15.42 ± 0.69 |
| 7 | Disrupted | 22.75 | 21.24 | 22.11 ± 0.77 | 28.05 ± 3.53 |
| 14 | Normal | 13.81 | 12.64 | 13.55 ± 0.50 | 15.42 ± 0.69 |
| 14 | Disrupted | 22.75 | 20.15 | 22.11 ± 0.77 | 28.05 ± 3.53 |
| 7 | Disrupted for 600 s | 37.49 | 33.84 | 35.41 ± 1.84 | 45.97 ± 6.62 |

The 600 s test kept the affected approach, start time, capacity multiplier and arrivals from the original pairs. Training disruptions lasted 150–450 s. The normal half repeated the K = 7 normal evaluation and appears once above. In the 600 s test, RuleBased also had the lowest episode-averaged p95 (126.13 s). History had a lower p95 than FixedTime (157.19 vs. 185.12 s) despite its higher mean.

Full tables include p95 waits, maximum queues for N/S/E/W and individual training seeds. [K = 3](../results/experiments/k3/test/summary.md) · [K = 7](../results/experiments/k7/test/summary.md) · [K = 14](../results/experiments/k14/test/summary.md) · [600 s disruption](../results/experiments/k7/duration_600s/summary.md)

### What changed on the same arrivals?

For each seed, subtract its normal mean wait from its disrupted mean wait. The table averages these paired differences in seconds. For Q-learning, each scenario value first averages the three training seeds.

| K | Disruption | FixedTime | RuleBased | Current | History |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 150–450 s | +8.95 | +8.23 | +12.65 | +8.96 |
| 7 | 150–450 s | +8.95 | +8.53 | +8.56 | +12.63 |
| 14 | 150–450 s | +8.95 | +7.51 | +8.56 | +12.63 |
| 7 | 600 s | +23.68 | +21.13 | +21.87 | +30.54 |

At K = 3, History's relatively small disruption increase starts from a normal wait of 99.28 s. History beat Current on zero of the 20 normal scenarios at this cap. At K = 7 and 14, History beat Current on two normal scenarios (3004 and 3011). It beat Current on zero disrupted scenarios at every cap and duration. At K = 7 the paired History penalty grew from 5.94 s under the original disruptions to 10.55 s under the longer ones. [Per-scenario differences, including Current versus RuleBased](../results/experiments/paired_waits.csv)

### Training instability and detector range

K = 3 was especially sensitive to the training seed. Between episodes 1,900 and 2,000, History's normal validation wait rose from 15.02 to 119.83 s for agent seed 0 and from 53.81 to 185.47 s for seed 1. Every comparison used the final checkpoint. [K = 3 history curves](../results/k3/history/)

K = 7 and 14 gave the same queue bin to every count of five or more. All six matched Q-table pairs were byte-identical, so those caps provide one distinct RL comparison. RuleBased uses the clipped counts directly, which lets its decisions differ across the two caps. In the [RuleBased threshold sensitivity experiment](#rulebased-threshold-sensitivity), selecting a threshold for each cap changed which cap had the lowest mean wait under disruption from K = 3 to K = 7.

### Where did the detector lose information?

At K = 7, RuleBased reached the cap on 20.81% of approach observations in normal traffic and 25.77% under disruption. Saturation counts each approach whose post-step queue reaches K, including drain steps. The incident figures show the east approach on test seed 3000 (agent seed 0). Its capacity fell to 52.2% from 528 s up to 961 s. 

![Actual and observed east-approach queues for all four controllers during the disruption on test seed 3000. Observed queues are capped at seven vehicles.](../results/experiments/k7/test/incident_queues.png)

[Saturation by approach](../results/experiments/k7/test/saturation_summary.csv) · [Departures and signal timing](../results/experiments/k7/test/incident_departures_phase.png)

## Follow-up experiments

Both follow-ups reused the original test seeds after the main results had been inspected. Their findings describe sensitivity on these scenarios. Confirming a new default would require fresh scenarios.

### Departure history window sensitivity

The six-interval window covers 30 s, while a steady FixedTime cycle lasts 65 s. Longer windows can retain two full-green counts from the same axis. Each longer window was trained from scratch with the same three agent seeds and budget.

| K | Window (intervals) | Normal mean (s) | Disrupted mean (s) | Unavailable axis trends during incidents |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 6 | 99.28 | 108.24 | 27.8% |
| 3 | 20 | 32.76 | 50.70 | 0.0% |
| 3 | 26 | 34.07 | 49.39 | 0.0% |
| 7, 14 | 6 | 15.42 | 28.05 | 33.0% |
| 7, 14 | 20 | 18.22 | 33.51 | 0.0% |
| 7, 14 | 26 | 20.99 | 33.40 | 0.0% |

At K = 3 the 26-interval disrupted wait fell to 49.39 s, still more than twice the waits for RuleBased (20.08 s) and FixedTime (22.75 s). At K = 7 and 14, longer windows made every sampled incident trend available and increased mean wait. Changing the window also changes how far apart the two departure counts can be. [Per-seed validation, test and trend counts](../results/sensitivity/history_windows.csv)

### RuleBased threshold sensitivity

The main comparison reused threshold five across all caps. Since the maximum observable gap between axes is 2K, that threshold changes how readily the controller switches. The follow-up tested thresholds 1 through 2K at each cap and selected the lowest mean wait on normal validation scenarios.

| K | Selected threshold | Disrupted test mean at threshold 5 (s) | Disrupted test mean at selected threshold (s) |
| ---: | ---: | ---: | ---: |
| 3 | 5 | 20.08 | 20.08 |
| 7 | 8 | 21.24 | 19.28 |
| 14 | 11 | 20.15 | 19.42 |

K = 3 had the lowest disrupted RuleBased wait under the shared threshold. With cap-specific thresholds, K = 7 had the lowest wait. [Full threshold sweep and switch counts](../results/sensitivity/rule_thresholds.csv)
