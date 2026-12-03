# Experiment notes

These notes record how the controllers were trained, how their settings were chosen, and what happened on the held-out rush-hour scenarios.

[Study design](#study-design) · [Controller design](#controller-design) · [Validation](#validation) · [Held-out results](#held-out-results) · [Reproducing the experiments](#reproducing-the-experiments)

## Study design

### Scenario seeds

| Split | Scenario seeds (inclusive) | Count | Purpose |
| --- | --- | ---: | --- |
| Training | 1000–2999 | 2,000 | Train the Q-learning agents |
| Validation | 100–109 | 10 | Tune baselines on normal scenarios and validate settings on normal/disrupted pairs |
| Test | 3000–3019 | 20 | Evaluate all controllers after settings are fixed |

Each scenario seed generates arrivals with `np.random.default_rng(seed)`. A separate generator, `np.random.default_rng([seed, 1])`, samples the disruption. All controllers see identical arrivals in both conditions for a given seed. Agent seeds control exploration during training.

### Simulation model

The direction order is **N, S, E, W**. The signal has two phases:

- `PHASE_NS = 0`: north and south may discharge.
- `PHASE_EW = 1`: east and west may discharge.

Each approach has one aggregate FIFO queue representing its lanes. The queue
stores each vehicle's arrival time. Every episode starts with empty queues and
NS green.

Each one-second tick:

1. Applies any forced switch required by the maximum green time.
2. Adds the scheduled arrivals.
3. Records the maximum queue lengths before discharge.
4. Discharges vehicles from green approaches, unless clearance is active.
5. Adds one second of waiting for every remaining vehicle.

A vehicle arriving and departing in the same tick has zero waiting time.
Fractional discharge capacity accumulates while an approach is green and has
waiting vehicles. Unused capacity is discarded when the queue empties or the
phase switches.

During clearance, all approaches stop and the green timer does not advance.
The phase value identifies the upcoming green phase. Maximum green is enforced
every second, including between controller decisions.

### Current configuration

Edit the defaults in `src/config.py` to change the environment settings.

| Setting | Default | Meaning |
| --- | --- | --- |
| Simulation resolution | 1 s | One internal tick |
| `decision_interval` | 5 s | Time between controller decisions |
| `min_green` | 10 s | Minimum green before a requested switch |
| `max_green` | 60 s | Maximum green before a forced switch |
| `clearance_time` | 3 s | All-red interval after switching |
| `inflow_duration` | 1,800 s | Duration of new vehicle arrivals |
| `drain_cap` | 900 s | Maximum additional time to clear remaining vehicles |
| `lanes_per_approach` | 2 | Lanes represented by each approach queue |
| `saturation_flow_per_lane` | 0.5 vehicle/s | Service capacity per lane during green |
| `vehicle_occupancy_m` | 7 m | Effective length per stopped vehicle |
| `detection_range_m` | 50 m | Nominal detector coverage |
| `reward_scale` | 200 | Divisor used to scale the waiting penalty |
| `history_length` | 6 | Number of recent decision intervals retained by the history controller |

The current derived values are:

- `cfg.max_observable()`: floor(50 / 7) = **7 vehicles per approach**.
- `cfg.nominal_capacity()`: 2 x 0.5 = **1 vehicle/s per green approach**.

### Arrivals and disruptions

`make_scenario(seed, cfg, base, peak, peak_dirs)` generates the entire arrival
table before an episode. Each row contains the four approach arrival counts for
one second. Selected peak directions follow a trapezoidal arrival-rate profile:
increase during the first third, remain at the peak during the middle third,
and decrease during the final third. Other directions remain at the base rate.

`with_disruption()` creates a new scenario with the same arrival table and an
additional `(direction, start, end, alpha)` event. Treat the shared arrival table
as read-only.

`sample_disruption(scenario, rng)` returns a new scenario with one added
disruption and shares the original arrival table. It samples each parameter
uniformly: direction from N/S/E/W, start time from 450 to 900 seconds, duration
from 150 to 450 seconds, and the remaining-capacity multiplier `alpha` from
0.4 to 0.6. Both endpoints are included for the integer time ranges.

During a disruption, the affected approach's green capacity is
`nominal_capacity() * alpha`. With the default settings, `alpha = 0.5`
reduces capacity to 0.5 vehicles/s. A disruption starts at `start` and ends
just before `end`. Overlapping disruptions on the same approach use the
lowest active `alpha`. Disruption parameters are hidden from the controller.

### Evaluation metrics

An episode ends when arrivals have finished and all queues are empty, or when
`inflow_duration + drain_cap` is reached. Call `metrics()` after the episode ends.

| Key | Meaning |
| --- | --- |
| `mean_wait_completed` | Mean wait of vehicles that have departed, in seconds |
| `p95_wait_completed` | 95th percentile of completed waits, in seconds |
| `max_wait_completed` | Longest completed wait, in seconds |
| `total_waiting` | Accumulated waiting across all vehicles, in vehicle-seconds |
| `max_queue` | Maximum queue length for each direction: N, S, E, W |
| `total_arrived` | Total number of arrivals |
| `total_passed` | Total number of departures |
| `remaining` | Number of vehicles still queued at termination |
| `unfinished_ratio` | Remaining vehicles divided by total arrivals; zero if no arrivals |
| `unfinished_wait_so_far` | Accumulated wait of the remaining vehicles |

Completed waiting statistics are `None` if no vehicle has departed. If the drain
cap leaves unfinished vehicles, report their fraction alongside completed-only
waiting statistics. The four maximum queue lengths may occur at different times.

## Controller design

### Controller interface

A controller implements `act(obs) -> action` and may override `reset()` to clear
episode-specific memory.

- `ACTION_HOLD = 0`: keep the current phase.
- `ACTION_SWITCH = 1`: request a switch to the other phase.

The environment enforces minimum green, maximum green, and clearance constraints.
Controllers receive only the following observation:

| Key | Meaning |
| --- | --- |
| `queue_observation` | Four queue counts, each clipped to K |
| `throughput` | Departures by direction during the previous step |
| `phase` | NS or EW phase |
| `phase_time` | Elapsed green time, excluding clearance |
| `act_mask` | Boolean list: [HOLD allowed, SWITCH allowed] |

`reset(scenario)` returns the initial observation.
`step(action)` returns `(observation, reward, done, info)`.

The evaluator records true queue lengths, disruption factors and cumulative statistics in `info`. The controller receives only the observation. The disruption factor in `info` applies at the reported time boundary.

### Baseline policies

**FixedTime** uses separate NS/EW target green durations. It requests a switch
at the first permitted decision when the target is reached. Actual green
durations can exceed the target because decisions occur at fixed intervals;
the environment still enforces maximum green every second.

**RuleBased** compares the observed queue sums of the two axes and switches
when the opposing axis is larger by at least the threshold. If all four counts
are clipped to K, both axis sums are 2K and the rule cannot distinguish the true
queue imbalance.

### Reward scaling

```python
reward = -wait_increment / cfg.reward_scale
```

`wait_increment` is measured in vehicle-seconds over that step. Run `python -m src.DeltaW` to reproduce the pooled step statistics from
paired normal and disrupted validation scenarios using seeds 100–109.

| Controller | Normal mean | Normal p95 | Disrupted mean | Disrupted p95 |
| --- | ---: | ---: | ---: | ---: |
| FixedTime (45, 10) | 86.57 | 174.55 | 205.38 | 656.70 |
| RuleBased (threshold 5) | 80.10 | 179.00 | 194.64 | 662.45 |

Both learning variants use `reward_scale = 200`. The mean reward
magnitude is 0.40–0.43 in normal runs and 0.97–1.03 in disrupted runs.
The disrupted p95 reward magnitude is 3.28–3.31. This divisor keeps the
mean penalty near one under disruption while preserving larger penalties
for steps with more accumulated waiting.

### State discretization

At the default detector cap of K = 7, each approach's observed queue uses
three bins: 0–1, 2–4, and 5–7 vehicles. Departures during the previous
decision interval are summed separately for NS and EW and binned as 0,
1–4, or 5–10 vehicles per axis. Elapsed green uses bins of 0–9, 10–19,
and 20–60 seconds. The state keeps the original phase value.

We retained the K=7 queue edges (1, 4) and applied the same validation criterion at K=3 and K=14: maximizing the smallest bin share across baseline controllers, conditions, and approaches selected edges (0, 2) and (1, 4), respectively.

Candidate boundaries were compared using the observations available to FixedTime (45, 10) and RuleBased (threshold 5) when choosing actions on paired normal and disrupted scenarios from validation seeds 100–109. For queue and departures, we chose the candidate whose smallest bin share across all controller, scenario and direction groups was largest: 13.6% for queue (vs. 10.4% and 6.7%) and 9.4% for departures (vs. 0.8% and 6.1%). Even so, 68–77% of EW departure observations fall in the zero bin under every candidate. A separate zero-departure bin captures intervals with no departures. The first green-time boundary matches the 10-second minimum green; the second, at 20 seconds, gave RuleBased the most even NS split. The 20–60 second bin is rarely reached on the EW axis: never under FixedTime and in 1–3% of RuleBased observations. These boundaries reflect the baseline controllers’ observations and may differ from the states the learning agent visits. The environment’s action mask determines which actions are legal.

![Heatmap comparing bin occupancy and normalized entropy across boundary candidates](../validation/bin_balance_heatmap.png)

Each cell shows the normalized entropy and the percentage of observations
in each of the three bins. The four panels compare FixedTime and RuleBased
on paired normal and disrupted scenarios from validation seeds 100–109.

[View the bin counts used in the figure](../validation/bin_counts.csv).

#### Departure history

The history agent tracks the six most recent decision intervals. For each
axis it records the total departures in an interval only if that axis was
green for all five seconds. A full green interval with zero departures is
a valid observation. Red and partially green intervals occupy a slot in
the window but provide no departure count for that axis. The window is
cleared at the start of each episode.

For each axis the agent subtracts the oldest valid count from the newest.
A change of at least +2 vehicles is increasing. A change of −2 vehicles or
less is decreasing. Smaller changes are maintaining. The trend is
unavailable when the window contains fewer than two valid counts.
The two-vehicle threshold corresponds to 0.4 vehicles/s over five seconds.

The current-observation encoding has 4,374 possible state combinations.
Adding one four-category trend per axis raises this upper bound to 69,984.
The first current-observation training run visited 871 distinct states.

### Q-learning update

Each state tuple maps to two Q-values in the order `HOLD`, `SWITCH`.
Both values start at zero for unseen states. At each decision,
epsilon-greedy selection uses the current observation's `act_mask`.
Exploration samples uniformly from legal actions. Greedy selection
chooses a legal action with the highest Q-value and breaks ties uniformly.

The agent updates the value of the action it took:

```math
Q(s_t,a_t) \leftarrow Q(s_t,a_t)
+ \alpha \left[y_t - Q(s_t,a_t)\right]
```

The target uses the next observation's action mask on nonterminal steps:

```math
y_t =
\begin{cases}
r_t, & \text{if the episode ends},\\[4pt]
r_t + \gamma \displaystyle\max_{a' \in \mathcal{A}_{\mathrm{legal}}(o_{t+1})}
Q(s_{t+1}, a'), & \text{otherwise}.
\end{cases}
```

Here, $\alpha$ is the learning rate, $\gamma$ is the discount factor,
and $\mathcal{A}_{\mathrm{legal}}(o_{t+1})$ is the set of actions allowed
by the next observation's `act_mask`. The reward $r_t$ is defined in the
[reward scaling](#reward-scaling) section.

### Q-learning training

Each training run uses 2,000 episodes with scenario seeds 1000–2999.
Normal and disrupted episodes alternate, starting with a normal episode
at seed 1000. This gives 1,000 episodes per condition. Disrupted episodes
sample one disruption using `np.random.default_rng([seed, 1])`.

The learning rate is 0.1 and the discount factor is 0.95. Epsilon decays
linearly from 0.20 on the first episode to 0.02 on the last. Each run uses
a separate seed for the agent's action selection.

Each variant trained on the same scenarios for each of three agent seeds (0, 1, 2). Greedy validation used the same ten scenario pairs before training and every 100 episodes. The held-out evaluation used the final checkpoint and greedy action selection (epsilon = 0).

I compared learning rates 0.10 and 0.05 for current-observation Q-learning using validation only. With the
same epsilon schedule (0.20 to 0.02), 0.05 reduced fluctuations and
average wait across late checkpoints. I retained 0.10 because its final
2,000-episode policies had lower mean waits across the three agent seeds
in both normal and disrupted validation scenarios.

## Validation

### Baseline selection

The tuning objective was the unweighted mean of the ten normal validation episodes’ mean waits. The base arrival rate was 0.15 vehicles/s on each approach, with a peak of 0.65 on N and S. All candidate runs cleared their queues.

The fixed-time search compared 28 NS/EW target pairs in 5 s increments (NS 30–60 s, EW 10–25 s). Targets of (45, 10) s gave the lowest mean wait at 13.75 s. The (40, 10) s alternative had a lower episode p95 (41.24 vs. 47.17 s) and a higher mean (13.90 s). With 5 s decisions and 3 s clearance, the selected schedule gives a 45 s first NS green, then 47 s NS and 12 s EW greens in a 65 s cycle.

RuleBased used the same objective and validation seeds. Threshold 5 gave the lowest mean wait among the five candidates. Both baselines kept their selected settings for disrupted and held-out runs.

| Threshold | Mean episode wait (s) | Mean episode p95 wait (s) |
| --- | ---: | ---: |
| 1 | 16.20 | 40.30 |
| 2 | 15.63 | 39.60 |
| 3 | 13.85 | 34.36 |
| 4 | 13.44 | 33.04 |
| **5 (selected)** | **12.84** | **31.20** |

#### Development example

On seed 42, all four settings passed all 2,235 arrivals. The tuned rule reduced mean wait by 24.8% relative to tuned fixed-time control, with larger maximum queues on N and S.

| Controller | Mean wait (s) | p95 wait (s) | Maximum queues (N, S, E, W) |
| --- | ---: | ---: | --- |
| Untuned fixed (30, 30) | 145.45 | 368.3 | 182, 152, 14, 13 |
| Tuned fixed (45, 10) | 14.54 | 60.0 | 17, 17, 24, 16 |
| Rule, threshold 2 | 11.98 | 25.0 | 25, 19, 10, 8 |
| Tuned rule, threshold 5 | 10.94 | 25.0 | 21, 19, 9, 10 |

### Detector saturation under a fixed validation incident

Using fixed targets (45, 10), K=7, and paired validation seeds 100-109:

| Condition | N | S | E | W | All step-direction pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 25.64% | 23.53% | 24.38% | 29.10% | 25.66% |
| N half capacity, [600, 900) s | 56.30% | 23.53% | 24.38% | 29.10% | 33.33% |

Saturation means the returned post-step observation equals K (true queue >= K,
including equality). Counts are pooled across seeds, with 3,650 returned steps
per condition: 3,650 samples per direction and 14,600 step-direction pairs.
The denominator includes clearance, drain, and the terminal step; reset is
excluded. A shortened final step still counts as one observation. This measures
the whole episode, not just the incident window. All runs drained. Because the
fixed schedule is unchanged, the other directions have identical observations
in paired normal/disrupted runs. Saturation supports the partial-observation
premise but does not establish that history improves control.

### Matched validation at K = 7

All four controllers used the same ten validation scenario seeds (100–109).
For each seed the normal and disrupted scenarios shared identical arrivals.
Each table entry is the average of ten episode mean waits in seconds.
All vehicles departed before the drain limit in every validation run.

| Controller | Training agent seed | Normal mean wait (s) | Disrupted mean wait (s) |
| --- | --- | ---: | ---: |
| FixedTime (45, 10) | — | 13.75 | 32.76 |
| RuleBased (threshold 5) | — | **12.84** | **31.06** |
| Current-observation Q-learning | 0 | 14.69 | 33.78 |
| Current-observation Q-learning | 1 | 13.94 | 32.84 |
| Current-observation Q-learning | 2 | 12.96 | 32.66 |
| **Current-observation mean** | **0–2** | **13.86** | **33.09** |
| History-augmented Q-learning | 0 | 16.37 | 41.82 |
| History-augmented Q-learning | 1 | 15.88 | 39.89 |
| History-augmented Q-learning | 2 | 14.91 | 37.75 |
| **History-augmented mean** | **0–2** | **15.72** | **39.82** |

RuleBased achieved the lowest mean wait in both validation conditions.
At the final checkpoint, adding departure history increased mean wait
for all three training seeds. Averaged across seeds, the increase was
1.86 s under normal demand and 6.73 s under disruption.

## Held-out results

### Comparison across detector ranges

Mean waiting time in seconds on test seeds 3000–3019. Each condition
contains 20 scenarios. Q-learning entries show the mean ± sample SD
across the three training-seed means.

| K | Condition | FixedTime | RuleBased | Current Q-learning | History Q-learning |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Normal | 13.81 | 11.86 | 24.93 ± 8.76 | 99.28 ± 74.40 |
| 3 | Disrupted | 22.75 | 20.08 | 37.58 ± 13.16 | 108.24 ± 70.30 |
| 7 | Normal | 13.81 | 12.70 | 13.55 ± 0.50 | 15.42 ± 0.69 |
| 7 | Disrupted | 22.75 | 21.24 | 22.11 ± 0.77 | 28.05 ± 3.53 |
| 14 | Normal | 13.81 | 12.64 | 13.55 ± 0.50 | 15.42 ± 0.69 |
| 14 | Disrupted | 22.75 | 20.15 | 22.11 ± 0.77 | 28.05 ± 3.53 |

RuleBased had the lowest mean wait in all six conditions. History
Q-learning showed the largest variation at K = 3. Its normal-condition
mean wait ranged from 18.72 to 165.41 s across training seeds.

The K = 3 comparison changes both the detector range and the queue-bin
edges. The edges are (0, 2) at K = 3 and (1, 4) at K = 7 and K = 14.

At K = 7 and K = 14, both Q-learning variants produced byte-identical Q-tables and validation curves for each training seed, and identical held-out episode results. Both encodings group every observed queue of five or more vehicles in the same bin. RuleBased uses the clipped counts directly, so it could respond differently at the two caps.

All 960 runs finished with zero vehicles remaining. Full tables include
episode-averaged p95 wait, directional maximum queues, and individual
training seeds.

[K = 3 tables](../results/experiments/k3/test/summary.md) ·
[K = 7 tables](../results/experiments/k7/test/summary.md) ·
[K = 14 tables](../results/experiments/k14/test/summary.md)

### Waiting times at K = 7

Each condition contains 20 episodes per policy. P95 is the average of the episode-level 95th percentiles. Each black dot represents one RL training seed. RuleBased had the lowest mean and p95 in both conditions. Under disruption, the episode p95 was 90.17 s for FixedTime, 76.46 s for current-observation Q-learning and 70.00 s for RuleBased.

![Mean and p95 waiting time under normal and disrupted traffic](../results/experiments/k7/test/wait_comparison.png)

### Detector saturation on held-out scenarios

An approach was saturated when its post-step queue observation reached K.
Each rate includes the full episode through the drain period. For each
policy, counts were pooled across the 20 test scenarios. The overall rate
is the fraction of all approach–step pairs at the cap. RL results average
the rates of the three training seeds.

![Overall detector saturation by controller and condition at K=7](../results/experiments/k7/test/saturation.png)

Under disruption, RuleBased reached the detector cap on 25.77% of approach–step pairs, compared with 20.81% in normal traffic. [Saturation rates by approach and policy](../results/experiments/k7/test/saturation_summary.csv).

### One held-out disruption at K = 7

I selected the lowest held-out scenario seed (3000) and RL training seed (0).
East-approach capacity fell to 52.2% of nominal capacity from 528 s to
961 s. The plots show 120 s before the disruption and 180 s after it.

![True and observed east-approach queues for four controllers](../results/experiments/k7/test/incident_queues.png)

![NS and EW departures per five seconds with signal timing](../results/experiments/k7/test/incident_departures_phase.png)

### Departure history window sensitivity

The original six-interval window spans 30 s. The fixed-time baseline takes 65 s (13 decisions) to complete a steady cycle. An axis needs two full-green departure counts in the window to have a valid trend. To test whether a longer window addresses missing observations, both 20 intervals (100 s) and 26 intervals (130 s) were trained from scratch at each cap. Each of the 18 runs used the original 2,000 episodes, exploration schedule and training seeds (0–2). The six-interval reference uses the saved policies. All comparisons use the final greedy policies on the same paired scenarios.

| K | Window (intervals) | Validation normal (s) | Validation disrupted (s) | Test normal (s) | Test disrupted (s) | Test incident trends unavailable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 6 | 107.79 | 140.31 | 99.28 | 108.24 | 27.8% |
| 3 | 20 | 37.19 | 64.50 | 32.76 | 50.70 | 0.0% |
| 3 | 26 | 31.59 | 62.19 | 34.07 | 49.39 | 0.0% |
| 7, 14 | 6 | 15.72 | 39.82 | 15.42 | 28.05 | 33.0% |
| 7, 14 | 20 | 18.99 | 47.23 | 18.22 | 33.51 | 0.0% |
| 7, 14 | 26 | 21.48 | 48.82 | 20.99 | 33.40 | 0.0% |

Waiting times average episode means over 10 validation or 20 test scenarios per condition and then over three training seeds. Every episode cleared its queues. The last column pools one trend per axis at each decision starting inside the disruption, for 7,368 axis observations per cap and window. At K = 7, the six-interval policy produced 2,430 unavailable trends. Both longer windows reduced this count to zero. K = 7 and K = 14 again produced byte-identical Q-tables for each matched window and training seed. [Per-seed results and incident counts](../results/sensitivity/history_windows.csv).

At K = 3, increasing the window to 26 cut the disrupted test mean from 108.24 s to 49.39 s, still above 37.58 s for current-observation Q-learning and 22.75 s for FixedTime. At K = 7 and 14, the six-interval policy had the lowest mean wait of the three windows in both conditions, even though its trend was sometimes unavailable. The window changes both availability and the time span between the counts being compared. This explains why the experiment can identify a window-length effect without isolating missing values as its cause.

### RuleBased threshold sensitivity

The original threshold search stopped at five, its best candidate at K = 7. A follow-up search covered integer thresholds 1 through 2K at each cap. Each cap used the threshold with the lowest mean wait on **normal validation** seeds 100–109 for both test conditions. This uses the original selection objective. The test seeds had already been inspected in the main comparison.

| K | Selected threshold | Normal validation (s) | Test normal, 5 → selected (s) | Test disrupted, 5 → selected (s) |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 5 | 12.03 | 11.86 → 11.86 | 20.08 → 20.08 |
| 7 | 8 | 11.90 | 12.70 → 11.91 | 21.24 → 19.28 |
| 14 | 11 | 12.06 | 12.64 → 12.28 | 20.15 → 19.42 |

At threshold five the controller requested switches on 18.2%, 21.5% and 21.5% of normal test decisions at K = 3, 7 and 14. These rates pool all decisions, including those with only one legal action. K = 3 had the lowest disrupted test mean under the shared threshold. With cap-specific thresholds, K = 7 had the lowest disrupted test mean. At K = 7, threshold nine minimized disrupted validation wait (29.01 s), while the normal-validation objective selected eight. [Threshold sweep and switch counts](../results/sensitivity/rule_thresholds.csv).

### Generalization to a 600-second disruption

I chose a fixed duration of 600 s before evaluating the policies. This
extends the longest training disruption by 150 s. Even the latest possible
start at 900 s leaves 300 s of vehicle arrivals after the disruption ends.

For each held-out seed from 3000 to 3019, I kept the original arrivals,
affected approach, start time and capacity factor. I changed only the
duration of the disruption. The normal episode served as a reproducibility
check. All four controllers used their original K = 7 settings.

| Controller | Original mean wait (s) | 600 s mean wait (s) | Original p95 wait (s) | 600 s p95 wait (s) |
| --- | ---: | ---: | ---: | ---: |
| FixedTime | 22.75 | 37.49 | 90.17 | 185.12 |
| RuleBased | 21.24 | 33.84 | 70.00 | 126.13 |
| Current Q-learning | 22.11 | 35.41 | 76.46 | 134.77 |
| History Q-learning | 28.05 | 45.97 | 86.95 | 157.19 |

Both columns for each metric use the same 20 disrupted scenarios. The
original disruptions lasted 150–450 s by design. The new disruptions all
lasted 600 s. P95 values are averages of episode-level 95th percentiles.
Q-learning values are averaged across three training seeds.

RuleBased had the smallest increase in mean wait (+12.60 s) and the lowest
mean and p95 waits under 600-second disruptions. Current Q-learning ranked
second on both metrics. FixedTime had a lower mean wait than History
Q-learning (37.49 vs. 45.97 s), but a higher p95 (185.12 vs. 157.19 s).
All vehicles completed their trips in all 320 runs, including the 160
normal runs.

[Full results for the 600-second disruption test](../results/experiments/k7/duration_600s/summary.md)

### Paired waiting-time differences and training-seed variability

#### Increase in mean wait under disruption

For each scenario seed, I subtracted normal mean wait from disrupted mean
wait. The table shows the average of these 20 paired differences in seconds.
For each Q-learning variant, I averaged the three training seeds within
each scenario before computing the difference.

| Detector cap | Disruption duration | FixedTime | RuleBased | Current Q-learning | History Q-learning |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 150–450 s | +8.95 | +8.23 | +12.65 | +8.96 |
| 7 | 150–450 s | +8.95 | +8.53 | +8.56 | +12.63 |
| 14 | 150–450 s | +8.95 | +7.51 | +8.56 | +12.63 |
| 7 | 600 s | +23.68 | +21.13 | +21.87 | +30.54 |

#### Training-seed variability and paired controller differences

Mean wait is reported in seconds. For each Q-learning variant, SD is the
sample standard deviation across the three training-seed means. The two
difference columns compare controllers on the same 20 scenarios. The last
column counts scenarios where History had a lower mean wait than Current.

| Detector cap | Test condition | Current mean ± SD (s) | History mean ± SD (s) | Current − RuleBased (s) | History − Current (s) | Scenarios where History outperformed Current |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 | Normal | 24.93 ± 8.76 | 99.28 ± 74.40 | +13.07 | +74.35 | 0/20 |
| 3 | Disrupted, 150–450 s | 37.58 ± 13.16 | 108.24 ± 70.30 | +17.49 | +70.67 | 0/20 |
| 7 | Normal | 13.55 ± 0.50 | 15.42 ± 0.69 | +0.84 | +1.87 | 2/20 |
| 7 | Disrupted, 150–450 s | 22.11 ± 0.77 | 28.05 ± 3.53 | +0.88 | +5.94 | 0/20 |
| 14 | Normal | 13.55 ± 0.50 | 15.42 ± 0.69 | +0.91 | +1.87 | 2/20 |
| 14 | Disrupted, 150–450 s | 22.11 ± 0.77 | 28.05 ± 3.53 | +1.96 | +5.94 | 0/20 |
| 7 | Normal, repeated for the 600 s test | 13.55 ± 0.50 | 15.42 ± 0.69 | +0.84 | +1.87 | 2/20 |
| 7 | Disrupted, 600 s | 35.41 ± 1.84 | 45.97 ± 6.62 | +1.58 | +10.55 | 0/20 |

The two normal scenarios where History reduced mean wait were seeds 3004
and 3011. The same two seeds appear in all three rows reporting 2/20.

The original six-interval history policy had a higher mean wait than
current-observation Q-learning in every condition. At K = 7 it reduced
normal wait on two scenarios (3004 and 3011), averaging over training
seeds. It reduced wait on none of the 20 disrupted scenarios. Extending
the disruptions to 600 s widened the average history penalty from 5.94 s
to 10.55 s.

Training-seed variability was largest at K = 3. The history policy's
normal mean wait was 99.28 ± 74.40 s. Instability was already visible in
validation. From episode 1,900 to 2,000, normal validation wait rose from
15.02 to 119.83 s for seed 0 and from 53.81 to 185.47 s for seed 1.
The held-out comparison used the frozen final checkpoint for every seed.

At K = 7 and K = 14, the queue-bin edges were identical. All six matched
Q-table pairs were byte-identical, so these two caps provide one distinct
RL comparison. The normal episodes in the 600-second test also repeat
the original K = 7 normal evaluation.

[Scenario-level paired differences](../results/experiments/paired_waits.csv)

## Reproducing the experiments

From the repository root, follow the [Quick start](../README.md#quick-start) to install the dependencies and run the saved policies. The following commands reproduce the K = 7 training runs, validation, and analyses.

```sh
python -m src.train --k 7
python -m src.train --k 7 --history
python -m src.run_experiments validation --k 7
python -m src.run_experiments test --k 7
python -m src.summarize_test --k 7 --output results/experiments/k7/test/summary.md
python -m src.analyze_saturation --k 7
python -m src.plot_k7_results
```

Training writes Q-tables and curves to `results/` and `results/history/` at K = 7. At K = 3 or 14, training uses the `current/` and `history/` subfolders under `results/k3/` or `results/k14/`. Evaluation writes to `results/experiments/k<K>/<split>/`. Run `python -m src.plot_learning_curve` to plot the default learning curves or `python -m src.test` to evaluate the saved current-observation policy from training seed 0 on normal validation scenario 100.

Run the follow-up comparisons from the same repository root. The rule sweep writes validation and test summaries. The history comparison reuses the six-interval policies and trains the longer-window policies from scratch.

```sh
python -m experiments.rule_thresholds
python -m experiments.history_windows
```

### Source map

| Task | Modules in `src/` | Purpose |
| --- | --- | --- |
| Simulation | [`config.py`](../src/config.py), [`scenario.py`](../src/scenario.py), [`env.py`](../src/env.py) | Set caps and timings, generate paired arrivals and disruptions, and advance the intersection. |
| Controllers | [`controllers.py`](../src/controllers.py), [`q_learning.py`](../src/q_learning.py), [`history.py`](../src/history.py) | Run baselines and episodes, train or apply a tabular policy, and compute departure trends. |
| Experiments | [`train.py`](../src/train.py), [`run_experiments.py`](../src/run_experiments.py), [`summarize_test.py`](../src/summarize_test.py) | Train policies, replay them on a split, and aggregate the episode metrics. |
| Diagnostics | [`check_bins.py`](../src/check_bins.py), [`check_disruption.py`](../src/check_disruption.py), [`check_history.py`](../src/check_history.py), [`DeltaW.py`](../src/DeltaW.py), [`test.py`](../src/test.py) | Inspect state bins, verify disruption and trend logic, measure reward increments, and replay one saved policy. |
| Analysis and figures | [`analyze_saturation.py`](../src/analyze_saturation.py), [`plot_bin_counts.py`](../src/plot_bin_counts.py), [`plot_learning_curve.py`](../src/plot_learning_curve.py), [`plot_k7_results.py`](../src/plot_k7_results.py) | Measure detector saturation and plot bin occupancy, learning curves and K = 7 test results. |
| Package | [`__init__.py`](../src/__init__.py) | Marks src as a Python package for module commands. |

### Running a single baseline comparison

This example compares both baselines on seed 42 using identical arrivals. The disrupted run halves northbound capacity for 300 s.

```python
from src.config import Config, N, S
from src.scenario import make_scenario, with_disruption
from src.env import IntersectionEnv
from src.controllers import FixedTime, RuleBased, run_episode

cfg = Config()

normal = make_scenario(
    seed=42,
    cfg=cfg,
    base=0.15,
    peak=0.65,
    peak_dirs=(N, S),
)
disrupted = with_disruption(
    normal, direction=N, start=600, duration=300, alpha=0.5
)

env = IntersectionEnv(cfg)

for condition, scenario in (("normal", normal), ("disrupted", disrupted)):
    for controller in (FixedTime((45, 10)), RuleBased(threshold=5)):
        result = run_episode(env, controller, scenario)
        print(condition, controller.name)
        print(result["metrics"])
```

`run_episode()` resets the environment and controller for each run. It returns:

- `result["metrics"]`: the final episode statistics.
- `result["logs"]`: one evaluator log per decision interval, including the
  requested action and reward.

### Simulator checks

Manual checks during development covered vehicle conservation, accumulated waiting, observation clipping, repeated-run reproducibility, and fractional service at capacities of 1.0, 0.5 and 0.25 vehicle/s. One-second checks covered green-time constraints and departures during red and clearance.

### Limitations for the report

The main comparison applies the threshold selected at K = 7 to all three caps. The maximum observed queue difference between axes is 2K (6, 14 and 28 vehicles). A five-vehicle gap therefore triggers different switching behavior as K changes. The cross-cap RuleBased results combine detector range and threshold effects.

The history-window and threshold comparisons were motivated by the original test results and reuse those seeds. Treat them as follow-up sensitivity analyses. A fresh scenario set would be needed to confirm a revised default.

### Model scope

The simulator models straight-through traffic with unlimited queue storage. It omits turns, pedestrians, lane changes, travel time, spillback and camera image processing. The two lanes on each approach share one queue and one detector cap. The default service rate of 0.5 vehicle/s/lane corresponds to 1,800 vehicles/hour/lane. [FHWA Traffic Signal Timing Manual, Chapter 3](https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter3.htm).
