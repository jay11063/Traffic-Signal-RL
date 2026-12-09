# Study design and code walkthrough

The experiment asks whether a short history of departures helps a controller when its queue measurements stop at a detector limit, K. A low departure count can mean that few vehicles arrived or that an approach lost capacity. Only the evaluator knows which approach was disrupted.

## Follow one decision through the code

1. [scenario.py](../src/scenario.py) generates the arrivals before the episode starts. A normal/disrupted pair shares the same arrival table. A separate random generator samples the disruption.
2. [env.py](../src/env.py) starts with empty queues and north-south green. At each one-second tick it enforces the green limit, adds arrivals, records peak queues, serves the green approaches and counts one second of waiting for each vehicle left in a queue.
3. Every five seconds the controller sees four queue counts clipped to K, departures during the previous step, the current phase, elapsed green time and the legal actions. The [baselines](../src/controllers.py) use a fixed green target or a queue difference. Both can request HOLD or SWITCH.
4. [q_learning.py](../src/q_learning.py) converts the observation to a state tuple and looks up two action values. During training it explores with probability epsilon. Otherwise it chooses a legal action with the highest value, breaking ties at random.
5. After the environment advances, the agent updates the chosen value by adding `learning_rate * (target - old_value)`. The target is the interval reward plus 0.95 times the best legal next action value. On the terminal step the target is just the reward. Testing uses frozen tables and zero exploration.

### What history adds

Both agents bin each approach queue, total departures on each axis and elapsed green time into three levels each. They also keep the two-valued phase. At K = 7 the queue bins are 0–1, 2–4 and 5 or more. Departure bins are 0, 1–4 and 5 or more per axis. Green-time bins are 0–9, 10–19 and 20 or more seconds.

[history.py](../src/history.py) compares the oldest and newest valid departure counts on each axis within the last six **decision intervals** (30 s). A count is valid when its axis was green for the entire interval. Zero departures during a full green is valid. Red or partly green intervals still occupy a window slot.

For example, full-green counts of 3, 4 and 5 give a change of +2, so the trend is increasing. Changes of −2 or less are decreasing, changes between −1 and +1 are maintaining, and fewer than two valid counts give an unavailable trend. Adding two four-valued trends raises the number of possible state tuples from 4,374 to 69,984. Both agents receive the same training budget.

## Simulator and evaluation

| Setting | Value used in the main comparison |
| --- | --- |
| Intersection | One FIFO queue per approach, representing two straight-through lanes. No turns, pedestrians or spillback. |
| Demand | Poisson arrivals for 1,800 s. Each approach starts at 0.15 vehicles/s. North and south rise to 0.65, plateau and decline over equal thirds. |
| Signal | 10–60 s green, 3 s all-red clearance. Nominal green capacity is 1 vehicle/s per approach. |
| Detectors | The simulator caps the observed queue on each approach at K = 3, 7 or 14 vehicles. These caps correspond to detection ranges of 25, 50 and 100 m, respectively, assuming 7 m per queued vehicle and rounding down. |
| Disruption | One random approach, start 450–900 s, duration 150–450 s and remaining capacity multiplier 0.4–0.6. |
| Reward | Negative total wait added during the decision interval, in vehicle-seconds, divided by 200. True waiting is available for training and evaluation. |
| End of episode | Up to 900 s after arrivals stop to drain remaining queues. Report completed-vehicle mean and p95 wait, maximum queue per approach and unfinished vehicle count. |

[config.py](../src/config.py) defines the default arrival rates and disruption ranges. In [scenario.py](../src/scenario.py), `make_scenario()` uses those rates by default, and `sample_disruption()` draws the disruption start time, duration and capacity multiplier from those ranges. A vehicle that leaves on its arrival tick waits zero seconds. Peak queues are measured after arrivals and before discharge. Each episode's p95 is computed over completed vehicles, then averaged across scenarios.

The model uses the FHWA approximation of 1,800 vehicles per hour of green per lane. Dividing by 3,600 gives 0.5 vehicles/s per lane, or 1.0 vehicle/s for a green approach with two lanes. [FHWA Traffic Signal Timing Manual, Chapter 3](https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter3.htm)

### Simulator checks

Manual checks during development covered vehicle conservation (arrivals equal departures plus vehicles still queued), accumulated waiting, queue observations clipped at K, and repeatability with the same scenario and policy seeds. With a queue present throughout green, approach service rates of 1.0, 0.5 and 0.25 vehicles/s gave one departure every one, two and four seconds, respectively. One-second checks also covered the minimum and maximum green times and confirmed zero departures during red and all-red clearance.

## Which data selected the settings?

| Split | Scenario seeds | Use |
| --- | --- | --- |
| Training | 1000–2999 | 2,000 episodes per agent, alternating normal and disrupted traffic. Agent seeds 0, 1 and 2 control exploration and tie-breaking. |
| Validation | 100–109 | Choose settings and evaluate checkpoints every 100 episodes, including the initial policy at episode 0. |
| Test | 3000–3019 | Compare final frozen policies on 20 matched normal/disrupted pairs. |

- **Baselines.** The lowest average episode mean wait on normal validation traffic selected FixedTime (45, 10) from 28 splits and RuleBased threshold 5 from thresholds 1–5 at K = 7. The main comparison reused both settings at all caps.
- **Queue bins.** Validation compared how often the baselines visited each bin. The queue edges were (0, 2) at K = 3 and (1, 4) at K = 7 and 14. The K = 3 comparison therefore changes both the cap and the encoding. [Validation bin counts](../validation/bin_counts.csv) · [Bin occupancy figure](../validation/bin_balance_heatmap.png)
- **Reward and learning.** Across the two baselines, mean waiting added per validation step was 80–87 vehicle-seconds in normal traffic and 195–205 under disruption. This motivated the divisor of 200. Epsilon decreased linearly from 0.20 to 0.02. Learning rate 0.10 gave lower final validation means than 0.05 for the current-observation agent, although 0.05 gave smoother late checkpoints. [Learning curves](../results/history/current_vs_history.png)
- **Matched validation.** At K = 7 under disruption, validation mean waits were 31.06 s for RuleBased, 32.76 s for FixedTime, 33.09 s for Current and 39.82 s for History. The learning-agent values average three training seeds. [Validation episodes](../results/experiments/k7/validation/episodes.csv)
