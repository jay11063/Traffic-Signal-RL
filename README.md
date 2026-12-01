# Traffic-Signal-RL

**COMP 3106 · Introduction to Artificial Intelligence · Carleton University, Fall 2026**

Individual project by Jaeyoon Lee

Can a traffic signal reduce waiting time by learning when to switch if its detectors can see only the first few vehicles in each queue? This project compares four controllers at a single four-way intersection during a simulated weekday rush hour. Each held-out scenario runs twice with identical arrivals. In the second run, one approach temporarily loses capacity, and the controllers must respond using the available observations.

## Controllers

Each controller can hold the current green or request a switch between the north–south and east–west phases every five seconds. The detector reports at most **K vehicles per approach**.

| Controller | How it chooses an action |
| --- | --- |
| FixedTime | Targets 45 s of north–south green and 10 s of east–west green. |
| RuleBased | Requests a switch when the opposing axis has at least five more observed vehicles than the green axis. |
| Current-observation Q-learning | Uses the observed queues, recent departures, current phase and elapsed green time. |
| History-augmented Q-learning | Adds a departure trend for each axis using the last six decision intervals. |

## Key results

**RuleBased had the lowest mean wait in both normal and disrupted traffic in the original comparison.** At K = 7 under disruption, mean wait was 21.24 s for RuleBased, 22.11 s for current-observation Q-learning, 22.75 s for FixedTime and 28.05 s for history-augmented Q-learning (six intervals).

The three detector caps produced **two distinct queue encodings for Q-learning**. At K = 7 and 14, all counts of five or more share one bin, and all six matched Q-tables were byte-identical. RuleBased uses clipped counts directly. Its threshold of five was chosen at K = 7 and reused at K = 3 and 14, so its cross-cap differences also reflect how that threshold interacts with the cap.

See the [RuleBased threshold sensitivity analysis](docs/experiment-notes.md#rulebased-threshold-sensitivity) for the results after tuning the threshold separately at each cap.

![Mean and 95th-percentile waiting times for all four controllers in normal and disrupted traffic at K = 7](results/experiments/k7/test/wait_comparison.png)

Bars average 20 held-out scenarios per condition. The p95 panel averages each episode’s 95th-percentile wait. Each dot represents one Q-learning training seed.

In a [history-window follow-up](docs/experiment-notes.md#departure-history-window-sensitivity), longer windows made both trends available throughout the sampled incidents. At K = 3, longer windows reduced mean wait, but even the 26-interval policy averaged 49.39 s under disruption, more than twice the wait for RuleBased (20.08 s) and FixedTime (22.75 s). At K = 7 and 14, both longer windows increased mean wait.

## Quick start

From the repository root, use Python 3.10 (the project was tested with 3.10.11). The repository includes the trained policies. These commands install the dependencies, evaluate all four controllers at K = 7 and regenerate the waiting-time and incident figures.

```sh
python -m pip install -r requirements.txt
python -m src.run_experiments test --k 7
python -m src.plot_k7_results
```

The evaluator writes 320 episode records to [the K = 7 test directory](results/experiments/k7/test/). The plotting command saves three figures there.

## Documentation and scope

- [Experiment notes](docs/experiment-notes.md) cover the simulator, tuning decisions, validation results, detector saturation, incident plots and training commands.
- Full held-out tables include per-seed waits and directional queue maxima for [K = 3](results/experiments/k3/test/summary.md), [K = 7](results/experiments/k7/test/summary.md) and [K = 14](results/experiments/k14/test/summary.md).

The results apply to straight-through traffic at one intersection under the simulated demand profile. Queue counts approximate a limited-range detector. Turns, pedestrians and spillback are outside the model.
