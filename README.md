# Traffic-Signal-RL

COMP 3106 · Introduction to Artificial Intelligence · Carleton University, Fall 2026

Individual project by Jaeyoon Lee

**Does recent departure history help a traffic signal when its detectors can see only the first few vehicles in each queue?** I compared four controllers at one simulated intersection. Each test scenario ran twice with the same arrivals. In the disrupted run, one approach temporarily lost capacity.

| Controller | How it chooses whether to hold or switch |
| --- | --- |
| FixedTime | Targets 45 s of north-south green and 10 s of east-west green. |
| RuleBased | Switches when the opposing axis has at least five more observed vehicles than the green axis. |
| Current Q-learning | Uses clipped queues, recent departures, signal phase and elapsed green time. |
| History Q-learning | Adds a departure trend for each axis over the last six decision intervals. |

## Main result

With a detector cap of seven vehicles per approach, RuleBased had the lowest mean wait under disruption (21.24 s), followed by Current Q-learning (22.11 s), FixedTime (22.75 s) and History Q-learning (28.05 s). Adding history increased mean wait on all 20 disrupted scenarios after averaging over the three training seeds.

![Mean and p95 waiting times by controller at K = 7](results/experiments/k7/test/wait_comparison.png)

Bars average 20 scenarios per condition. The p95 panel averages each episode's 95th percentile. Each dot represents one Q-learning training seed.

<details>
<summary>Watch the queue animation for all four controllers (K = 7)</summary>

![Actual and detected queues for all four controllers during an east-approach disruption. Each detector sees up to seven vehicles.](docs/assets/queue_demo.gif)

</details>

## Quick start

From the repository root, use Python 3.10 (tested with 3.10.11). The trained policies are included.

```sh
python -m pip install -r requirements.txt
python -m src.test
```

This prints the metrics for one saved policy on normal validation seed 100. To replay the full K = 7 comparison and regenerate its waiting-time and incident figures, run both commands below.

```sh
python -m src.run_experiments test --k 7
python -m src.plots.plot_k7_results
```

## Where to go next

- [Study design and code walkthrough](docs/study-design.md) follows one decision from traffic arrivals through the Q-learning update.
- [Experiment notes](docs/experiment-notes.md) compare detector caps, paired waiting times, training seeds and the two follow-up experiments.
- [Reproducing the experiments](docs/reproduction.md) maps commands to their inputs and outputs.
