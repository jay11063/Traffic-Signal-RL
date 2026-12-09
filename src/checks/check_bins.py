"""
Compare candidate bin edges using FixedTime and RuleBased validation runs.

For normal and disrupted traffic, write the number of observations in each of the three bins 
    for every candidate edge pair to validation/bin_counts.csv.
"""

from collections import Counter, defaultdict

import csv
from pathlib import Path

from ..config import (
    Config, 
    DIRECTION, 
    N, S, E, W, 
    VALIDATION_SCENARIO_SEEDS, 
    BASELINE_GREEN_TIMES, 
    BASELINE_RULE_THRESHOLD,
)
from ..controllers import FixedTime, RuleBased
from ..env import IntersectionEnv
from ..q_learning import bin_index
from ..scenario import build_scenario_pairs


def collect_observations(cfg, controller, scenario):
    """
    Yield the observation each time the controller is about to choose an action.
    """
    env = IntersectionEnv(cfg)
    obs = env.reset(scenario)
    controller.reset()

    done = False
    while not done:
        # Record what the controller sees before action
        yield obs
        action = controller.act(obs)
        obs, _, done, _ = env.step(action)


def main():
    """
    Count validation observation is candidate bins for ('queues', 'departures', 'green time')
    """

    cfg = Config()
    controllers = (
        FixedTime(BASELINE_GREEN_TIMES), 
        RuleBased(threshold=BASELINE_RULE_THRESHOLD)
    )

    # Both edges are inclusive upper bounds: (1, 4) gives bins 0–1, 2–4, and 5+.
    candidates = {
        "queue": [(1, 4), (2, 5), (2, 6)],
        "departures": [(0, 2), (0, 4), (0, 6)],
        "green": [(9, 19), (9, 24), (9, 29)],
    }
    histograms = defaultdict(Counter)

    pairs = build_scenario_pairs(cfg, VALIDATION_SCENARIO_SEEDS)
    for condition, scenarios in pairs.items():
        for scenario in scenarios:
            for controller in controllers:
                # Keep counts separate for each condition and controller
                group = (condition, controller.name)

                # Count detector readings by approach / departures by axis / green time by phase
                for obs in collect_observations(cfg, controller, scenario):
                    for direction, value in zip(DIRECTION, obs["queue_observation"]):
                        histograms[group, "queue", direction][value] += 1

                    # Sum departures from the previous step
                    departures = obs["throughput"]
                    histograms[group, "departures", "NS"][departures[N] + departures[S]] += 1
                    histograms[group, "departures", "EW"][departures[E] + departures[W]] += 1

                    # Group elapsed green time by signal phase
                    phase = ("NS", "EW")[obs["phase"]]
                    histograms[group, "green", phase][obs["phase_time"]] += 1

    output_path = Path("validation") / "bin_counts.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "condition", "controller", "feature", "label",
            "low_edge", "high_edge",
            "bin_0_count", "bin_1_count", "bin_2_count", "total",
        ])

        for (group, feature, label), histogram in histograms.items():
            condition, controller = group
            print(f"\n{condition} | {controller} | {feature} {label}")

            # Compare every candidate using the same observed values
            for edges in candidates[feature]:
                counts = [0, 0, 0]
                for value, frequency in histogram.items():
                    # Add all occurrences to bin
                    counts[bin_index(value, edges)] += frequency

                low, high = edges
                writer.writerow([
                    condition, controller, feature, label,
                    low, high, counts[0], counts[1], counts[2], sum(counts),
                ])
                print(f"  {edges} -> {counts}")

    print(f"\nSaved bin counts to {output_path}")


if __name__ == "__main__":
    main()