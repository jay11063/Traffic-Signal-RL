"""
Evaluate baseline and Q learning policies.

I used LLM to write parts of the functions in this file.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .config import (
    config_for_k, 
    DIRECTION, 
    TEST_SCENARIO_SEEDS, 
    VALIDATION_SCENARIO_SEEDS, 
    BASELINE_GREEN_TIMES, 
    BASELINE_RULE_THRESHOLD,
)
from .controllers import FixedTime, RuleBased, run_episode
from .env import IntersectionEnv
from .q_learning import HistoryQLearning, QLearning, load_q_table
from .train import policy_folder
from .scenario import build_scenario_pairs, with_disruption


def build_controllers(cfg):
    """
    Yield (name, training_seed, controller) for each policy.

    Baselines use None for the training seed. Each Q-learning controller loads the table 
        for its training seed and runs with exploration disabled.
    """

    yield "FixedTime", None, FixedTime(BASELINE_GREEN_TIMES)
    yield "RuleBased", None, RuleBased(threshold=BASELINE_RULE_THRESHOLD)

    for variant in ("current", "history"):
        for training_seed in (0, 1, 2):

            # History adds two axis trends to the eight fields in the current state.
            if variant == "history":
                agent = HistoryQLearning(cfg, epsilon=0.0, seed=0)
                state_length = 10

            else:
                agent = QLearning(epsilon=0.0, seed=0, queue_edges=cfg.queue_edges())
                state_length = 8

            folder = policy_folder(cfg.max_observable(), variant == "history")
            path = folder / f"q_table_seed_{training_seed}.json"
            agent.q_table = load_q_table(path)

            if not agent.q_table or any(len(s) != state_length for s in agent.q_table):
                raise ValueError(f"Unexpected Q-table format in {path}")

            yield variant, training_seed, agent


def main(split, k=7):
    """
    Evaluate all policies on the selected split and save one row per episode.

    Write episode metrics to episodes.csv and episodes.json, then print each policy's mean wait for normal and disrupted traffic.
    """

    cfg = config_for_k(k)
    seeds = VALIDATION_SCENARIO_SEEDS if split == "validation" else TEST_SCENARIO_SEEDS
    scenarios = build_scenario_pairs(cfg, seeds)
    rows = []

    # Keep the test arrivals, affected direction, start time, and capacity factor.
    # Change only the disruption duration to 600 seconds.
    if split == "duration_600s":
        longer_disruptions = []
        for normal, original in zip(scenarios["normal"], scenarios["disrupted"], strict=True):
            (incident,) = original.disruptions
            direction, start, _, alpha = incident
            longer = with_disruption(normal, direction, start, 600, alpha)

            assert normal.seed == original.seed == longer.seed
            assert normal.arrivals is original.arrivals is longer.arrivals
            assert longer.disruptions == [(direction, start, start + 600, alpha)]
            longer_disruptions.append(longer)

        scenarios["disrupted"] = longer_disruptions

    for name, training_seed, controller in build_controllers(cfg):
        for condition in ("normal", "disrupted"):
            for scenario in scenarios[condition]:
                result = run_episode(IntersectionEnv(cfg), controller, scenario)
                metrics = result["metrics"]

                row = {
                    "controller": name,
                    "agent_seed": training_seed,
                    "scenario_seed": scenario.seed,
                    "condition": condition,
                    "mean_wait_completed": metrics["mean_wait_completed"],
                    "p95_wait_completed": metrics["p95_wait_completed"],
                    "total_arrived": metrics["total_arrived"],
                    "total_passed": metrics["total_passed"],
                    "remaining": metrics["remaining"],
                    "unfinished_ratio": metrics["unfinished_ratio"],
                }
                for direction, count in zip(DIRECTION, metrics["max_queue"]):
                    row[f"max_queue_{direction}"] = count

                assert row["total_arrived"] == row["total_passed"] + row["remaining"]
                rows.append(row)

    output_dir = Path("results/experiments") / f"k{k}" / split
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "episodes.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2, allow_nan=False)

    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} episode results to {output_dir}")
    print(f"Runs with unfinished vehicles: {sum(r['remaining'] > 0 for r in rows)}")

    # Average episode means within each condition, keeping training seeds separate.
    for name, training_seed in dict.fromkeys((r["controller"], r["agent_seed"]) for r in rows):
        values = []
        for condition in ("normal", "disrupted"):
            waits = [
                r["mean_wait_completed"] for r in rows
                if r["controller"] == name and r["agent_seed"] == training_seed
                and r["condition"] == condition
            ]
            # An episode with no departures has no completed mean.
            value = "n/a" if None in waits else f"{mean(waits):.2f}"
            values.append(value)
        print(f"{name:10} seed={str(training_seed):4}  normal={values[0]}  disrupted={values[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("validation", "test", "duration_600s"))
    parser.add_argument("--k", type=int, choices=(3, 7, 14), default=7)
    args = parser.parse_args()
    main(args.split, k=args.k)