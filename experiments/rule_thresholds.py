"""
Compare RuleBased switch thresholds at detector caps of 3, 7, and 14 vehicles.

For each cap, select a threshold on normal validation traffic. 
Evaluate it alongside the original threshold of 5 on matched normal and disrupted test scenarios.
"""

from statistics import mean

from src.config import (
    config_for_k,
    ACTION_SWITCH,
    TEST_SCENARIO_SEEDS,
    VALIDATION_SCENARIO_SEEDS,
    BASELINE_RULE_THRESHOLD
)
from src.controllers import RuleBased, run_episode
from src.env import IntersectionEnv
from src.scenario import build_scenario_pairs
from .history_windows import write_results


OUTPUT_PATH = "results/sensitivity/rule_thresholds.csv"


def evaluate(cfg, pairs, threshold, split):
    """
    Yield one summary per traffic condition for the given cap and threshold.
    """
    for condition, scenarios in pairs.items():
        waits = []
        decisions = switches = remaining = 0

        for scenario in scenarios:
            result = run_episode(IntersectionEnv(cfg), RuleBased(threshold), scenario)

            # Each scenario contributes single mean wait for vehicles that passed
            waits.append(result["metrics"]["mean_wait_completed"])

            remaining += result["metrics"]["remaining"]
            decisions += len(result["logs"])

            # Count switch requests recorded
            switches += sum(step["action"] == ACTION_SWITCH for step in result["logs"])

        yield dict(
            k=cfg.max_observable(), 
            threshold=threshold, 
            split=split,
            condition=condition, 
            episodes=len(waits), 
            mean_wait_s=mean(waits),
            switch_requests=switches, 
            decisions=decisions, 
            remaining=remaining,
        )


def main():
    """
    Sweep validation thresholds, test the selected rules, and save the results.
    """
    rows = []
    for k in (3, 7, 14):
        cfg = config_for_k(k)
        pairs = build_scenario_pairs(cfg, VALIDATION_SCENARIO_SEEDS)

        # Each axis has 2 queues capped at k (largest possible gap = 2k)
        candidates = [row for threshold in range(1, 2 * k + 1)
                      for row in evaluate(cfg, pairs, threshold, "validation")]
        rows.extend(candidates)

        # Choose the lowest normal-validation mean wait and break ties with the smaller threshold.
        best = min((row for row in candidates if row["condition"] == "normal"),
                    key=lambda row: (row["mean_wait_s"], row["threshold"]))
        test = build_scenario_pairs(cfg, TEST_SCENARIO_SEEDS)

        # Test both rules on the same scenarios
        for threshold in sorted({BASELINE_RULE_THRESHOLD, best["threshold"]}):
            # If validation select 5, run it once
            rows.extend(evaluate(cfg, test, threshold, "test"))

    write_results(rows, OUTPUT_PATH)


if __name__ == "__main__":
    main()
