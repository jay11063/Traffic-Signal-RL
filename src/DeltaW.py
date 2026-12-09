"""
Measure the vehicle-seconds of waiting added during each decision step (ΔW).

Pool steps across ten validation scenarios and report the mean 
    and 95th percentile of ΔW for FixedTime and RuleBased, separately for normal and disrupted traffic.
"""
import numpy as np

from src.config import Config, VALIDATION_SCENARIO_SEEDS, BASELINE_GREEN_TIMES, BASELINE_RULE_THRESHOLD
from src.scenario import build_scenario_pairs
from src.env import IntersectionEnv
from src.controllers import FixedTime, RuleBased, run_episode


def main():
    cfg = Config()

    controllers = {
        "FixedTime (45, 10)": FixedTime(BASELINE_GREEN_TIMES),
        "RuleBased (threshold=5)": RuleBased(threshold=BASELINE_RULE_THRESHOLD),
    }

    # Pool waiting increments separately for each condition and controller.
    conditions = ("normal", "disrupted")
    delta_w = {(condition, name): [] for condition in conditions for name in controllers}

    pairs = build_scenario_pairs(cfg, VALIDATION_SCENARIO_SEEDS)
    for condition, scenarios in pairs.items():
        for scenario in scenarios:
            for name, controller in controllers.items():
                result = run_episode(IntersectionEnv(cfg), controller, scenario)
                for log in result["logs"]:
                    delta_w[condition, name].append(log["wait_increment"])

    # Calculate statistics across all steps from all ten seeds.
    for (condition, name), values in delta_w.items():
        mean = np.mean(values)
        p95 = np.percentile(values, 95)

        print(f"\n{condition.capitalize()} | {name}")
        print(f"Number of steps: {len(values)}")
        print(f"Total waiting: {sum(values)}")
        print(f"Mean: {mean}")
        print(f"p95: {p95}")
        print(f"Mean / p95: {mean:.1f} / {p95:.1f}")


if __name__ == "__main__":
    main()
