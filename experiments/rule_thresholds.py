"""Check how detector cap and switch threshold interact on paired scenarios."""

import csv
from pathlib import Path
from statistics import mean

from src.config import ACTION_SWITCH, TEST_SCENARIO_SEEDS, VALIDATION_SCENARIO_SEEDS, config_for_k
from src.controllers import RuleBased, run_episode
from src.env import IntersectionEnv
from src.scenario import build_scenario_pairs


def evaluate(cfg, pairs, threshold, split):
    for condition, scenarios in pairs.items():
        waits = []
        decisions = switches = remaining = 0
        for scenario in scenarios:
            result = run_episode(IntersectionEnv(cfg), RuleBased(threshold), scenario)
            waits.append(result["metrics"]["mean_wait_completed"])
            remaining += result["metrics"]["remaining"]
            decisions += len(result["logs"])
            switches += sum(step["action"] == ACTION_SWITCH for step in result["logs"])
        yield dict(k=cfg.max_observable(), threshold=threshold, split=split,
                   condition=condition, episodes=len(waits), mean_wait_s=mean(waits),
                   switch_requests=switches, decisions=decisions, remaining=remaining)


def main():
    rows = []
    for k in (3, 7, 14):
        cfg = config_for_k(k)
        pairs = build_scenario_pairs(cfg, VALIDATION_SCENARIO_SEEDS)
        # A difference greater than 2K is unreachable with two clipped queues per axis.
        candidates = [row for threshold in range(1, 2 * k + 1)
                      for row in evaluate(cfg, pairs, threshold, "validation")]
        rows.extend(candidates)
        best = min((row for row in candidates if row["condition"] == "normal"),
                   key=lambda row: (row["mean_wait_s"], row["threshold"]))
        test = build_scenario_pairs(cfg, TEST_SCENARIO_SEEDS)
        for threshold in sorted({5, best["threshold"]}):
            rows.extend(evaluate(cfg, test, threshold, "test"))
    path = Path("results/sensitivity/rule_thresholds.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
