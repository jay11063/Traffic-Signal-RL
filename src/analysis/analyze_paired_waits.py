import csv
from pathlib import Path
from statistics import mean

from ..config import TEST_SCENARIO_SEEDS


ROOT = Path("results/experiments")
EXPERIMENTS = ((3, "test"), (7, "test"), (14, "test"), (7, "duration_600s"))
AGENT_SEEDS = {
    "FixedTime": ("",),
    "RuleBased": ("",),
    "current": ("0", "1", "2"),
    "history": ("0", "1", "2"),
}
CONDITIONS = ("normal", "disrupted")


def paired_rows(k, split):
    path = ROOT / f"k{k}" / split / "episodes.csv"
    waits = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (
                int(row["scenario_seed"]),
                row["condition"],
                row["controller"],
                row["agent_seed"],
            )
            if key in waits:
                raise ValueError(f"Duplicate episode in {path}: {key}")
            waits[key] = float(row["mean_wait_completed"])

    expected = {
        (scenario, condition, controller, agent)
        for scenario in TEST_SCENARIO_SEEDS
        for condition in CONDITIONS
        for controller, agents in AGENT_SEEDS.items()
        for agent in agents
    }
    if waits.keys() != expected:
        raise ValueError(f"Unexpected or missing episodes in {path}")

    for scenario in TEST_SCENARIO_SEEDS:
        row = {"k": k, "split": split, "scenario_seed": scenario}
        values = {}
        for controller, agents in AGENT_SEEDS.items():
            for condition in CONDITIONS:
                values[controller, condition] = mean(
                    waits[scenario, condition, controller, agent] for agent in agents
                )
            row[f"{controller}_disrupted_minus_normal_s"] = (
                values[controller, "disrupted"] - values[controller, "normal"]
            )

        for condition in CONDITIONS:
            row[f"current_minus_rulebased_{condition}_s"] = (
                values["current", condition] - values["RuleBased", condition]
            )
            row[f"history_minus_current_{condition}_s"] = (
                values["history", condition] - values["current", condition]
            )
        yield row


def main():
    rows = [row for k, split in EXPERIMENTS for row in paired_rows(k, split)]
    output = ROOT / "paired_waits.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} paired scenario rows to {output}")


if __name__ == "__main__":
    main()
