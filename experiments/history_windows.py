"""Compare final history policies at 6, 20 and 26 decision intervals."""

import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from src.config import TEST_SCENARIO_SEEDS, VALIDATION_SCENARIO_SEEDS, config_for_k
from src.env import IntersectionEnv
from src.history import UNAVAILABLE
from src.q_learning import HistoryQLearning, load_q_table
from src.scenario import build_scenario_pairs
from src.train import main as train_agent, policy_folder


def evaluate(cfg, q_table, seed, pairs, split):
    # Keep the greedy tie-breaking stream in the same order as run_experiments.
    agent = HistoryQLearning(cfg, epsilon=0.0, seed=0)
    agent.q_table = q_table
    for condition, scenarios in pairs.items():
        waits = []
        incident_slots = unavailable = unfinished = remaining = 0
        for scenario in scenarios:
            env = IntersectionEnv(cfg)
            agent.reset()
            obs = agent.observe(env.reset(scenario))
            event = scenario.disruptions[0] if scenario.disruptions else None
            while True:
                if event and event[1] <= env.t < event[2]:
                    trends = obs["departure_trends"]
                    incident_slots += len(trends)
                    unavailable += trends.count(UNAVAILABLE)
                raw, _, done, _ = env.step(agent.act(obs))
                obs = agent.observe(raw)
                if done:
                    break
            metrics = env.metrics()
            waits.append(metrics["mean_wait_completed"])
            remaining += metrics["remaining"]
            unfinished += int(metrics["remaining"] > 0)
        yield dict(k=cfg.max_observable(), window=cfg.history_length, agent_seed=seed,
                   split=split, condition=condition, episodes=len(waits),
                   mean_wait_s=mean(waits), incident_unavailable=unavailable,
                   incident_axis_decisions=incident_slots, unfinished_episodes=unfinished,
                   remaining=remaining)


def main():
    rows = []
    with TemporaryDirectory() as tmp:
        for k in (3, 7, 14):
            base = config_for_k(k)
            validation = build_scenario_pairs(base, VALIDATION_SCENARIO_SEEDS)
            test = build_scenario_pairs(base, TEST_SCENARIO_SEEDS)
            for window in (6, 20, 26):
                cfg = replace(base, history_length=window)
                for seed in (0, 1, 2):
                    if window == 6:
                        path = policy_folder(k, True) / f"q_table_seed_{seed}.json"
                        table = load_q_table(path)
                    else:
                        agent = train_agent(k=k, agent_seed=seed, use_history=True,
                                            history_length=window, curve_path=Path(tmp) / "curve.csv")
                        table = agent.q_table
                    rows.extend(evaluate(cfg, table, seed, validation, "validation"))
                    rows.extend(evaluate(cfg, table, seed, test, "test"))
    write_results(rows)


def write_results(rows):
    path = Path("results/sensitivity/history_windows.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
