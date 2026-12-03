"""Replay one saved policy on the first normal validation scenario."""

from src.config import Config, VALIDATION_SCENARIO_SEEDS
from src.controllers import run_episode
from src.env import IntersectionEnv
from src.q_learning import QLearning, load_q_table
from src.scenario import make_scenario


def main():
    cfg = Config()
    agent = QLearning(epsilon=0.0, seed=0)
    agent.q_table = load_q_table("results/q_table_seed_0.json")
    assert agent.q_table

    seed = VALIDATION_SCENARIO_SEEDS[0]
    scenario = make_scenario(seed, cfg, base=0.15, peak=0.65)
    result = run_episode(IntersectionEnv(cfg), agent, scenario)

    print(f"Loaded states: {len(agent.q_table)}")
    print(result["metrics"])


if __name__ == "__main__":
    main()
