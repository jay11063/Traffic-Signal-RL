"""Plot one held-out disruption and the full K=7 waiting-time comparison.

The incident example uses the lowest held-out scenario seed and the lowest RL training seed. 
Waiting-time summaries use all test scenarios and RL seeds.

I used LLM to write parts of the functions in this file.
"""

import csv
from itertools import groupby
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.config import DIRECTION, E, N, S, W, TEST_SCENARIO_SEEDS, config_for_k
from src.controllers import run_episode
from src.env import IntersectionEnv
from src.run_experiments import build_controllers
from src.scenario import build_scenario_pairs


OUT = Path(__file__).resolve().parents[2] / "results" / "experiments" / "k7" / "test"
LABELS = {
    "FixedTime": "FixedTime",
    "RuleBased": "RuleBased",
    "current": "Current Q-learning",
    "history": "History Q-learning",
}
NS_COLOR = "#27678c"
EW_COLOR = "#bb581e"
RED_COLOR = "#b9b9b9"


class TraceEnv(IntersectionEnv):
    """Record the signal used on each tick and the data returned by each step."""

    def reset(self, scenario):
        self.signals = []
        self.steps = []
        return super().reset(scenario)

    def _tick(self):
        super()._tick()
        # A green tick increments phase_time. It stays zero on all-red ticks,
        # including the last clearance tick when clearing returns to zero.
        signal = self.phase if self.phase_time > 0 else -1
        self.signals.append(signal)

    def step(self, action):
        obs, reward, done, info = super().step(action)
        departures = obs["throughput"]
        self.steps.append({
            "t": info["t"],
            "true": info["queue_real"],
            "clipped": obs["queue_observation"],
            "ns": departures[N] + departures[S],
            "ew": departures[E] + departures[W],
        })
        return obs, reward, done, info


def collect_traces(episode_rows):
    cfg = config_for_k(7)
    pairs = build_scenario_pairs(cfg, TEST_SCENARIO_SEEDS)
    incident = pairs["disrupted"][0]
    assert incident.seed == min(TEST_SCENARIO_SEEDS)

    traces = {}
    for name, agent_seed, controller in build_controllers(cfg):
        if agent_seed not in (None, 0):
            continue

        if agent_seed is not None:
            for normal in pairs["normal"]:
                run_episode(IntersectionEnv(cfg), controller, normal)

        env = TraceEnv(cfg)
        metrics = run_episode(env, controller, incident)["metrics"]

        # Verify that the plotted run reproduces the committed test episode.
        csv_seed = "" if agent_seed is None else str(agent_seed)
        expected = next(
            row for row in episode_rows
            if row["controller"] == name
            and row["agent_seed"] == csv_seed
            and int(row["scenario_seed"]) == incident.seed
            and row["condition"] == "disrupted"
        )
        for key in ("mean_wait_completed", "p95_wait_completed"):
            assert isclose(metrics[key], float(expected[key])), (name, key)
        assert len(env.signals) == env.steps[-1]["t"]

        traces[name] = (env.steps, env.signals)

    return incident, traces

def plot_incident(incident, traces):
    direction, start, end, alpha = incident.disruptions[0]
    approach = DIRECTION[direction]
    left, right = start - 120, end + 180
    title = (
        f"K=7 | test seed {incident.seed} | {approach} capacity "
        f"{alpha:.1%} during [{start}, {end}) s | RL agent seed 0"
    )

    # Figure 1: shared queue scale for all four controllers.
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (name, (steps, _)) in zip(axes, traces.items()):
        times = [row["t"] for row in steps]
        ax.axvspan(start, end, color="#f3c875", alpha=0.30, label="Disruption")
        ax.plot(times, [r["true"][direction] for r in steps],
                color=NS_COLOR, label="True queue")
        ax.plot(times, [r["clipped"][direction] for r in steps],
                color=EW_COLOR, linestyle="--", label="Observed queue")
        ax.set_ylabel("Vehicles")
        ax.set_title(LABELS[name], loc="left", fontsize=10)
        ax.set_xlim(left, right)

    axes[0].legend(loc="upper right", ncol=3)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle(f"{approach} approach queue\n{title}")
    fig.tight_layout()
    fig.savefig(OUT / "incident_queues.png", dpi=180)
    plt.close(fig)

    # Figure 2: each row has a departure plot and a narrow signal strip.
    fig, axes = plt.subplots(
        8, 1, figsize=(12, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 0.55] * 4},
    )
    signal_colors = {0: NS_COLOR, 1: EW_COLOR, -1: RED_COLOR}

    for index, (name, (steps, signals)) in enumerate(traces.items()):
        ax, strip = axes[2 * index:2 * index + 2]
        visible = [r for r in steps if left <= r["t"] <= right]
        times = [r["t"] for r in visible]

        ax.axvspan(start, end, color="#f3c875", alpha=0.30)
        ax.plot(times, [r["ns"] for r in visible], color=NS_COLOR, label="NS")
        ax.plot(times, [r["ew"] for r in visible], color=EW_COLOR, label="EW")
        ax.set_ylim(-0.5, 10.5)
        ax.set_ylabel("Veh. / 5 s")
        ax.set_title(LABELS[name], loc="left", fontsize=10)

        # signals[t] describes the actual interval [t, t+1).
        t = 0
        for signal, ticks in groupby(signals):
            duration = sum(1 for _ in ticks)
            if t < right and t + duration > left:
                strip.broken_barh(
                    [(t, duration)], (0, 1), facecolors=signal_colors[signal]
                )
            t += duration

        strip.set_ylim(0, 1)
        strip.set_yticks([])
        strip.set_ylabel("Light", rotation=0, ha="right", va="center")
        strip.set_xlim(left, right)

    axes[-1].set_xlabel("Simulation time (s)")
    fig.suptitle(f"Axis departures and signal timing\n{title}")
    fig.legend(
        handles=[
            Patch(color=NS_COLOR, label="NS departures / NS green"),
            Patch(color=EW_COLOR, label="EW departures / EW green"),
            Patch(color=RED_COLOR, label="All red"),
            Patch(color="#f3c875", label="Disruption"),
        ],
        loc="lower center", ncol=4, frameon=False,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.98))
    fig.savefig(OUT / "incident_departures_phase.png", dpi=180)
    plt.close(fig)


def plot_waits(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    metrics = [
        ("mean_wait_completed", "Mean wait"),
        ("p95_wait_completed", "Episode p95 wait"),
    ]
    conditions = [
        ("normal", -0.18, NS_COLOR),
        ("disrupted", 0.18, EW_COLOR),
    ]

    for ax, (metric, title) in zip(axes, metrics):
        for condition, offset, color in conditions:
            for i, name in enumerate(LABELS):
                selected = [
                    row for row in rows
                    if row["controller"] == name and row["condition"] == condition
                ]
                seeds = ("0", "1", "2") if name in ("current", "history") else ("",)
                policy_means = []
                for seed in seeds:
                    episodes = [r for r in selected if r["agent_seed"] == seed]
                    assert sorted(int(r["scenario_seed"]) for r in episodes) == list(
                        TEST_SCENARIO_SEEDS
                    )
                    policy_means.append(mean(float(r[metric]) for r in episodes))

                x = i + offset
                ax.bar(x, mean(policy_means), width=0.32, color=color, alpha=0.78,
                       label=condition.capitalize() if i == 0 else None)
                if len(policy_means) == 3:
                    ax.scatter([x - 0.05, x, x + 0.05], policy_means,
                               s=22, color="black", zorder=3)

        ax.set_xticks(range(4), ["FixedTime", "RuleBased", "Current RL", "History RL"])
        ax.set_title(title)
        ax.set_ylabel("Seconds")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0].legend()
    fig.suptitle("Held-out waiting time at K=7 | dots show RL training seeds 0, 1, 2")
    fig.tight_layout()
    fig.savefig(OUT / "wait_comparison.png", dpi=180)
    plt.close(fig)


def main():
    with (OUT / "episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    incident, traces = collect_traces(rows)
    plot_incident(incident, traces)
    plot_waits(rows)
    print(f"Saved three figures to {OUT}")


if __name__ == "__main__":
    main()