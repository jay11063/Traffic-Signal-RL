"""
Pre-generate per-second arrival tables and incident lists for later consumption by the simulator.

Scenario stores the seed, arrivals, and disruptions.
"""


import numpy as np
from .config import (
    N, S, E, W, 
    DISRUPTION_START_RANGE, 
    DISRUPTION_DURATION_RANGE, 
    DISRUPTION_CAPACITY_FACTOR_RANGE,
    BASE_ARRIVAL_RATE,
    PEAK_ARRIVAL_RATE,
)
from dataclasses import dataclass

@dataclass
class Scenario:
    seed: int
    arrivals: list[list[int]] # arrivals[time(sec)][dir]
    disruptions: list # (direction, start, end, alpha)

    def  alpha_at(self, t):
        """
        Return the remaining capacity multiplier for each approach at time t
        """
        alpha = [1.0 for _ in range(4)]

        for direction, start, end, factor in self.disruptions:
            if start <= t < end:
                alpha[direction] = min(alpha[direction], factor)

        return alpha


def rush_profile(t, cfg, peak_dirs, base, peak):
    """
    Return average number of vehicle arrived per second in all directions
    """
    # out of range: to prevent new cars after inflow phase has ended
    if t<0 or t>=cfg.inflow_duration:
        return [0.0 for _ in range(4)]

    progress = t / cfg.inflow_duration # progress ∈ [0,1]

    if progress < (1/3):        # traffic gradually increasing
        level = progress * 3
    elif progress < (2/3):      # the busiest time
        level = 1.0
    else:                       # the end of rush hour
        level = (1-progress)*3

    rates = [base for _ in range(4)]

    for direction in peak_dirs:
        rates[direction] = base + (peak - base) * level

    return rates


def make_scenario(seed, cfg, base=BASE_ARRIVAL_RATE, 
                  peak=PEAK_ARRIVAL_RATE, peak_dirs=(N,S)) -> Scenario:
    """
    Sample per-second vehicle arrivals for all four directions using the scenario seed.

    Return Scenario without disruption.
    """
    rng = np.random.default_rng(seed)
    arrivals = []

    # Pre-compute one row of vehicle arrivals per second, in (N, S, E, W) order
    for t in range(cfg.inflow_duration):
        # Get the expected number of arrivals from each direction during this second
        rates = rush_profile(t,cfg, peak_dirs, base, peak)

        # Sample actual vehicle counts randomly with those means
        counts = rng.poisson(rates)

        # Store one count per direction in N, S, E, W order.
        arrivals.append([int(count) for count in counts])

    return Scenario(seed=seed, arrivals=arrivals, disruptions=[])

def with_disruption(scenario:Scenario, direction:int, start:int, duration:int, alpha:float) -> Scenario:
    """
    Return a new scenario with one more disruption and the same arrival table.
    """
    new_disruptions = scenario.disruptions.copy()
    new_disruptions.append((direction, start, start+duration, alpha))

    return Scenario(seed=scenario.seed, arrivals=scenario.arrivals, disruptions=new_disruptions)


def sample_disruption(scenario: Scenario, rng: np.random.Generator) -> Scenario:
    """
    Return a scenario with one additional sampled disruption.
    """
    direction = int(rng.choice((N,S,E,W)))
    start = int(rng.integers(*DISRUPTION_START_RANGE, endpoint=True)) # (450, 901)
    duration = int(rng.integers(*DISRUPTION_DURATION_RANGE, endpoint=True)) # (150, 451)
    alpha = float(rng.uniform(*DISRUPTION_CAPACITY_FACTOR_RANGE)) # (0.4, 0.6)

    return with_disruption(scenario, direction, start, duration, alpha)


def build_scenario_pairs(cfg, seeds):
    """
    Pair each normal rush hour with a disruption on the same arrivals for every seeds.
    """
    scenarios = {"normal": [], "disrupted": []}

    for seed in seeds:
        normal = make_scenario(seed, cfg)
        disrupted = sample_disruption(
            # Use a separate random stream for disruptions.
            normal, np.random.default_rng([seed, 1])
        )

        # Both scenarios should share the exact same arrivals list.
        assert normal.arrivals is disrupted.arrivals, f"Arrival mismatch at seed {seed}"

        scenarios["normal"].append(normal)
        scenarios["disrupted"].append(disrupted)

    return scenarios
