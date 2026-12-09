"""
Define simulation settings and constants. 
Observation arrays use N, S, E, W order.
"""

from dataclasses import dataclass

DIRECTION = ("N","S","E","W")
N,S,E,W = range(4)
PHASE_NS, PHASE_EW = 0,1

DIRS_IN_PHASE = {PHASE_NS: (N,S), PHASE_EW: (E,W)}
ACTION_HOLD, ACTION_SWITCH = 0,1

TRAIN_SCENARIO_SEEDS = range(1000, 3000)
VALIDATION_SCENARIO_SEEDS = range(100, 110)
TEST_SCENARIO_SEEDS = range(3000, 3020)
QUEUE_EDGES_BY_K = {3: (0, 2), 7: (1, 4), 14: (1, 4)}

DISRUPTION_START_RANGE = (450, 900)
DISRUPTION_DURATION_RANGE = (150, 450)
DISRUPTION_CAPACITY_FACTOR_RANGE = (0.4, 0.6)

BASE_ARRIVAL_RATE = 0.15
PEAK_ARRIVAL_RATE = 0.65

BASELINE_GREEN_TIMES = (45, 10)
BASELINE_RULE_THRESHOLD = 5

@dataclass(frozen=True)
class Config:
    """
    Store settings for the intersection simulation.
    """
    decision_interval: int = 5  # interval (in seconds) at which signal state is decided
    min_green: int = 10         # minimum green time (in seconds)
    max_green: int = 60         # maximum green time (in seconds)
    clearance_time : int= 3     # all red clearance interval (in seconds)
    inflow_duration: int = 1800 # duration (in seconds) during which new vehicles can enter
    drain_cap: int = 900        # maximum time (in seconds) vehicles can clear the intersection after inflow_duration ends

    lanes_per_approach: int = 2
    saturation_flow_per_lane:float = 0.5 # (vehicles / second)
    k:int = 7

    history_length: int = 6
    reward_scale:float = 200.0

    def max_observable(self):
        return self.k

    def queue_edges(self):
        """
        Return two queue bin upper bounds for the current K.

        E.g., K=3 -> (0,2); K=7 -> (1,4)
        """
        return QUEUE_EDGES_BY_K[self.max_observable()]

    def nominal_capacity(self):
        """
        Return lane count multiplied by saturation flow per lane.
        
        Default: 1.0 vehicle per seond
        """
        return self.lanes_per_approach * self.saturation_flow_per_lane

def config_for_k(k):
    """
    Create a configuration with a detector cap of k vehicles per approach.
    """
    if k not in QUEUE_EDGES_BY_K:
        raise ValueError(f"Unsupported detector cap: K={k}")
    return Config(k=k)