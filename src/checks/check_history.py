
"""
Check how the history agent computes departure trends from full-green intervals.

Cover zero departures, partial-green intervals, trend thresholds, and the six-interval window. 
Verify that starting a new episode clears the history.

I used LLM to write parts of the functions in this file.
"""

from ..config import Config, PHASE_NS, PHASE_EW
from ..history import DECREASING, MAINTAINING, INCREASING, UNAVAILABLE
from ..q_learning import HistoryQLearning


def obs(phase, time, departures):
    return {
        "phase": phase,
        "phase_time": time,
        "throughput": departures,  # N, S, E, W
    }


def main():
    cfg = Config()
    agent = HistoryQLearning(cfg)
    ns, ew = PHASE_NS, PHASE_EW

    def check(phase, time, departures, expected):
        result = agent.observe(obs(phase, time, departures))
        assert result["departure_trends"] == expected, result

    # The initial observation has no completed interval.
    check(ns, 0, (0, 0, 0, 0), (UNAVAILABLE, UNAVAILABLE))
    assert len(agent.history) == 0

    # NS counts of 3, 4 and 5 give changes of +1 and +2.
    check(ns, 5,  (2, 1, 0, 0), (UNAVAILABLE, UNAVAILABLE))
    check(ns, 10, (2, 2, 0, 0), (MAINTAINING, UNAVAILABLE))
    check(ns, 15, (3, 2, 0, 0), (INCREASING, UNAVAILABLE))

    # Only two seconds were green after the switch. Both axes skip this count.
    check(ew, 2, (0, 0, 1, 1), (INCREASING, UNAVAILABLE))
    assert agent.history[-1] == (None, None)

    # A full green with zero departures counts. EW falls from 2 to 0.
    check(ew, 7,  (0, 0, 1, 1), (INCREASING, UNAVAILABLE))
    check(ew, 12, (0, 0, 0, 0), (INCREASING, DECREASING))
    assert agent.history[-1] == (None, 0)

    # The oldest NS count drops out. The change from 4 to 5 is maintaining.
    check(ew, 17, (0, 0, 0, 0), (MAINTAINING, DECREASING))
    assert len(agent.history) == cfg.history_length == 6

    # One NS count remains, so its trend is unavailable.
    check(ew, 22, (0, 0, 0, 0), (UNAVAILABLE, DECREASING))

    # Starting a new episode clears the window.
    agent.reset()
    assert len(agent.history) == 0
    check(ns, 0, (0, 0, 0, 0), (UNAVAILABLE, UNAVAILABLE))
    assert len(agent.history) == 0

    print("History checks passed.")


if __name__ == "__main__":
    main()