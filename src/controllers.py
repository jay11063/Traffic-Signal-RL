"""
Define baseline traffic signal controllers and run simulation episodes.
"""

from .config import ACTION_HOLD, ACTION_SWITCH, DIRS_IN_PHASE, BASELINE_GREEN_TIMES, BASELINE_RULE_THRESHOLD


class Controller:
    """
    Define how a controller resets, processes observations, and selects actions.
    """
    name = "base"
    def reset(self): pass
    def act(self, obs):
        raise NotImplementedError
    def observe(self, obs):
        return obs


class FixedTime(Controller):
    """
    When both actions are legal, switch once the current phase reaches its target green time.
    """
    name = "fixed_time"

    def __init__(self, green_times=BASELINE_GREEN_TIMES):
        self.green_times = green_times

    def act(self, obs) -> int:
        mask = obs["act_mask"]

        if not mask[ACTION_HOLD]:
            return ACTION_SWITCH

        if not mask[ACTION_SWITCH]:
            return ACTION_HOLD

        phase = obs["phase"]
        target_time = self.green_times[phase]

        if obs["phase_time"] >= target_time:
            return ACTION_SWITCH

        return ACTION_HOLD


class RuleBased(Controller):
    """
    When both actions are legal, switch if the opposing axis 
        has a larger observed queue and the gap reaches the threshold.
    """
    name = "rule_based"

    def __init__(self, threshold=2):
        self.threshold = threshold

    def act(self, obs) -> int:
        mask = obs["act_mask"]

        if not mask[ACTION_HOLD]:
            return ACTION_SWITCH

        if not mask[ACTION_SWITCH]:
            return ACTION_HOLD

        phase = obs["phase"]
        queues = obs["queue_observation"]

        current_queue = sum(queues[direction] for direction in DIRS_IN_PHASE[phase])
        other_queue = sum(queues[direction] for direction in DIRS_IN_PHASE[1 - phase])

        difference = other_queue - current_queue
        if difference > 0 and difference >= self.threshold:
            return ACTION_SWITCH

        return ACTION_HOLD


def run_episode(env, controller, scenario) -> dict:
    """
    Run one scenario and return episode metrics and per-step logs.
    """
    controller.reset()
    obs = controller.observe(env.reset(scenario))

    logs = []
    done = False

    while not done:
        action = controller.act(obs)

        raw_obs, reward, done, info = env.step(action)
        obs = controller.observe(raw_obs)

        logs.append({
            **info,
            "action": action,
            "reward": reward
        })

    return {
        "metrics": env.metrics(),
        "logs": logs
    }

