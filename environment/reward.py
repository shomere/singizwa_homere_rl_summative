"""Reward function for the cancer care pathway environment.

Priority (highest first): (1) delay, (2) treatment started, (3) mistakes.
Delay terms accumulate every step, so they dominate over an episode.
"""

TARGET_WINDOW = 60        # steps; treatment started within this window earns the bonus
DELAY_COST = 0.1          # per untreated patient per step, multiplied by urgency (1-3)
WORSEN_PENALTY = 5.0      # one-off, when a waiting patient's condition worsens
TREAT_REWARD = 10.0       # patient starts treatment
TIMELY_BONUS = 5.0        # extra, if treatment started within TARGET_WINDOW
PROGRESS_BONUS = 1.0      # valid step forward on the pathway (reward shaping)
INVALID_PENALTY = 1.0     # impossible action (skips a step / no free capacity)
IDLE_PENALTY = 0.5        # chose to wait while a useful action was available


def compute_reward(patients, action_valid, treated_this_step, wasted_slots, progress=0):
    """Sum of every event that happened in this step.

    patients          : list of patient dicts (needs urgency, treated, just_worsened)
    action_valid      : False if the chosen action was impossible
    treated_this_step : patients whose treatment started during this step
    wasted_slots      : number of idle-capacity events this step (0 or 1)
    progress          : number of valid pathway advances made by the action (0 or 1)
    """
    reward = 0.0

    # 1. Delay cost: every untreated patient, every step, scaled by urgency
    for p in patients:
        if not p["treated"]:
            reward += -DELAY_COST * p["urgency"]

    # 2. Worsening: only patients who just crossed the threshold
    for p in patients:
        if p["just_worsened"]:
            reward += -WORSEN_PENALTY

    # 3. Treatment started
    for p in treated_this_step:
        reward += TREAT_REWARD
        if p["wait_time"] <= TARGET_WINDOW:
            reward += TIMELY_BONUS

    # 4. Shaping and mistakes
    reward += PROGRESS_BONUS * progress
    if not action_valid:
        reward += -INVALID_PENALTY
    reward += -IDLE_PENALTY * wasted_slots

    return reward