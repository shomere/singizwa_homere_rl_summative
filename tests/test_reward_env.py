import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pytest
from gymnasium.utils.env_checker import check_env

from environment.custom_env import CancerPathwayEnv
from environment.reward import compute_reward


def patient(treated=False, urgency=2, wait=3, worsened=False):
    return {"stage": 1, "urgency": urgency, "wait_time": wait, "treated": treated, "just_worsened": worsened}


def test_reward_five_untreated():
    r = compute_reward([patient() for _ in range(5)], True, [], 0)
    assert r == pytest.approx(-1.0)


def test_reward_one_timely_treatment():
    done = patient(treated=True)
    r = compute_reward([patient() for _ in range(4)] + [done], True, [done], 0)
    assert r == pytest.approx(14.2)


def test_mistakes_are_penalised():
    assert compute_reward([], False, [], 0) == pytest.approx(-1.0)
    assert compute_reward([], True, [], 1) == pytest.approx(-0.5)


def test_gymnasium_api():
    check_env(CancerPathwayEnv(), skip_render_check=True)


def test_episode_ends_and_obs_in_range():
    env = CancerPathwayEnv()
    obs, _ = env.reset(seed=0)
    for _ in range(env.max_steps + 1):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == (32,) and obs.min() >= 0 and obs.max() <= 1
        if term or trunc:
            break
    assert term or trunc