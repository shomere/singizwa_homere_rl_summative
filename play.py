"""Watch a trained agent coordinate patients through the cancer care pathway (GUI + terminal log).

    uv run python play.py                       # best model overall, 3 episodes
    uv run python play.py --algo ppo --episodes 5 --fps 8
    uv run python play.py --no-gui              # terminal only
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from environment.custom_env import ACTION_NAMES, CancerPathwayEnv
from training.analysis import best_overall
from training.common import load_checkpoint, model_path


def _rule_policy(env):
    """Fallback if no trained model exists yet: serve the furthest-along patient first."""
    for a in (6, 5, 4, 3, 2, 1):
        if env._candidate(a) is not None:
            return a
    return 0


def load_agent(algo: str = "best"):
    if algo == "best":
        found = best_overall()
        if found is None:
            return "rule-based fallback (no trained model found)", None
        algo, path = found
    else:
        path = model_path(algo, "best")
        if not path.exists():
            return f"rule-based fallback (no model for {algo})", None
    name, cfg, net = load_checkpoint(path)
    return name.upper(), net


def play(algo: str = "best", episodes: int = 3, seed: int = 123, fps: int = 6, gui: bool = True) -> None:
    agent_name, net = load_agent(algo)
    env = CancerPathwayEnv(render_mode="human" if gui else None)
    env.metadata["render_fps"] = fps
    print(f"\n=== Cancer Care Pathway Coordinator | agent: {agent_name} ===")
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        if gui:
            env.render()
        print(f"\n--- Episode {ep + 1} | {len(env.patients)} patients | seed {seed + ep} ---")
        done, total, info = False, 0.0, {}
        while not done:
            if net is None:
                a = _rule_policy(env)
            else:
                with torch.no_grad():
                    a = int(net(torch.as_tensor(obs, dtype=torch.float32)).argmax())
            obs, r, term, trunc, info = env.step(a)
            total += r
            done = term or trunc
            print(f"step {env.step_count:3d} | {ACTION_NAMES[a]:<22s} | reward {r:+6.2f} | "
                  f"treated {info['n_treated']:2d}/{info['n_patients']} | worsened {info['n_worsened']} "
                  f"{'| INVALID' if not info['action_valid'] else ''}")
        print(f"Episode {ep + 1} finished in {env.step_count} steps | return {total:.1f} | "
              f"treated {info['n_treated']}/{info['n_patients']} | mean wait {info['mean_wait_treated']:.1f} steps | "
              f"worsened {info['n_worsened']}")
    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="best", choices=["best", "dqn", "reinforce", "ppo", "a2c"])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args()
    play(a.algo, a.episodes, a.seed, a.fps, gui=not a.no_gui)