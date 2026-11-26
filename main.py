"""Entry point.  `uv run main.py` with no arguments launches the GUI demo of the best trained agent.

    uv run main.py                                   # demo (same as: play)
    uv run main.py train --algo ppo                  # one default run
    uv run main.py train --algo all --sweep          # 10 runs x 4 algorithms (long)
    uv run main.py train --algo dqn --sweep --only 0 1 2
    uv run main.py analyze                           # tables, best-model selection, report figures
    uv run main.py snapshot                          # environment pictures for the report
"""
from __future__ import annotations

import argparse
import os


def snapshot():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    from environment.custom_env import CancerPathwayEnv
    from play import _rule_policy
    from training.analysis import ASSETS
    ASSETS.mkdir(exist_ok=True)
    env = CancerPathwayEnv(render_mode="rgb_array")
    env.reset(seed=7)
    shots = {0: "env_start", 18: "env_mid", 40: "env_late"}
    mpimg.imsave(ASSETS / "env_start.png", env.render())
    for t in range(1, 41):
        _, _, term, trunc, _ = env.step(_rule_policy(env))
        if t in shots:
            mpimg.imsave(ASSETS / f"{shots[t]}.png", env.render())
        if term or trunc:
            break
    print(f"Saved environment pictures in {ASSETS}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("train")
    t.add_argument("--algo", choices=["dqn", "reinforce", "ppo", "a2c", "all"], required=True)
    t.add_argument("--sweep", action="store_true")
    t.add_argument("--frames", type=int, default=None)
    t.add_argument("--only", type=int, nargs="*", default=None, help="run indices (0-9) to execute in a sweep")
    p = sub.add_parser("play")
    p.add_argument("--algo", default="best")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--no-gui", action="store_true")
    sub.add_parser("analyze")
    sub.add_parser("snapshot")
    a = ap.parse_args()

    if a.cmd in (None, "play"):
        from play import play
        if a.cmd is None:
            play()
        else:
            play(a.algo, a.episodes, a.seed, a.fps, gui=not a.no_gui)
    elif a.cmd == "train":
        from training import common
        frames = a.frames or common.TOTAL_FRAMES
        algos = ["dqn", "reinforce", "ppo", "a2c"] if a.algo == "all" else [a.algo]
        for algo in algos:
            if algo == "dqn":
                from training import dqn_training as m
                (m.run_sweep(frames, a.only) if a.sweep else m.train_dqn({}, 0, frames))
            else:
                from training import pg_training as m
                (m.run_sweep(algo, frames, a.only) if a.sweep else m.TRAINERS[algo]({}, 0, frames))
    elif a.cmd == "analyze":
        from training.analysis import run_all
        run_all()
    elif a.cmd == "snapshot":
        snapshot()


if __name__ == "__main__":
    main()