"""Shared helpers for all four algorithms: env factory, networks, evaluation, IO."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchrl.envs import GymWrapper, RewardSum, TransformedEnv

from environment.custom_env import CancerPathwayEnv

try:  # newer TorchRL renamed SyncDataCollector -> Collector
    from torchrl.collectors import Collector as SyncCollector
except ImportError:  # older TorchRL
    from torchrl.collectors import SyncDataCollector as SyncCollector

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"
SELECT_SEEDS = list(range(30_000, 30_010))      # periodic evaluation / best-checkpoint selection
EVAL_SEEDS = list(range(10_000, 10_020))        # reported "mean reward" of the selected checkpoint
GENERALIZATION_SEEDS = list(range(20_000, 20_050))  # unseen initial states for the report
OBS_DIM, N_ACTIONS = 32, 7
TOTAL_FRAMES = int(os.environ.get("RL_TOTAL_FRAMES", 80_000))  # same budget for every algorithm


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(seed: int | None = None) -> TransformedEnv:
    """TorchRL env wrapping the custom Gymnasium env (categorical actions, tracks episode reward)."""
    env = TransformedEnv(GymWrapper(CancerPathwayEnv(), categorical_action_encoding=True), RewardSum())
    if seed is not None:
        env.set_seed(seed)
    return env


def make_mlp(out_dim: int, hidden: int = 128, depth: int = 2, act: str = "relu") -> nn.Sequential:
    activation = {"relu": nn.ReLU, "tanh": nn.Tanh}[act]
    layers, d = [], OBS_DIM
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), activation()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


# ---- evaluation (greedy policy on the raw Gymnasium env) -------------------------------
def evaluate(net: nn.Module, seeds=EVAL_SEEDS) -> dict:
    """Run the greedy policy (argmax of Q-values or logits) on fixed unseen seeds."""
    env = CancerPathwayEnv()
    rets, treated, waits, worsened = [], [], [], []
    net.eval()
    with torch.no_grad():
        for s in seeds:
            obs, _ = env.reset(seed=int(s))
            done, total, info = False, 0.0, {}
            while not done:
                a = int(net(torch.as_tensor(obs, dtype=torch.float32)).argmax())
                obs, r, term, trunc, info = env.step(a)
                total += r
                done = term or trunc
            rets.append(total)
            treated.append(info["n_treated"] / info["n_patients"])
            waits.append(info["mean_wait_treated"])
            worsened.append(info["n_worsened"] / info["n_patients"])
    net.train()
    return {"mean_return": float(np.mean(rets)), "std_return": float(np.std(rets)),
            "treated_frac": float(np.mean(treated)), "mean_wait": float(np.mean(waits)),
            "worsened_frac": float(np.mean(worsened)), "returns": [float(x) for x in rets]}


# ---- checkpoints -------------------------------------------------------------------
def save_checkpoint(path: Path, algo: str, cfg: dict, net: nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"algo": algo, "cfg": cfg, "state_dict": net.state_dict()}, path)


def load_checkpoint(path: Path | str) -> tuple[str, dict, nn.Module]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    net = make_mlp(N_ACTIONS, cfg.get("hidden", 128), cfg.get("depth", 2), cfg.get("act", "relu"))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return ckpt["algo"], cfg, net


def model_path(algo: str, name: str = "best") -> Path:
    sub = "dqn" if algo == "dqn" else "pg"
    return MODEL_DIR / sub / f"{algo}_{name}.pt"


# ---- logging -----------------------------------------------------------------------
def save_log(algo: str, run_id: int, log: dict) -> None:
    d = LOG_DIR / algo
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"run_{run_id:02d}.json", "w") as f:
        json.dump(log, f)


def convergence_episode(returns, window: int = 30, frac: float = 0.9) -> int | None:
    """First episode where the moving average reaches `frac` of the way from the start level
    to the final plateau (mean of the last 50 episodes). None if the run never gets there."""
    r = np.asarray(returns, dtype=float)
    if len(r) < window + 50:
        return None
    ma = np.convolve(r, np.ones(window) / window, mode="valid")
    start, plateau = ma[0], r[-50:].mean()
    if plateau <= start:
        return None
    target = start + frac * (plateau - start)
    hit = np.where(ma >= target)[0]
    return int(hit[0] + window) if len(hit) else None


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self.t0