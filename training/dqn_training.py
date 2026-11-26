"""DQN (value-based) on the cancer care pathway environment, implemented with TorchRL.

Components: epsilon-greedy exploration, replay buffer, target network (soft update),
optional double DQN. Run directly for one default run or the full 10-run sweep:
    uv run python -m training.dqn_training            # one run
    uv run python -m training.dqn_training --sweep    # 10 hyper-parameter runs
"""
from __future__ import annotations

import argparse
import copy

import torch
from tensordict.nn import TensorDictSequential
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.modules import EGreedyModule, QValueActor
from torchrl.objectives import DQNLoss, SoftUpdate

from training import common
from training.common import (SELECT_SEEDS, SyncCollector, TOTAL_FRAMES, Timer, convergence_episode, evaluate,
                             make_env, make_mlp, model_path, save_checkpoint, save_log, set_seed)

DEFAULT = dict(lr=1e-3, gamma=0.99, buffer_size=50_000, batch_size=128, eps_start=1.0, eps_end=0.05,
               eps_anneal_frames=30_000, tau=0.01, double_dqn=False, hidden=128, depth=2, act="relu",
               frames_per_batch=64, updates_per_batch=32, warmup_frames=1_000, seed=0)


def train_dqn(cfg: dict, run_id: int = 0, total_frames: int = TOTAL_FRAMES, eval_every: int = 5_000,
              verbose: bool = True) -> dict:
    cfg = {**DEFAULT, **cfg}
    set_seed(cfg["seed"])
    env = make_env(cfg["seed"])

    qnet = make_mlp(common.N_ACTIONS, cfg["hidden"], cfg["depth"], cfg["act"])
    qactor = QValueActor(qnet, in_keys=["observation"], spec=env.action_spec)
    egreedy = EGreedyModule(spec=env.action_spec, eps_init=cfg["eps_start"], eps_end=cfg["eps_end"],
                            annealing_num_steps=cfg["eps_anneal_frames"])
    explore_policy = TensorDictSequential(qactor, egreedy)

    collector = SyncCollector(env, explore_policy, frames_per_batch=cfg["frames_per_batch"],
                                  total_frames=total_frames)
    buffer = ReplayBuffer(storage=LazyTensorStorage(cfg["buffer_size"]), batch_size=cfg["batch_size"])
    loss_fn = DQNLoss(qactor, action_space=env.action_spec, loss_function="smooth_l1",
                      double_dqn=cfg["double_dqn"], delay_value=True)
    loss_fn.make_value_estimator(gamma=cfg["gamma"])
    target_updater = SoftUpdate(loss_fn, tau=cfg["tau"])
    optim = torch.optim.Adam(loss_fn.parameters(), lr=cfg["lr"])

    log = {"algo": "dqn", "run_id": run_id, "cfg": cfg, "episode_returns": [], "episode_frames": [],
           "loss": [], "loss_frames": [], "eval": []}
    best_score, best_state, frames = -1e9, None, 0

    with Timer() as timer:
        for batch in collector:
            n = batch.numel()
            frames += n
            buffer.extend(batch.reshape(-1))
            done = batch["next", "done"].squeeze(-1)
            for r in batch["next", "episode_reward"][done].flatten().tolist():
                log["episode_returns"].append(r)
                log["episode_frames"].append(frames)

            if frames >= cfg["warmup_frames"]:
                last = 0.0
                for _ in range(cfg["updates_per_batch"]):
                    sample = buffer.sample()
                    loss = loss_fn(sample)["loss"]
                    optim.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), 10.0)
                    optim.step()
                    target_updater.step()
                    last = loss.item()
                log["loss"].append(last)
                log["loss_frames"].append(frames)
            egreedy.step(n)

            if frames % eval_every < n:
                ev = evaluate(qnet, SELECT_SEEDS)
                log["eval"].append({"frames": frames, "mean_return": ev["mean_return"]})
                if ev["mean_return"] > best_score:
                    best_score, best_state = ev["mean_return"], copy.deepcopy(qnet.state_dict())
                if verbose:
                    print(f"[dqn run {run_id}] frames={frames:>7} eps={egreedy.eps.item():.2f} "
                          f"eval={ev['mean_return']:8.1f} train_ep={log['episode_returns'][-1] if log['episode_returns'] else float('nan'):8.1f}")
    collector.shutdown()

    # final model = best checkpoint (selected on SELECT_SEEDS); reported on separate EVAL_SEEDS
    qnet.load_state_dict(best_state if best_state is not None else qnet.state_dict())
    final = evaluate(qnet)
    log["final"] = {k: v for k, v in final.items() if k != "returns"}
    log["convergence_episode"] = convergence_episode(log["episode_returns"])
    log["train_seconds"] = timer.elapsed
    save_log("dqn", run_id, log)
    save_checkpoint(model_path("dqn", f"run{run_id:02d}"), "dqn", cfg, qnet)
    if verbose:
        print(f"[dqn run {run_id}] DONE mean_return={final['mean_return']:.1f} treated={final['treated_frac']:.2f} "
              f"time={timer.elapsed:.0f}s")
    return log


def run_sweep(total_frames: int = TOTAL_FRAMES, only: list[int] | None = None) -> None:
    from training.configs import DQN_SWEEP
    from training.analysis import update_summary
    for i, c in enumerate(DQN_SWEEP):
        if only is not None and i not in only:
            continue
        train_dqn(c, run_id=i, total_frames=total_frames)
        update_summary("dqn")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--frames", type=int, default=TOTAL_FRAMES)
    args = ap.parse_args()
    if args.sweep:
        run_sweep(args.frames)
    else:
        train_dqn({}, run_id=0, total_frames=args.frames)