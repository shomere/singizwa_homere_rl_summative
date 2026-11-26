"""Policy-gradient methods on the cancer care pathway environment, implemented with TorchRL:
REINFORCE (Monte-Carlo), PPO (clipped surrogate + GAE) and A2C (advantage actor-critic).

    uv run python -m training.pg_training --algo ppo            # one default run
    uv run python -m training.pg_training --algo ppo --sweep    # 10 hyper-parameter runs
"""
from __future__ import annotations

import argparse
import copy

import torch
from tensordict.nn import TensorDictModule
from torch.distributions import Categorical
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.data.replay_buffers import SamplerWithoutReplacement
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, ValueOperator
from torchrl.objectives import A2CLoss, ClipPPOLoss
from torchrl.objectives.value import GAE

from training import common
from training.common import (SELECT_SEEDS, TOTAL_FRAMES, SyncCollector, Timer, convergence_episode, evaluate,
                             make_env, make_mlp, model_path, save_checkpoint, save_log, set_seed)

DEFAULTS = {
    "reinforce": dict(lr=3e-3, gamma=0.99, episodes_per_update=8, entropy_coeff=0.01, return_norm=True,
                      hidden=128, depth=2, act="tanh", seed=0),
    "ppo": dict(lr=3e-4, gamma=0.99, lmbda=0.95, clip_epsilon=0.2, entropy_coeff=0.01, critic_coeff=1.0,
                frames_per_batch=1200, epochs=6, minibatch=128, hidden=128, depth=2, act="tanh", seed=0),
    "a2c": dict(lr=1e-3, gamma=0.99, lmbda=0.95, entropy_coeff=0.01, critic_coeff=0.5,
                frames_per_batch=240, hidden=128, depth=2, act="tanh", seed=0),
}


def _new_log(algo, run_id, cfg):
    return {"algo": algo, "run_id": run_id, "cfg": cfg, "episode_returns": [], "episode_frames": [],
            "entropy": [], "entropy_frames": [], "loss": [], "eval": []}


def _periodic_eval(log, net, frames, state):
    ev = evaluate(net, SELECT_SEEDS)
    log["eval"].append({"frames": frames, "mean_return": ev["mean_return"]})
    if ev["mean_return"] > state["best"]:
        state["best"], state["state"] = ev["mean_return"], copy.deepcopy(net.state_dict())
    return ev["mean_return"]


def _finish(log, algo, cfg, run_id, net, state, timer, verbose):
    if state["state"] is not None:
        net.load_state_dict(state["state"])
    final = evaluate(net)
    log["final"] = {k: v for k, v in final.items() if k != "returns"}
    log["convergence_episode"] = convergence_episode(log["episode_returns"])
    log["train_seconds"] = timer.elapsed
    save_log(algo, run_id, log)
    save_checkpoint(model_path(algo, f"run{run_id:02d}"), algo, cfg, net)
    if verbose:
        print(f"[{algo} run {run_id}] DONE mean_return={final['mean_return']:.1f} "
              f"treated={final['treated_frac']:.2f} time={timer.elapsed:.0f}s")
    return log


def _build_actor_critic(env, cfg):
    policy_net = make_mlp(common.N_ACTIONS, cfg["hidden"], cfg["depth"], cfg["act"])
    value_net = make_mlp(1, cfg["hidden"], cfg["depth"], cfg["act"])
    actor = ProbabilisticActor(
        TensorDictModule(policy_net, in_keys=["observation"], out_keys=["logits"]),
        spec=env.action_spec, in_keys=["logits"], distribution_class=Categorical, return_log_prob=True)
    critic = ValueOperator(value_net, in_keys=["observation"])
    return policy_net, actor, critic


# =============================================================================================
# REINFORCE
# =============================================================================================
def train_reinforce(cfg: dict, run_id: int = 0, total_frames: int = TOTAL_FRAMES, eval_every: int = 5_000,
                    verbose: bool = True) -> dict:
    cfg = {**DEFAULTS["reinforce"], **cfg}
    set_seed(cfg["seed"])
    env = make_env(cfg["seed"])
    policy_net, actor, _ = _build_actor_critic(env, cfg)
    optim = torch.optim.Adam(policy_net.parameters(), lr=cfg["lr"])
    log, state = _new_log("reinforce", run_id, cfg), {"best": -1e9, "state": None}
    frames, next_eval = 0, eval_every

    with Timer() as timer:
        while frames < total_frames:
            obs_l, act_l, ret_l = [], [], []
            for _ in range(cfg["episodes_per_update"]):
                with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
                    td = env.rollout(max_steps=env.base_env.max_steps + 5, policy=actor, break_when_any_done=True)
                rew = td["next", "reward"].squeeze(-1)
                G, out = 0.0, torch.zeros_like(rew)
                for t in reversed(range(len(rew))):          # discounted reward-to-go
                    G = rew[t].item() + cfg["gamma"] * G
                    out[t] = G
                obs_l.append(td["observation"]); act_l.append(td["action"]); ret_l.append(out)
                frames += len(rew)
                log["episode_returns"].append(rew.sum().item())
                log["episode_frames"].append(frames)
            obs, act, ret = torch.cat(obs_l), torch.cat(act_l), torch.cat(ret_l)
            if cfg["return_norm"]:
                ret = (ret - ret.mean()) / (ret.std() + 1e-8)
            dist = Categorical(logits=policy_net(obs))
            entropy = dist.entropy().mean()
            loss = -(dist.log_prob(act) * ret).mean() - cfg["entropy_coeff"] * entropy
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
            optim.step()
            log["entropy"].append(entropy.item()); log["entropy_frames"].append(frames)
            log["loss"].append(loss.item())
            if frames >= next_eval:
                next_eval += eval_every
                score = _periodic_eval(log, policy_net, frames, state)
                if verbose:
                    print(f"[reinforce run {run_id}] frames={frames:>7} entropy={entropy.item():.2f} eval={score:8.1f}")
    return _finish(log, "reinforce", cfg, run_id, policy_net, state, timer, verbose)


# =============================================================================================
# PPO and A2C (actor-critic with GAE)
# =============================================================================================
def train_actor_critic(algo: str, cfg: dict, run_id: int = 0, total_frames: int = TOTAL_FRAMES,
                       eval_every: int = 5_000, verbose: bool = True) -> dict:
    cfg = {**DEFAULTS[algo], **cfg}
    set_seed(cfg["seed"])
    env = make_env(cfg["seed"])
    policy_net, actor, critic = _build_actor_critic(env, cfg)
    advantage = GAE(gamma=cfg["gamma"], lmbda=cfg["lmbda"], value_network=critic)
    if algo == "ppo":
        loss_fn = ClipPPOLoss(actor, critic, clip_epsilon=cfg["clip_epsilon"], entropy_coeff=cfg["entropy_coeff"],
                              critic_coeff=cfg["critic_coeff"], loss_critic_type="smooth_l1",
                              normalize_advantage=True)
    else:
        loss_fn = A2CLoss(actor, critic, entropy_coeff=cfg["entropy_coeff"], critic_coeff=cfg["critic_coeff"],
                          loss_critic_type="smooth_l1")
    optim = torch.optim.Adam(loss_fn.parameters(), lr=cfg["lr"])
    collector = SyncCollector(env, actor, frames_per_batch=cfg["frames_per_batch"], total_frames=total_frames)
    if algo == "ppo":
        buffer = ReplayBuffer(storage=LazyTensorStorage(cfg["frames_per_batch"]), sampler=SamplerWithoutReplacement(),
                              batch_size=cfg["minibatch"])
    log, state = _new_log(algo, run_id, cfg), {"best": -1e9, "state": None}
    frames = 0

    with Timer() as timer:
        for batch in collector:
            n = batch.numel()
            frames += n
            done = batch["next", "done"].squeeze(-1)
            for r in batch["next", "episode_reward"][done].flatten().tolist():
                log["episode_returns"].append(r)
                log["episode_frames"].append(frames)

            ent_vals = []
            if algo == "ppo":
                for _ in range(cfg["epochs"]):
                    with torch.no_grad():
                        advantage(batch)
                    buffer.extend(batch.reshape(-1))
                    for _ in range(max(1, cfg["frames_per_batch"] // cfg["minibatch"])):
                        sub = buffer.sample()
                        lv = loss_fn(sub)
                        loss = lv["loss_objective"] + lv["loss_critic"] + lv["loss_entropy"]
                        optim.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), 1.0)
                        optim.step()
                        ent_vals.append(lv["entropy"].mean().item())
                    buffer.empty()
            else:
                with torch.no_grad():
                    advantage(batch)
                lv = loss_fn(batch.reshape(-1))
                loss = lv["loss_objective"] + lv["loss_critic"] + lv["loss_entropy"]
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), 1.0)
                optim.step()
                ent_vals.append(lv["entropy"].mean().item())
            log["entropy"].append(sum(ent_vals) / len(ent_vals)); log["entropy_frames"].append(frames)
            log["loss"].append(loss.item())

            if frames % eval_every < n:
                score = _periodic_eval(log, policy_net, frames, state)
                if verbose:
                    print(f"[{algo} run {run_id}] frames={frames:>7} entropy={log['entropy'][-1]:.2f} eval={score:8.1f}")
    collector.shutdown()
    return _finish(log, algo, cfg, run_id, policy_net, state, timer, verbose)


def train_ppo(cfg, run_id=0, total_frames=TOTAL_FRAMES, **kw):
    return train_actor_critic("ppo", cfg, run_id, total_frames, **kw)


def train_a2c(cfg, run_id=0, total_frames=TOTAL_FRAMES, **kw):
    return train_actor_critic("a2c", cfg, run_id, total_frames, **kw)


TRAINERS = {"reinforce": train_reinforce, "ppo": train_ppo, "a2c": train_a2c}


def run_sweep(algo: str, total_frames: int = TOTAL_FRAMES, only: list[int] | None = None) -> None:
    from training.analysis import update_summary
    from training.configs import SWEEPS
    for i, c in enumerate(SWEEPS[algo]):
        if only is not None and i not in only:
            continue
        TRAINERS[algo](c, run_id=i, total_frames=total_frames)
        update_summary(algo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=list(TRAINERS), required=True)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--frames", type=int, default=TOTAL_FRAMES)
    args = ap.parse_args()
    if args.sweep:
        run_sweep(args.algo, args.frames)
    else:
        TRAINERS[args.algo]({}, run_id=0, total_frames=args.frames)