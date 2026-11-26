"""Summary tables, best-model selection and the figures required by the report.

    uv run python main.py analyze
Outputs: logs/<algo>_summary.csv, logs/tables.md, assets/*.png, logs/generalization.csv
"""
from __future__ import annotations

import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.custom_env import CancerPathwayEnv
from training.common import (GENERALIZATION_SEEDS, LOG_DIR, MODEL_DIR, ROOT, evaluate, load_checkpoint,
                             model_path)

ASSETS = ROOT / "assets"
ALGOS = ["dqn", "reinforce", "ppo", "a2c"]
LABEL = {"dqn": "DQN", "reinforce": "REINFORCE", "ppo": "PPO", "a2c": "A2C"}
COLOR = {"dqn": "#2563eb", "reinforce": "#dc2626", "ppo": "#16a34a", "a2c": "#d97706"}

COLUMNS = {
    "dqn": [("Learning Rate", "lr"), ("Gamma", "gamma"), ("Replay Buffer Size", "buffer_size"),
            ("Batch Size", "batch_size"),
            ("Exploration Strategy", lambda c: f"eps {c['eps_start']}->{c['eps_end']} over {c['eps_anneal_frames'] // 1000}k"),
            ("Target tau / Double", lambda c: f"{c['tau']} / {'yes' if c['double_dqn'] else 'no'}")],
    "reinforce": [("Learning Rate", "lr"), ("Gamma", "gamma"), ("Episodes / Update", "episodes_per_update"),
                  ("Entropy Coeff", "entropy_coeff"), ("Return Norm.", lambda c: "yes" if c["return_norm"] else "no"),
                  ("Hidden", "hidden")],
    "ppo": [("Learning Rate", "lr"), ("Gamma", "gamma"), ("GAE Lambda", "lmbda"), ("Clip Epsilon", "clip_epsilon"),
            ("Entropy Coeff", "entropy_coeff"), ("Epochs", "epochs"), ("Minibatch", "minibatch"),
            ("Rollout Frames", "frames_per_batch")],
    "a2c": [("Learning Rate", "lr"), ("Gamma", "gamma"), ("GAE Lambda", "lmbda"), ("Entropy Coeff", "entropy_coeff"),
            ("Critic Coeff", "critic_coeff"), ("Rollout Frames", "frames_per_batch")],
}


def load_runs(algo: str) -> list[dict]:
    d = LOG_DIR / algo
    runs = [json.load(open(p)) for p in sorted(d.glob("run_*.json"))] if d.exists() else []
    return [r for r in runs if r["run_id"] < 90]      # ids >= 90 are smoke tests


def summary_df(algo: str) -> pd.DataFrame:
    rows = []
    for r in load_runs(algo):
        c = r["cfg"]
        row = {"Run": r["run_id"] + 1}
        for head, key in COLUMNS[algo]:
            row[head] = key(c) if callable(key) else c[key]
        row["Mean Reward"] = round(r["final"]["mean_return"], 1)
        row["Std"] = round(r["final"]["std_return"], 1)
        row["Treated %"] = round(100 * r["final"]["treated_frac"])
        row["Episodes to Converge"] = r["convergence_episode"] if r["convergence_episode"] is not None else "n/a"
        rows.append(row)
    return pd.DataFrame(rows)


def update_summary(algo: str) -> None:
    df = summary_df(algo)
    if len(df):
        df.to_csv(LOG_DIR / f"{algo}_summary.csv", index=False)


def best_run(algo: str) -> dict | None:
    runs = load_runs(algo)
    return max(runs, key=lambda r: r["final"]["mean_return"]) if runs else None


def select_best(algo: str):
    r = best_run(algo)
    if r is None:
        return None
    src = model_path(algo, f"run{r['run_id']:02d}")
    shutil.copy(src, model_path(algo, "best"))
    return r["run_id"]


def best_overall() -> tuple[str, str] | None:
    """(algo, checkpoint path) of the best model across the four algorithms."""
    scored = [(best_run(a)["final"]["mean_return"], a) for a in ALGOS if best_run(a)]
    if not scored:
        return None
    _, algo = max(scored)
    return algo, str(model_path(algo, "best"))


def smooth(x, w=30):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


# ---- baselines (for context in the generalization test) ----------------------------------
def _rollout(policy, seeds):
    env = CancerPathwayEnv()
    rets, treated = [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done, total, info = False, 0.0, {}
        while not done:
            obs, r, te, tr, info = env.step(policy(env))
            total += r
            done = te or tr
        rets.append(total)
        treated.append(info["n_treated"] / info["n_patients"])
    return {"mean_return": float(np.mean(rets)), "std_return": float(np.std(rets)),
            "treated_frac": float(np.mean(treated)), "returns": rets}


def baselines(seeds):
    rng = np.random.default_rng(0)

    def downstream(env):                       # serve the furthest-along patient first
        for a in (6, 5, 4, 3, 2, 1):
            if env._candidate(a) is not None:
                return a
        return 0
    return {"Random": _rollout(lambda e: int(rng.integers(0, 7)), seeds),
            "Rule: latest stage first": _rollout(downstream, seeds)}


# ---- figures ------------------------------------------------------------------------------
def fig_cumulative_rewards(best):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=False)
    for ax, a in zip(axes.flat, ALGOS):
        if a not in best:
            ax.set_visible(False)
            continue
        r = best[a]["episode_returns"]
        ax.plot(r, color=COLOR[a], alpha=0.25, lw=0.8, label="episode")
        sm = smooth(r)
        ax.plot(np.arange(len(sm)) + 30, sm, color=COLOR[a], lw=2, label="moving avg (30)")
        ax.set_title(f"{LABEL[a]} (best run {best[a]['run_id'] + 1})")
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Cumulative reward per episode")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Cumulative reward over training episodes: best model of each method")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_cumulative_rewards.png", dpi=150)
    plt.close(fig)


def fig_stability(best):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    if "dqn" in best:
        ax = axes[0]
        ax.plot(best["dqn"]["loss_frames"], best["dqn"]["loss"], color=COLOR["dqn"], alpha=0.35, lw=0.8)
        sm = smooth(best["dqn"]["loss"], 10)
        ax.plot(best["dqn"]["loss_frames"][9:9 + len(sm)], sm, color=COLOR["dqn"], lw=2)
        ax.set_yscale("log")
        ax.set_title("DQN: TD loss (objective)")
        ax.set_ylabel("smooth-L1 loss (log scale)")
    for ax, a in zip(axes[1:], ["reinforce", "ppo", "a2c"]):
        if a in best:
            ax.plot(best[a]["entropy_frames"], best[a]["entropy"], color=COLOR[a], lw=2)
            ax.axhline(np.log(7), color="gray", ls="--", lw=1, label="max entropy ln 7")
            ax.legend(fontsize=8)
        ax.set_title(f"{LABEL[a]}: policy entropy")
        ax.set_ylabel("entropy (nats)")
    for ax in axes:
        ax.set_xlabel("Environment steps")
        ax.grid(alpha=0.3)
    fig.suptitle("Training stability: DQN objective curve and policy entropy of the policy-gradient methods")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_stability.png", dpi=150)
    plt.close(fig)


def fig_convergence(best):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for a in ALGOS:
        if a not in best:
            continue
        r = best[a]["episode_returns"]
        sm = smooth(r)
        ax.plot(np.arange(len(sm)) + 30, sm, color=COLOR[a], lw=2, label=LABEL[a])
        ce = best[a]["convergence_episode"]
        if ce is not None:
            ax.axvline(ce, color=COLOR[a], ls=":", lw=1.5)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Moving-average return (30 episodes)")
    ax.set_title("Convergence of the best models (dotted = convergence episode)")
    ax.grid(alpha=0.3)
    ax.legend()
    ax = axes[1]
    labels, vals, cols = [], [], []
    for a in ALGOS:
        runs = load_runs(a)
        conv = [r["convergence_episode"] for r in runs if r["convergence_episode"] is not None]
        if conv:
            labels.append(LABEL[a]); vals.append(float(np.median(conv))); cols.append(COLOR[a])
    ax.bar(labels, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom")
    ax.set_ylabel("Median episodes to converge (all runs)")
    ax.set_title("Episodes to reach 90% of final performance")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_convergence.png", dpi=150)
    plt.close(fig)


def generalization(save=True):
    seeds = GENERALIZATION_SEEDS
    results = {}
    for a in ALGOS:
        p = model_path(a, "best")
        if p.exists():
            _, _, net = load_checkpoint(p)
            results[LABEL[a]] = evaluate(net, seeds)
    results.update(baselines(seeds))
    rows = [{"Policy": k, "Mean Return": round(v["mean_return"], 1), "Std": round(v["std_return"], 1),
             "Treated %": round(100 * v["treated_frac"]),
             "Mean Wait (steps)": round(v.get("mean_wait", float("nan")), 1) if "mean_wait" in v else "-",
             "Worsened %": round(100 * v["worsened_frac"]) if "worsened_frac" in v else "-"}
            for k, v in results.items()]
    df = pd.DataFrame(rows)
    if save:
        df.to_csv(LOG_DIR / "generalization.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        names = list(results)
        cols = [COLOR.get(next((a for a in ALGOS if LABEL[a] == n), ""), "#6b7280") for n in names]
        axes[0].bar(names, [results[n]["mean_return"] for n in names],
                    yerr=[results[n]["std_return"] for n in names], color=cols, capsize=4)
        axes[0].set_ylabel("Mean return on 50 unseen start states")
        axes[0].set_title("Generalization: mean return (+/- std)")
        axes[0].tick_params(axis="x", rotation=25)
        axes[1].boxplot([results[n]["returns"] for n in names], tick_labels=names)
        axes[1].set_ylabel("Return per episode")
        axes[1].set_title("Spread across unseen start states")
        axes[1].tick_params(axis="x", rotation=25)
        for ax in axes:
            ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(ASSETS / "fig_generalization.png", dpi=150)
        plt.close(fig)
    return df


def write_tables():
    with open(LOG_DIR / "tables.md", "w") as f:
        for a in ALGOS:
            df = summary_df(a)
            if len(df):
                f.write(f"### {LABEL[a]}\n\n{df.to_markdown(index=False)}\n\n")


def run_all():
    ASSETS.mkdir(exist_ok=True)
    best = {}
    for a in ALGOS:
        update_summary(a)
        if select_best(a) is not None:
            best[a] = best_run(a)
    if not best:
        print("No runs found in logs/. Train first: uv run python main.py train --algo all --sweep")
        return
    write_tables()
    fig_cumulative_rewards(best)
    fig_stability(best)
    fig_convergence(best)
    df = generalization()
    print("\nBest run per algorithm:")
    for a, r in best.items():
        print(f"  {LABEL[a]:10s} run {r['run_id'] + 1:2d}  mean_return={r['final']['mean_return']:7.1f} "
              f"treated={100 * r['final']['treated_frac']:.0f}%  converge_ep={r['convergence_episode']}")
    print("\nGeneralization on 50 unseen start states:\n", df.to_string(index=False))
    print(f"\nFigures saved in {ASSETS}, tables in {LOG_DIR / 'tables.md'}")