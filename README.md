# Cancer Care Pathway Coordinator: Mission-Based Reinforcement Learning

**Mission:** use AI and software to reduce delays in starting treatment for non-communicable diseases
(here: suspected cancer) in Rwanda and beyond.

A care-coordinator agent decides, at every step, which stage of a hospital diagnostic pathway to serve next.
Patients wait in queues (registration → triage → consultation → imaging/biopsy → results review → optional CT →
referral → treatment). Capacity is limited, urgent patients cost more to delay, and waiting too long makes a patient's
condition worsen. Four algorithms, **DQN, REINFORCE, PPO and A2C** (all implemented with **TorchRL**), are trained and
compared on the same custom Gymnasium environment.

- Video demo: https://youtube.com/live/8HcRkhoWP0k?feature=share
- Report: submitted on Canvas (PDF/Word)

## Quick start (uv only)

```bash
git clone https://github.com/<your-username>/singizwa_rl_summative.git
cd singizwa_rl_summative
uv sync                 # installs all dependencies
uv run main.py          # GUI demo of the best trained agent (3 episodes)
uv run pytest           # reward and environment tests
```

Trained models are included in `models/`, so the demo works immediately after cloning.

## Watch the agent (GUI + terminal output)

```bash
uv run play.py                                  # best model overall (DQN run 1)
uv run play.py --algo ppo --episodes 3 --fps 4  # choose an algorithm, slow it down
uv run play.py --no-gui                         # terminal log only
```

The window shows pathway stages as columns and patients as dots (green routine, orange urgent, red critical; the number
is the steps waited), plus resource slots, step, return and the last action. The terminal prints each decision.

## Re-train and re-analyze

```bash
uv run main.py train --algo ppo                         # one default run
uv run main.py train --algo all --sweep                 # 10 runs x 4 algorithms (80,000 steps each)
uv run main.py train --algo dqn --sweep --only 0 1 2    # only some runs of a sweep
uv run main.py analyze                                  # tables, best models, report figures, generalization
uv run main.py snapshot                                 # environment pictures -> assets/
```

Outputs: `logs/<algo>/run_XX.json` (curves for every run), `logs/<algo>_summary.csv` and `logs/tables.md`
(hyperparameter tables), `models/<dqn|pg>/<algo>_best.pt`, `assets/fig_*.png`, `logs/generalization.csv`.

## Project structure

```
main.py                 entry point (demo/train / analyze / snapshot)
play.py                 run a trained agent with GUI and terminal log
pyproject.toml, uv.lock dependencies (managed with uv)
environment/            custom_env.py (Gymnasium env), reward.py, rendering.py (pygame)
training/               dqn_training.py, pg_training.py (REINFORCE, PPO, A2C), configs.py (10-run sweeps),
                        analysis.py (tables, plots, generalization), common.py
models/                 saved checkpoints (dqn/, pg/); *_best.pt = best run of each algorithm
logs/                   training curves, summary tables
assets/                 environment pictures and report figures
tests/                  unit tests
```

## Environment summary

- **Actions (Discrete 7):** wait, triage, consult, order imaging/biopsy, review results, order CT, refer. Inside each action the most urgent eligible patient is served.
- **Observation (32 floats in [0, 1]):** patients per stage, critical patients per stage, longest wait per stage, free imaging / CT / referral slots, time elapsed, fraction treated.
- **Reward:** `-0.1 × urgency` per waiting patient per step; `-5` when a patient worsens; `+10` when treatment starts (`+5` if within 60 steps); `+1` for a valid step forward; `-1` for an invalid action; `-0.5` for waiting while a useful action exists. Delay weighs most, by design.
- **Start state:** 8-12 patients at random stages, urgency and waiting times. **Terminal:** all patients treated, or 120 steps.

## Results (80,000 environment steps per run, 10 runs per algorithm)

| Method | Best run | Mean reward (20 unseen episodes) | Generalization (50 unseen start states) |
|---|---|---|---|
| DQN | 1 | 155.7 | 150.8 ± 17.0 |
| PPO | 3 | 154.0 | 149.2 ± 16.9 |
| A2C | 10 | 150.5 | 146.0 ± 16.4 |
| REINFORCE | 9 | 148.5 | 145.3 ± 17.3 |
| Hand-written rule (serve furthest-along patient first) | – | – | 149.7 ± 16.6 |
| Random | – | – | −82.4 ± 73.2 |

All four methods treat 100% of patients on unseen start states. Final performance is statistically close; the methods
differ mainly in learning speed and robustness (DQN and PPO were the most robust across hyperparameters). The agents
matched, but did not beat, the simple hand-written rule.

## Honest limitations

This is a **simulation**. Capacities, turnaround times, the 35% inconclusive-imaging rate and the worsening thresholds
are assumptions, not clinical data. Each configuration was run with one seed, so small differences between methods may
be noise. The results compare RL methods on a simulated task and are not clinical findings.
