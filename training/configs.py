"""Hyper-parameter sweeps: 10 meaningfully different runs per algorithm (same env, same frame budget).

Run 0 of every sweep is the reference setting; each other run changes one or two things so the
effect can be read from the table (learning rate, discount, exploration, replay, entropy, clipping...).
Unlisted keys fall back to the defaults in dqn_training.DEFAULT / pg_training.DEFAULTS.
"""

DQN_SWEEP = [
    dict(),                                                               # 0 reference
    dict(lr=1e-4),                                                        # 1 low learning rate
    dict(lr=3e-3),                                                        # 2 high learning rate
    dict(gamma=0.95),                                                     # 3 shorter horizon
    dict(gamma=0.999),                                                    # 4 very long horizon
    dict(buffer_size=5_000, batch_size=32),                               # 5 small replay + small batch
    dict(buffer_size=100_000, batch_size=256),                            # 6 large replay + large batch
    dict(eps_end=0.2, eps_anneal_frames=10_000),                          # 7 fast decay, high final epsilon
    dict(eps_end=0.01, eps_anneal_frames=50_000),                         # 8 slow decay, low final epsilon
    dict(double_dqn=True, tau=0.005, hidden=256),                         # 9 double DQN, slow target, wide net
]

REINFORCE_SWEEP = [
    dict(),                                                               # 0 reference
    dict(lr=1e-3),                                                        # 1 low learning rate
    dict(lr=1e-2),                                                        # 2 high learning rate
    dict(episodes_per_update=4),                                          # 3 small batch (noisy gradient)
    dict(episodes_per_update=16),                                         # 4 large batch
    dict(return_norm=False),                                              # 5 raw returns (no normalisation)
    dict(entropy_coeff=0.0),                                              # 6 no entropy bonus
    dict(entropy_coeff=0.05),                                             # 7 strong entropy bonus
    dict(gamma=0.95),                                                     # 8 shorter horizon
    dict(lr=1e-2, episodes_per_update=16, hidden=64),                     # 9 combined: fast + big batch + small net
]

PPO_SWEEP = [
    dict(),                                                               # 0 reference
    dict(lr=1e-4),                                                        # 1 low learning rate
    dict(lr=1e-3),                                                        # 2 high learning rate
    dict(clip_epsilon=0.1),                                               # 3 tight clipping
    dict(clip_epsilon=0.3),                                               # 4 loose clipping
    dict(entropy_coeff=0.0),                                              # 5 no entropy bonus
    dict(entropy_coeff=0.05),                                             # 6 strong entropy bonus
    dict(lmbda=0.8),                                                      # 7 low GAE lambda (more bias)
    dict(epochs=3, minibatch=256),                                        # 8 fewer epochs, larger minibatch
    dict(frames_per_batch=2400, epochs=10, minibatch=128),                # 9 bigger rollout, more epochs
]

A2C_SWEEP = [
    dict(),                                                               # 0 reference
    dict(lr=3e-3),                                                        # 1 high learning rate
    dict(lr=3e-4),                                                        # 2 low learning rate
    dict(frames_per_batch=600, lr=3e-3),                                  # 3 larger rollout
    dict(frames_per_batch=1200, lr=3e-3),                                 # 4 very large rollout
    dict(frames_per_batch=120, lr=1e-3),                                  # 5 short rollout (noisy)
    dict(lmbda=1.0, lr=3e-3),                                             # 6 Monte-Carlo advantage
    dict(lmbda=0.8, lr=3e-3),                                             # 7 biased, low-variance advantage
    dict(entropy_coeff=0.05, lr=3e-3),                                    # 8 strong entropy bonus
    dict(critic_coeff=1.0, gamma=0.95, lr=3e-3),                          # 9 stronger critic, shorter horizon
]

SWEEPS = {"reinforce": REINFORCE_SWEEP, "ppo": PPO_SWEEP, "a2c": A2C_SWEEP}