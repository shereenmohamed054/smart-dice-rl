"""Shared settings. Edit here only."""
# SB3 policy: MlpPolicy (64-64) on the one-hot encoded Discrete(N) observation (SB3 does the one-hot itself).
POLICY_KWARGS = dict(net_arch=[64, 64])

# DQN: SB3 defaults are tuned for Atari (buffer 1M, target_update 10k, lr 1e-4) -> small-problem values below.
DQN = dict(learning_rate=1e-3, buffer_size=50_000, learning_starts=1_000, batch_size=64, gamma=0.99,
           train_freq=4, gradient_steps=1, target_update_interval=500, exploration_fraction=0.3,
           exploration_final_eps=0.05)
# PPO: SB3 defaults except 8 parallel envs, n_steps=128 (rollout = 1024), ent_coef=0.01
PPO = dict(learning_rate=3e-4, n_steps=128, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95,
           clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5)
# A2C: SB3 defaults (RMSprop, n_steps=5, gae_lambda=1, ent_coef=0) with 8 parallel envs
A2C = dict(learning_rate=7e-4, n_steps=5, gamma=0.99, gae_lambda=1.0, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5)
N_ENVS = {"dqn": 1, "ppo": 8, "a2c": 8}
HP = {"dqn": DQN, "ppo": PPO, "a2c": A2C}

# identical budget (environment steps) for the three algorithms on each board; these are STARTING values
# and have not been tuned -- raise them if a method has not converged (and say so in the report).
STEPS = {30: 30_000, 50: 60_000, 100: 150_000}
EVAL_EVERY = {30: 500, 50: 1_000, 100: 2_000}
SEEDS_DEEP = [0, 1, 2]
SEEDS_TAB = [0, 1, 2, 3, 4]
TAB_EPISODES = {30: 5_000, 50: 5_000, 100: 10_000}
