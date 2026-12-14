# Smart Dice Board Game - Reinforcement Learning Project Report

## 1. Introduction
An agent plays a snakes-and-ladders board (squares 1..N, start 1, goal N) and **chooses the dice value 1-6 each turn**. We study how Q-Learning, SARSA (tabular, implemented from scratch) and three deep RL algorithms from stable-baselines3 - DQN, PPO and A2C - learn to reach the goal quickly, and compare them with the optimal policy found by BFS (used only for scoring; the agent is never given the shortest path). Boards: N=30 (3 snakes, 3 ladders), N=50 (5, 5), N=100 (8, 8), random layouts with fixed seeds (`env.canonical_board`), jump lengths between max(3,N/10) and N/5 (ladders) / N/3 (snakes), and a validity check (goal reachable from every square, no positive-reward cycle).

## 2. MDP formulation
- **S** = {1..N} (observation = square-1 as `Discrete(N)`); terminal state = N.
- **A** = {1..6}: the dice value the agent wants to roll (`Discrete(6)`).
- **P** (deterministic): target = s+a; target > N -> invalid; else apply snake/ladder immediately; target = N -> goal.
- **R**: goal +100, ladder +20, normal -1, snake -20, invalid move -10.
- **gamma** = 0.99 for all learners. The episode ends at the goal or after 3N turns (time-limit truncation; we bootstrap through truncation, not through the goal).
- **Invalid-move rule (one rule, applied everywhere):** if s+a > N the move is *rejected*: the agent stays on the same square, receives -10, and the turn is still used (counts as a move).
- Environment: `env.py` (`SnakesLaddersEnv`, Gymnasium API; one `step_pos` function is the single source of truth for the dynamics, also used to build the transition tables for tabular learners and BFS).

## 3. Why DQN, PPO and A2C?
They are three different families that all support a discrete action space, so the comparison is fair and shows real trade-offs:

- **DQN (value-based, off-policy).** Learns Q(s,a) with a neural net, an experience-replay buffer and a periodically-copied target network. Update: minimise Huber(Q(s,a) - [r + gamma max_a' Q_target(s',a')]).
- **PPO (on-policy policy gradient, clipped).** Collects a rollout, estimates advantages with GAE and takes several epochs of minibatch updates while clipping the probability ratio so the policy cannot move too far. Loss: -E[min(r_t A_t, clip(r_t,1-eps,1+eps) A_t)] + c_v (V-R)^2 - c_e H.
- **A2C (synchronous advantage actor-critic).** The basic actor-critic: one gradient step per short n-step rollout from parallel environments, no replay and no clipping. Loss: -log pi(a|s) A + c_v (V-R)^2 - c_e H.

Tabular **Q-Learning** (off-policy: target uses max) and **SARSA** (on-policy: target uses the next action actually taken) are implemented from scratch in `tabular.py` (epsilon-greedy, exponentially decaying epsilon 1.0 -> 0.05); they are needed for the required Q-Learning-vs-SARSA plot and are the baseline for Challenge 5.

## 4. Hyper-parameters and experiment setup

| Algorithm | Settings |
|---|---|
| Q-Learning / SARSA | alpha 0.1, gamma 0.99, eps 1.0->0.05 (exp. decay, reaches 0.05 after 60% of episodes), episodes {30: 5000, 50: 5000, 100: 10000}, seeds [0, 1, 2, 3, 4] |
| DQN (SB3 MlpPolicy 64-64, n_envs=1) | {'learning_rate': 0.001, 'buffer_size': 50000, 'learning_starts': 1000, 'batch_size': 64, 'gamma': 0.99, 'train_freq': 4, 'gradient_steps': 1, 'target_update_interval': 500, 'exploration_fraction': 0.3, 'exploration_final_eps': 0.05} |
| PPO (SB3 MlpPolicy 64-64, n_envs=8) | {'learning_rate': 0.0003, 'n_steps': 128, 'batch_size': 64, 'n_epochs': 10, 'gamma': 0.99, 'gae_lambda': 0.95, 'clip_range': 0.2, 'ent_coef': 0.01, 'vf_coef': 0.5, 'max_grad_norm': 0.5} |
| A2C (SB3 MlpPolicy 64-64, n_envs=8) | {'learning_rate': 0.0007, 'n_steps': 5, 'gamma': 0.99, 'gae_lambda': 1.0, 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 0.5} |

Same budget for the three SB3 algorithms per board: environment steps {30: 30000, 50: 60000, 100: 150000}, seeds [0, 1, 2]. Budgets are starting values that were not tuned.

**Metrics.** *Greedy evaluation* = the deterministic policy played from square 1 (the dynamics are deterministic, so one game is exact; variance comes from seeds). *Stochastic evaluation* = 100 separate games with the training behaviour policy (eps=0.05 for value-based, sampling for PPO/A2C). **Convergence criterion:** the first evaluation checkpoint from which the greedy policy reaches the goal in <= 1.10 x (BFS-optimal moves) at that and every later checkpoint (checked every 1% of training for tabular). Episodes are counted as training episodes completed at that checkpoint. A run that never satisfies it is reported as not converged.

Boards and BFS optimum:

| N | snakes | ladders | bfs_min_moves | max_return | bfs_path |
|---|---|---|---|---|---|
| 30 | 3 | 3 | 4 | 118 | 1 6 12 24 30 |
| 50 | 5 | 5 | 6 | 159 | 1 2 18 20 34 44 50 |
| 100 | 8 | 8 | 10 | 154 | 1 19 25 31 52 56 62 68 73 95 100 |

(`max_return` is the best undiscounted return; it can be reached by a path with one more move than BFS because a ladder is worth +21 relative to a normal move.)

## 5. Results
### 5.1 Tabular Q-Learning vs SARSA

| N | algorithm | avg moves (greedy) | BFS moves | success % (greedy, seeds solving) | avg return (greedy) | avg return (100 eps-greedy games) | success % (100 games) | episodes to convergence |
|---|---|---|---|---|---|---|---|---|
| 30 | qlearning | 4.4 ± 0.5 | 4 | 100 ± 0 | 117.6 ± 0.5 | 116.7 ± 0.5 | 100.0 ± 0.0 | 600 ± 464 (3/5 seeds) |
| 30 | sarsa | 4.4 ± 0.5 | 4 | 100 ± 0 | 117.6 ± 0.5 | 116.9 ± 0.5 | 100.0 ± 0.0 | 2883 ± 1813 (3/5 seeds) |
| 50 | qlearning | 6.0 ± 0.0 | 6 | 100 ± 0 | 158.0 ± 0.0 | 156.9 ± 0.4 | 100.0 ± 0.0 | 120 ± 117 (5/5 seeds) |
| 50 | sarsa | 6.0 ± 0.0 | 6 | 100 ± 0 | 158.0 ± 0.0 | 157.6 ± 0.3 | 100.0 ± 0.0 | 1610 ± 1913 (5/5 seeds) |
| 100 | qlearning | 10.0 ± 0.0 | 10 | 100 ± 0 | 154.0 ± 0.0 | 152.7 ± 0.2 | 100.0 ± 0.0 | 1660 ± 233 (5/5 seeds) |
| 100 | sarsa | 13.0 ± 0.0 | 10 | 100 ± 0 | 151.0 ± 0.0 | 150.2 ± 0.3 | 100.0 ± 0.0 | not reached (0/5) |

Plots: `results/plots/tabular_training_N*.png` (reward, moves, success vs episodes), `results/plots/qlearning_vs_sarsa.png`.

### 5.2 DQN vs PPO vs A2C (stable-baselines3)

| board | algorithm | avg moves (greedy) | success % (greedy, seeds solving) | avg return (greedy) | success % (100 games) | avg moves (100 games) | steps to convergence | episodes to convergence |
|---|---|---|---|---|---|---|---|---|
| N100 | A2C | 12.0 ± 0.0 | 100 ± 0 | 152.0 ± 0.0 | 100.0 ± 0.0 | 12.0 ± 0.0 | not reached (0/3) | not reached (0/3) |
| N100 | DQN | 10.0 ± 0.0 | 100 ± 0 | 154.0 ± 0.0 | 100.0 ± 0.0 | 10.4 ± 0.0 | 30667 ± 2494 (3/3 seeds) | 875 ± 48 (3/3 seeds) |
| N100 | PPO | 10.0 ± 0.0 | 100 ± 0 | 154.0 ± 0.0 | 100.0 ± 0.0 | 10.1 ± 0.0 | 69333 ± 31595 (3/3 seeds) | 4672 ± 2544 (3/3 seeds) |
| N30 | A2C | 4.0 ± 0.0 | 100 ± 0 | 118.0 ± 0.0 | 100.0 ± 0.0 | 4.1 ± 0.0 | 11835 ± 2015 (3/3 seeds) | 1400 ± 287 (3/3 seeds) |
| N30 | DQN | 4.0 ± 0.0 | 100 ± 0 | 118.0 ± 0.0 | 100.0 ± 0.0 | 4.2 ± 0.1 | 11333 ± 1546 (3/3 seeds) | 1445 ± 249 (3/3 seeds) |
| N30 | PPO | 4.0 ± 0.0 | 100 ± 0 | 118.0 ± 0.0 | 100.0 ± 0.0 | 4.2 ± 0.1 | 13171 ± 2055 (3/3 seeds) | 1428 ± 333 (3/3 seeds) |
| N50 | A2C | 6.0 ± 0.0 | 100 ± 0 | 158.0 ± 0.0 | 100.0 ± 0.0 | 6.0 ± 0.0 | 8000 ± 5715 (3/3 seeds) | 628 ± 551 (3/3 seeds) |
| N50 | DQN | 6.7 ± 0.5 | 100 ± 0 | 158.7 ± 0.5 | 100.0 ± 0.0 | 6.8 ± 0.4 | 39000 ± 0 (1/3 seeds) | 4900 ± 0 (1/3 seeds) |
| N50 | PPO | 6.0 ± 0.0 | 100 ± 0 | 158.0 ± 0.0 | 100.0 ± 0.0 | 6.0 ± 0.0 | 9333 ± 471 (3/3 seeds) | 587 ± 55 (3/3 seeds) |

Plots: `dqn_ppo_a2c_N*.png`, `learned_vs_bfs.png`, `challenge5_dqn_vs_tabular.png`.

### 5.3 Challenges and graduate extension

**Challenge 1 - random dice (done).** The dice outcome is now part of the environment, not an action: the agent has *no decisions* (`dice_mode='random'`, `Discrete(1)`), so the process is a Markov reward process and RL reduces to policy evaluation (TD(0)). Objective stated for the BFS comparison: **expected number of rolls to finish** (minimum rolls is unattainable without control), and P(win within 3N rolls). Exact values from the absorbing Markov chain vs TD(0) error:

| board | seed | episodes | exact_expected_rolls | exact_p_win_within_3N | exact_return_trunc | bfs_min_moves |
|---|---|---|---|---|---|---|
| 30 | -1 | -1 | 13.7 | 1 | 46.78 | 4 |
| 50 | -1 | -1 | 20.29 | 1 | 45.38 | 6 |
| 100 | -1 | -1 | 50.9 | 1 | -9.254 | 10 |

| board | episodes | rmse_V |
|---|---|---|
| 30 | 100 | 40.32 |
| 30 | 1000 | 4.797 |
| 30 | 5000 | 4.854 |
| 30 | 20000 | 2.688 |
| 50 | 100 | 40.79 |
| 50 | 1000 | 5.676 |
| 50 | 5000 | 4.549 |
| 50 | 20000 | 4.228 |
| 100 | 100 | 16.35 |
| 100 | 1000 | 3.043 |
| 100 | 5000 | 3.389 |
| 100 | 20000 | 3.448 |

**Challenge 6 - reward shaping (done), tabular Q-Learning, 3000 episodes, scored by TRUE moves, not shaped reward:**

| board | variant | greedy_success | greedy_moves | optimal_moves | converged_seeds | mean_conv_episodes |
|---|---|---|---|---|---|---|
| 30 | big ladder +60 | 0 | 90 | 4 | 0 |  |
| 30 | default | 1 | 4.8 | 4 | 1 | 120 |
| 30 | no step penalty | 1 | 4.4 | 4 | 3 | 1290 |
| 30 | potential-based (c=50) | 1 | 4.6 | 4 | 2 | 360 |
| 30 | progress bonus (non-potential, c=50) | 1 | 4.8 | 4 | 1 | 30 |
| 30 | sparse (goal only) | 1 | 4.6 | 4 | 2 | 495 |
| 50 | big ladder +60 | 0 | 150 | 6 | 0 |  |
| 50 | default | 1 | 6 | 6 | 5 | 36 |
| 50 | no step penalty | 1 | 6 | 6 | 5 | 30 |
| 50 | potential-based (c=50) | 1 | 6 | 6 | 5 | 36 |
| 50 | progress bonus (non-potential, c=50) | 1 | 6 | 6 | 5 | 126 |
| 50 | sparse (goal only) | 1 | 6 | 6 | 5 | 162 |

**Graduate B - stochastic board.** Slippery dice (our own variant): with probability `slip` the die is re-rolled at random. Q-Learning vs exact value iteration (exact policy evaluation, no sampling noise):

| board | slip | learned_exp_rolls | optimal_exp_rolls | learned_p_win | optimal_p_win | policy_agreement |
|---|---|---|---|---|---|---|
| 30 | 0 | 4 | 4 | 1 | 1 | 0.696 |
| 30 | 0.2 | 5.534 | 4.807 | 1 | 1 | 0.551 |
| 30 | 0.5 | 7.11 | 6.367 | 1 | 1 | 0.71 |
| 50 | 0 | 6 | 6 | 1 | 1 | 0.726 |
| 50 | 0.2 | 6.946 | 6.783 | 1 | 1 | 0.761 |
| 50 | 0.5 | 8.957 | 8.812 | 1 | 1 | 0.769 |

**Graduate C / Challenge 3 - dynamic board (tabular, position-only state).** 10 new boards per seed: the old policy without adaptation, and episodes to re-converge when warm-starting from the old Q-table vs from scratch:

| no_adapt_success_pct | warm_conv_episodes | warm_converged | scratch_conv_episodes | scratch_converged | runs |
|---|---|---|---|---|---|
| 80 | 1176 | 19 | 75 | 24 | 30 |

The deep dynamic-board experiment (`python train_sb3.py --dynamic`) writes `results/sb3_summary_dynamic.csv`.

**Not done:** Challenge 2 (limited special actions) and Challenge 4 (multiple players).

## 6. Answers to the report questions
_Mechanisms are standard RL theory; the numbers cited come from the tables above - DQN/PPO/A2C figures are in Section 5.2._

**Q1. Why can this game be modelled as an MDP?** The next square and reward depend only on the current square and the chosen dice value (Markov property), the action set is finite, and transitions/rewards are fixed by the board - so (S, A, P, R, gamma) fully specifies the problem. 

**Q2. Difference between state space and action space?** The state space S={1..N} is *where the agent is* (N values); the action space A={1..6} is *what it can do* (6 values). The agent observes the state and picks an action; the board then maps (state, action) to the next state. 

**Q3. How does the reward function affect the learned policy?** The -1 step cost makes shorter games better, +100 pays for finishing, snakes/ladders pull the policy to avoid/use them, -10 teaches not to overshoot. See Challenge 6 table: sparse and no-step-penalty rewards remove the time pressure; potential-based shaping keeps the optimal policy; a non-potential progress bonus or a large ladder bonus can change what is optimal (our ladder-then-snake loop is a zero-return cycle under the default rewards; with a large ladder bonus it becomes profitable). Compare `greedy_moves` to `optimal_moves` there. Evidence (Challenge 6, tabular Q-Learning): variants that failed to finish the game: big ladder +60 (N=30: 0% success), big ladder +60 (N=50: 0% success); all other variants reached the goal.

**Q4. Role of epsilon-greedy exploration?** With probability epsilon a random dice value is tried so every (square, dice) pair keeps being visited and Q-estimates for unseen options can be corrected; decaying epsilon shifts from exploration to exploitation. Too little exploration can lock in a poor path; constant high epsilon keeps behaviour noisy (see constant-epsilon experiment). Evidence: tabular Q-Learning mean episodes to convergence (seeds that converged): N=30: 600, N=50: 120, N=100: 1660.

**Q5. Difference between Q-Learning and SARSA?** Q-Learning is off-policy: target r + gamma max_a' Q(s',a') (value of the greedy policy). SARSA is on-policy: target r + gamma Q(s',a') with a' chosen by the same epsilon-greedy policy (value of the policy being followed). 

**Q6. Why might they converge to different policies?** SARSA's values include the chance that exploration steps land on a snake, so it can prefer routes that avoid squares just before snakes; Q-Learning ignores exploration risk. With epsilon decayed to ~0 they usually agree; with a constant epsilon they can differ - measured in `results/eps_constant_qlearning_vs_sarsa.csv` (policy_disagreement rows and eps=0.3 returns). Evidence (constant eps=0.3): the two greedy policies pick a different dice value on 42% of squares (N=30), 38% of squares (N=50), 49% of squares (N=100); mean return when playing with eps=0.3: N=30: Q-Learning 110.0 vs SARSA 110.4; N=50: Q-Learning 146.2 vs SARSA 149.5; N=100: Q-Learning 139.3 vs SARSA 141.2.

**Q7. How do number/location of snakes and ladders affect learning?** Ladders shorten the optimal path (BFS minimum is below ceil((N-1)/6) moves in the table of boards) and give positive reward; snakes add penalty states and make credit assignment longer. Snakes close to the goal and long ladders create the largest changes. We evaluated one fixed layout per size, so we cannot separate the number of snakes from their location statistically; the dynamic-board runs (random layouts) give a sense of the variation. 

**Q8. Can the agent learn a good policy with fewer episodes?** See 'episodes to convergence' in 5.1 and steps in 5.2: tabular agents converge in few hundred to a few thousand episodes depending on N; the budget was not minimised, so these are upper bounds. A faster schedule for epsilon or a larger alpha reduces it at the cost of stability (not swept here). 

**Q9. What happens when the board size increases?** State count and episode length grow, so more samples are needed (compare convergence columns for N=30/50/100) and the tabular table grows linearly while a neural net generalises across squares only if the board structure is learnable; with one-hot inputs the net has no built-in notion of 'nearby squares'. Evidence (mean greedy moves vs BFS optimum): N=30: Q-Learning 4.4, SARSA 4.4, BFS 4; N=50: Q-Learning 6.0, SARSA 6.0, BFS 6; N=100: Q-Learning 10.0, SARSA 13.0, BFS 10.

**Q10. How does the learned policy compare with the BFS optimum?** Compare 'avg moves (greedy)' to the BFS minimum in the tables and `learned_vs_bfs.png`; a converged agent matches or is within 10% of BFS on the fixed deterministic board. The agent learned this from reward only; BFS needs the full model. Note the maximum-return path can be one move longer than the minimum-move path. Evidence (seeds meeting the convergence criterion): N=30: Q-Learning 3/5, SARSA 3/5; N=50: Q-Learning 5/5, SARSA 5/5; N=100: Q-Learning 5/5, SARSA 0/5.

### Research question: since BFS finds the shortest path, why use RL?
*Benefits of RL:* it needs no model of the board (only interaction), it extends to stochastic dice and slippery transitions where BFS on a fixed graph no longer gives the optimal policy (we compare with exact value iteration), and a function-approximating agent can in principle generalise across boards when the board is part of the observation. *Limitations:* it needs many samples, gives no optimality guarantee, is sensitive to reward design and hyper-parameters, and failed or slow on larger boards in some runs (see tables). *Classical planning is better* when the full deterministic board is known and fixed: BFS is exact, instant and needs no training. With stochastic dice and a known model, dynamic programming (value iteration) is again simpler than RL; RL is justified when the model is unknown, too large to enumerate, or changes.

## 7. Interactive board game (UI)
Run `python ui_server.py` and open http://localhost:8000. The page is connected to the project code: the board layouts, every move, reward and snake/ladder jump are computed by `env.py` (`step_pos` / `SnakesLaddersEnv`), and the agents that play are the project's own: random policy, tabular Q-Learning and SARSA (`tabular.py`, trained on first use) and the SB3 DQN, PPO and A2C models saved by `train_sb3.py` in `models/`. A person can also play by choosing the dice value 1-6 each turn. The BFS shortest path (`bfs_optimal.py`) is shown only as the par to compare against; agents never see it. This covers the demonstration items: board configuration, untrained random policy, trained policies, and the Q-Learning vs SARSA comparison (watch both, or see Section 5.1 plots).

## 8. Requirements checklist

| Requirement | Status |
|---|---|
| Gymnasium environment, invalid-move rule documented | Done (env.py); gymnasium check_env runs inside test_env.py once gymnasium is installed |
| Rewards, transitions, MDP formulation | Done (Section 2) |
| Q-Learning and SARSA from scratch, epsilon-greedy with decay | Done (tabular.py, Section 5.1) |
| Three deep RL algorithms with SB3 (DQN, PPO, A2C), same budget and seeds, why/idea of each | Why/idea: done (Section 3). Training: results below |
| 3 boards, metrics, convergence criterion, mean ± std | Done for tabular; done for SB3 |
| Required plots (reward, moves, success, Q vs SARSA) + DQN/PPO/A2C + learned vs BFS | Done (tabular and SB3 plots, Section 10) |
| BFS optimal comparison; agent never given the shortest path | Done (bfs_optimal.py used for scoring only) |
| Demonstration (board, random game, learning, trained game, Q vs SARSA) | Done (demo.py figures, Section 8 figures) |
| Challenge 1 random dice with revised MDP and objective | Done |
| Challenge 5 DQN vs tabular Q-Learning on larger boards | Tabular side done; DQN side done |
| Challenge 6 reward shaping | Done |
| Graduate extension A, B, C and research question | Done (C deep part via train_sb3.py --dynamic) |
| 10 report questions answered | Done (Section 6) |
| Challenges 2, 3 (deep), 4 | Challenge 3 done for tabular agents; 2 and 4 are optional and not attempted |

## 9. Limitations and honest notes
- The DQN/PPO/A2C results in Section 5.2 come from running `train_sb3.py` with stable-baselines3; hyper-parameters and step budgets were not tuned, and only 3 seeds were used.
- Boards are one fixed random layout per size; conclusions about snake/ladder number or location are therefore limited.
- Deterministic boards: greedy evaluation is one exact game; reported std is over training seeds only.
- Challenges 2 and 4 were not attempted. The slippery-dice variant and the loop-exploit observation are our own extensions.
- Anything that did not meet the convergence criterion is shown as 'not reached' in the tables rather than hidden.

## 10. Figures

![challenge1 td0 error](results/plots/challenge1_td0_error.png)

![challenge5 dqn vs tabular](results/plots/challenge5_dqn_vs_tabular.png)

![challenge6 reward shaping](results/plots/challenge6_reward_shaping.png)

![demo board](results/plots/demo_board.png)

![demo learning montage](results/plots/demo_learning_montage.png)

![demo trained game](results/plots/demo_trained_game.png)

![dqn ppo a2c N100](results/plots/dqn_ppo_a2c_N100.png)

![dqn ppo a2c N30](results/plots/dqn_ppo_a2c_N30.png)

![dqn ppo a2c N50](results/plots/dqn_ppo_a2c_N50.png)

![learned vs bfs](results/plots/learned_vs_bfs.png)

![qlearning vs sarsa](results/plots/qlearning_vs_sarsa.png)

![tabular training N100](results/plots/tabular_training_N100.png)

![tabular training N30](results/plots/tabular_training_N30.png)

![tabular training N50](results/plots/tabular_training_N50.png)
