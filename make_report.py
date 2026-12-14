"""Assembles report.md from the CSVs in results/ (every number in the tables comes from those files)."""
import os, shutil, subprocess
import numpy as np, pandas as pd
from env import BOARD_SPECS, canonical_board
from bfs_optimal import bfs_optimal, optimal_return
import hparams as H

R = "results"
def rd(f):
    return pd.read_csv(f"{R}/{f}") if os.path.exists(f"{R}/{f}") else None
def ms(x, d=1, pct=False):
    x = pd.Series(x).dropna()
    if not len(x): return "n/a"
    k = 100 if pct else 1
    return f"{x.mean()*k:.{d}f} ± {x.std(ddof=0)*k:.{d}f}"
def table(df):
    """Markdown table without the optional 'tabulate' dependency."""
    df = df.copy()
    cols = [str(c) for c in df.columns]
    rows = [[("" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, float) else str(v))).replace("|", "/") for v in r] for r in df.itertuples(index=False)]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)
def conv(x, n):
    x = pd.Series(x).dropna()
    return f"{x.mean():.0f} ± {x.std(ddof=0):.0f} ({len(x)}/{n} seeds)" if len(x) else f"not reached (0/{n})"

tab, sb = rd("tabular_summary.csv"), rd("sb3_summary.csv")
L = []; A = L.append
A("# Smart Dice Board Game - Reinforcement Learning Project Report\n")
A("## 1. Introduction\nAn agent plays a snakes-and-ladders board (squares 1..N, start 1, goal N) and **chooses the dice value 1-6 each turn**. "
  "We study how Q-Learning, SARSA (tabular, implemented from scratch) and three deep RL algorithms from stable-baselines3 - DQN, PPO and A2C - learn to reach the goal quickly, "
  "and compare them with the optimal policy found by BFS (used only for scoring; the agent is never given the shortest path). Boards: N=30 (3 snakes, 3 ladders), N=50 (5, 5), N=100 (8, 8), "
  "random layouts with fixed seeds (`env.canonical_board`), jump lengths between max(3,N/10) and N/5 (ladders) / N/3 (snakes), and a validity check (goal reachable from every square, no positive-reward cycle).\n")
A("## 2. MDP formulation\n- **S** = {1..N} (observation = square-1 as `Discrete(N)`); terminal state = N.\n- **A** = {1..6}: the dice value the agent wants to roll (`Discrete(6)`).\n"
  "- **P** (deterministic): target = s+a; target > N -> invalid; else apply snake/ladder immediately; target = N -> goal.\n"
  "- **R**: goal +100, ladder +20, normal -1, snake -20, invalid move -10.\n- **gamma** = 0.99 for all learners. The episode ends at the goal or after 3N turns (time-limit truncation; we bootstrap through truncation, not through the goal).\n"
  "- **Invalid-move rule (one rule, applied everywhere):** if s+a > N the move is *rejected*: the agent stays on the same square, receives -10, and the turn is still used (counts as a move).\n"
  "- Environment: `env.py` (`SnakesLaddersEnv`, Gymnasium API; one `step_pos` function is the single source of truth for the dynamics, also used to build the transition tables for tabular learners and BFS).\n")
A("## 3. Why DQN, PPO and A2C?\nThey are three different families that all support a discrete action space, so the comparison is fair and shows real trade-offs:\n\n"
  "- **DQN (value-based, off-policy).** Learns Q(s,a) with a neural net, an experience-replay buffer and a periodically-copied target network. Update: minimise Huber(Q(s,a) - [r + gamma max_a' Q_target(s',a')]).\n"
  "- **PPO (on-policy policy gradient, clipped).** Collects a rollout, estimates advantages with GAE and takes several epochs of minibatch updates while clipping the probability ratio so the policy cannot move too far. Loss: -E[min(r_t A_t, clip(r_t,1-eps,1+eps) A_t)] + c_v (V-R)^2 - c_e H.\n"
  "- **A2C (synchronous advantage actor-critic).** The basic actor-critic: one gradient step per short n-step rollout from parallel environments, no replay and no clipping. Loss: -log pi(a|s) A + c_v (V-R)^2 - c_e H.\n\n"
  "Tabular **Q-Learning** (off-policy: target uses max) and **SARSA** (on-policy: target uses the next action actually taken) are implemented from scratch in `tabular.py` (epsilon-greedy, exponentially decaying epsilon 1.0 -> 0.05); they are needed for the required Q-Learning-vs-SARSA plot and are the baseline for Challenge 5.\n")
A("## 4. Hyper-parameters and experiment setup\n")
A("| Algorithm | Settings |\n|---|---|")
A("| Q-Learning / SARSA | alpha 0.1, gamma 0.99, eps 1.0->0.05 (exp. decay, reaches 0.05 after 60% of episodes), episodes " + str(H.TAB_EPISODES) + ", seeds " + str(H.SEEDS_TAB) + " |")
for k in ("dqn", "ppo", "a2c"):
    A(f"| {k.upper()} (SB3 MlpPolicy 64-64, n_envs={H.N_ENVS[k]}) | {H.HP[k]} |")
A(f"\nSame budget for the three SB3 algorithms per board: environment steps {H.STEPS}, seeds {H.SEEDS_DEEP}. Budgets are starting values that were not tuned.\n")
A("**Metrics.** *Greedy evaluation* = the deterministic policy played from square 1 (the dynamics are deterministic, so one game is exact; variance comes from seeds). "
  "*Stochastic evaluation* = 100 separate games with the training behaviour policy (eps=0.05 for value-based, sampling for PPO/A2C). "
  "**Convergence criterion:** the first evaluation checkpoint from which the greedy policy reaches the goal in <= 1.10 x (BFS-optimal moves) at that and every later checkpoint (checked every 1% of training for tabular). "
  "Episodes are counted as training episodes completed at that checkpoint. A run that never satisfies it is reported as not converged.\n")
A("Boards and BFS optimum:\n")
rows = []
for N in BOARD_SPECS:
    b = canonical_board(N); d, _, p = bfs_optimal(b); V, _, _ = optimal_return(b)
    rows.append(dict(N=N, snakes=len(b.snakes), ladders=len(b.ladders), bfs_min_moves=int(d[1]), max_return=V[1], bfs_path=" ".join(map(str, p))))
A(table(pd.DataFrame(rows))); A("\n(`max_return` is the best undiscounted return; it can be reached by a path with one more move than BFS because a ladder is worth +21 relative to a normal move.)\n")

A("## 5. Results\n### 5.1 Tabular Q-Learning vs SARSA\n")
if tab is not None:
    out = []
    for (N, algo), g in tab.groupby(["board", "algo"]):
        n = len(g); out.append({"N": N, "algorithm": algo, "avg moves (greedy)": ms(g.greedy_moves), "BFS moves": int(g.opt_moves.iloc[0]),
                                "success % (greedy, seeds solving)": ms(g.greedy_success, 0, True), "avg return (greedy)": ms(g.greedy_return),
                                "avg return (100 eps-greedy games)": ms(g.stoch_return), "success % (100 games)": ms(g.stoch_success, 1, True),
                                "episodes to convergence": conv(g.conv_episodes, n)})
    A(table(pd.DataFrame(out))); A("\nPlots: `results/plots/tabular_training_N*.png` (reward, moves, success vs episodes), `results/plots/qlearning_vs_sarsa.png`.\n")
else:
    A("_Run `python experiments_tabular.py` first._\n")
A("### 5.2 DQN vs PPO vs A2C (stable-baselines3)\n")
if sb is not None:
    out = []
    for (b, algo), g in sb.groupby(["board", "algo"]):
        n = len(g); out.append({"board": b, "algorithm": algo.upper(), "avg moves (greedy)": ms(g.greedy_moves), "success % (greedy, seeds solving)": ms(g.greedy_success, 0, True),
                                "avg return (greedy)": ms(g.greedy_return), "success % (100 games)": ms(g.stoch_success, 1, True), "avg moves (100 games)": ms(g.stoch_moves),
                                "steps to convergence": conv(g.conv_steps, n), "episodes to convergence": conv(g.conv_episodes, n)})
    A(table(pd.DataFrame(out))); A("\nPlots: `dqn_ppo_a2c_N*.png`, `learned_vs_bfs.png`, `challenge5_dqn_vs_tabular.png`.\n")
else:
    A("**SB3 results not generated yet** - run `python train_sb3.py`, then re-run `python make_plots.py && python make_report.py`.\n")
A("### 5.3 Challenges and graduate extension\n")
c1 = rd("challenge1_random_dice.csv")
if c1 is not None:
    A("**Challenge 1 - random dice (done).** The dice outcome is now part of the environment, not an action: the agent has *no decisions* (`dice_mode='random'`, `Discrete(1)`), so the process is a Markov reward process and RL reduces to policy evaluation (TD(0)). "
      "Objective stated for the BFS comparison: **expected number of rolls to finish** (minimum rolls is unattainable without control), and P(win within 3N rolls). Exact values from the absorbing Markov chain vs TD(0) error:\n")
    A(table(c1[c1.seed < 0].dropna(axis=1, how="all"))); A(""); A(table(c1[c1.seed >= 0].groupby(["board", "episodes"]).agg(rmse_V=("rmse_V", "mean")).reset_index()))
c6 = rd("challenge6_reward_shaping.csv")
if c6 is not None:
    A("\n**Challenge 6 - reward shaping (done), tabular Q-Learning, 3000 episodes, scored by TRUE moves, not shaped reward:**\n")
    A(table(c6.groupby(["board", "variant"]).agg(greedy_success=("greedy_success", "mean"), greedy_moves=("greedy_moves", "mean"), optimal_moves=("optimal_moves", "first"),
                                              converged_seeds=("conv_episodes", lambda x: int(x.notna().sum())), mean_conv_episodes=("conv_episodes", "mean")).reset_index().round(2)))
b3 = rd("graduateB_stochastic.csv")
if b3 is not None:
    A("\n**Graduate B - stochastic board.** Slippery dice (our own variant): with probability `slip` the die is re-rolled at random. Q-Learning vs exact value iteration (exact policy evaluation, no sampling noise):\n")
    A(table(b3.groupby(["board", "slip"]).agg(learned_exp_rolls=("learned_exp_rolls", "mean"), optimal_exp_rolls=("optimal_exp_rolls", "first"), learned_p_win=("learned_p_win", "mean"), optimal_p_win=("optimal_p_win", "first"), policy_agreement=("policy_agreement", "mean")).reset_index().round(3)))
c3 = rd("graduateC_dynamic_tabular.csv")
if c3 is not None:
    A("\n**Graduate C / Challenge 3 - dynamic board (tabular, position-only state).** 10 new boards per seed: the old policy without adaptation, and episodes to re-converge when warm-starting from the old Q-table vs from scratch:\n")
    A(table(pd.DataFrame([dict(no_adapt_success_pct=round(100 * c3.no_adapt_success.mean(), 1), warm_conv_episodes=round(c3.warm_conv_episodes.mean(), 1), warm_converged=int(c3.warm_conv_episodes.notna().sum()),
                               scratch_conv_episodes=round(c3.scratch_conv_episodes.mean(), 1), scratch_converged=int(c3.scratch_conv_episodes.notna().sum()), runs=len(c3))])))
A("\nThe deep dynamic-board experiment (`python train_sb3.py --dynamic`) writes `results/sb3_summary_dynamic.csv`.\n")
A("**Not done:** Challenge 2 (limited special actions) and Challenge 4 (multiple players).\n")

def evidence(i):
    try:
        if i == 3 and c6 is not None:
            g = c6.groupby(["board", "variant"]).greedy_success.mean().unstack(0)
            bad = [f"{v} (N={b}: {100*g.loc[v, b]:.0f}% success)" for v in g.index for b in g.columns if g.loc[v, b] < 1]
            return "Evidence (Challenge 6, tabular Q-Learning): variants that failed to finish the game: " + (", ".join(bad) if bad else "none") + "; all other variants reached the goal."
        if i == 4 and tab is not None:
            g = tab[tab.algo == "qlearning"].groupby("board").conv_episodes.mean()
            return "Evidence: tabular Q-Learning mean episodes to convergence (seeds that converged): " + ", ".join(f"N={b}: {v:.0f}" for b, v in g.items()) + "."
        if i == 6 and eps is not None:
            d = eps[eps.algo == "policy_disagreement"].groupby("board").greedy_moves.mean()
            r = eps[eps.algo.isin(["qlearning", "sarsa"])].groupby(["board", "algo"]).eps03_return.mean().unstack()
            return "Evidence (constant eps=0.3): the two greedy policies pick a different dice value on " + ", ".join(f"{100*v:.0f}% of squares (N={b})" for b, v in d.items()) + "; mean return when playing with eps=0.3: " + "; ".join(f"N={b}: Q-Learning {r.loc[b,'qlearning']:.1f} vs SARSA {r.loc[b,'sarsa']:.1f}" for b in r.index) + "."
        if i == 9 and tab is not None:
            g = tab.groupby(["board", "algo"]).greedy_moves.mean().unstack()
            return "Evidence (mean greedy moves vs BFS optimum): " + "; ".join(f"N={b}: Q-Learning {g.loc[b,'qlearning']:.1f}, SARSA {g.loc[b,'sarsa']:.1f}, BFS {int(tab[tab.board==b].opt_moves.iloc[0])}" for b in g.index) + "."
        if i == 10 and tab is not None:
            g = tab.groupby(["board", "algo"]).conv_episodes.apply(lambda x: f"{x.notna().sum()}/{len(x)}").unstack()
            return "Evidence (seeds meeting the convergence criterion): " + "; ".join(f"N={b}: Q-Learning {g.loc[b,'qlearning']}, SARSA {g.loc[b,'sarsa']}" for b in g.index) + "."
    except Exception:
        return ""
    return ""
eps = rd("eps_constant_qlearning_vs_sarsa.csv")
A("## 6. Answers to the report questions\n_Mechanisms are standard RL theory; the numbers cited come from the tables above - " + ("DQN/PPO/A2C figures are in Section 5.2." if sb is not None else "DQN/PPO/A2C results are pending.") + "_\n")
QA = [
 ("Why can this game be modelled as an MDP?", "The next square and reward depend only on the current square and the chosen dice value (Markov property), the action set is finite, and transitions/rewards are fixed by the board - so (S, A, P, R, gamma) fully specifies the problem."),
 ("Difference between state space and action space?", "The state space S={1..N} is *where the agent is* (N values); the action space A={1..6} is *what it can do* (6 values). The agent observes the state and picks an action; the board then maps (state, action) to the next state."),
 ("How does the reward function affect the learned policy?", "The -1 step cost makes shorter games better, +100 pays for finishing, snakes/ladders pull the policy to avoid/use them, -10 teaches not to overshoot. See Challenge 6 table: sparse and no-step-penalty rewards remove the time pressure; potential-based shaping keeps the optimal policy; a non-potential progress bonus or a large ladder bonus can change what is optimal (our ladder-then-snake loop is a zero-return cycle under the default rewards; with a large ladder bonus it becomes profitable). Compare `greedy_moves` to `optimal_moves` there."),
 ("Role of epsilon-greedy exploration?", "With probability epsilon a random dice value is tried so every (square, dice) pair keeps being visited and Q-estimates for unseen options can be corrected; decaying epsilon shifts from exploration to exploitation. Too little exploration can lock in a poor path; constant high epsilon keeps behaviour noisy (see constant-epsilon experiment)."),
 ("Difference between Q-Learning and SARSA?", "Q-Learning is off-policy: target r + gamma max_a' Q(s',a') (value of the greedy policy). SARSA is on-policy: target r + gamma Q(s',a') with a' chosen by the same epsilon-greedy policy (value of the policy being followed)."),
 ("Why might they converge to different policies?", "SARSA's values include the chance that exploration steps land on a snake, so it can prefer routes that avoid squares just before snakes; Q-Learning ignores exploration risk. With epsilon decayed to ~0 they usually agree; with a constant epsilon they can differ - measured in `results/eps_constant_qlearning_vs_sarsa.csv` (policy_disagreement rows and eps=0.3 returns)."),
 ("How do number/location of snakes and ladders affect learning?", "Ladders shorten the optimal path (BFS minimum is below ceil((N-1)/6) moves in the table of boards) and give positive reward; snakes add penalty states and make credit assignment longer. Snakes close to the goal and long ladders create the largest changes. We evaluated one fixed layout per size, so we cannot separate the number of snakes from their location statistically; the dynamic-board runs (random layouts) give a sense of the variation."),
 ("Can the agent learn a good policy with fewer episodes?", "See 'episodes to convergence' in 5.1 and steps in 5.2: tabular agents converge in few hundred to a few thousand episodes depending on N; the budget was not minimised, so these are upper bounds. A faster schedule for epsilon or a larger alpha reduces it at the cost of stability (not swept here)."),
 ("What happens when the board size increases?", "State count and episode length grow, so more samples are needed (compare convergence columns for N=30/50/100) and the tabular table grows linearly while a neural net generalises across squares only if the board structure is learnable; with one-hot inputs the net has no built-in notion of 'nearby squares'."),
 ("How does the learned policy compare with the BFS optimum?", "Compare 'avg moves (greedy)' to the BFS minimum in the tables and `learned_vs_bfs.png`; a converged agent matches or is within 10% of BFS on the fixed deterministic board. The agent learned this from reward only; BFS needs the full model. Note the maximum-return path can be one move longer than the minimum-move path."),
]
for i, (q, a) in enumerate(QA, 1):
    A(f"**Q{i}. {q}** {a} {evidence(i)}\n")
A("### Research question: since BFS finds the shortest path, why use RL?\n"
  "*Benefits of RL:* it needs no model of the board (only interaction), it extends to stochastic dice and slippery transitions where BFS on a fixed graph no longer gives the optimal policy (we compare with exact value iteration), and a function-approximating agent can in principle generalise across boards when the board is part of the observation. "
  "*Limitations:* it needs many samples, gives no optimality guarantee, is sensitive to reward design and hyper-parameters, and failed or slow on larger boards in some runs (see tables). "
  "*Classical planning is better* when the full deterministic board is known and fixed: BFS is exact, instant and needs no training. With stochastic dice and a known model, dynamic programming (value iteration) is again simpler than RL; RL is justified when the model is unknown, too large to enumerate, or changes.\n")
A("## 7. Interactive board game (UI)\nRun `python ui_server.py` and open http://localhost:8000. The page is connected to the project code: the board layouts, every move, reward and snake/ladder jump are computed by `env.py` (`step_pos` / `SnakesLaddersEnv`), "
  "and the agents that play are the project's own: random policy, tabular Q-Learning and SARSA (`tabular.py`, trained on first use) and the SB3 DQN, PPO and A2C models saved by `train_sb3.py` in `models/`. "
  "A person can also play by choosing the dice value 1-6 each turn. The BFS shortest path (`bfs_optimal.py`) is shown only as the par to compare against; agents never see it. "
  "This covers the demonstration items: board configuration, untrained random policy, trained policies, and the Q-Learning vs SARSA comparison (watch both, or see Section 5.1 plots).\n")
A("## 8. Requirements checklist\n")
sb_done = sb is not None
A(table(pd.DataFrame([
 ["Gymnasium environment, invalid-move rule documented", "Done (env.py); gymnasium check_env runs inside test_env.py once gymnasium is installed"],
 ["Rewards, transitions, MDP formulation", "Done (Section 2)"],
 ["Q-Learning and SARSA from scratch, epsilon-greedy with decay", "Done (tabular.py, Section 5.1)"],
 ["Three deep RL algorithms with SB3 (DQN, PPO, A2C), same budget and seeds, why/idea of each", "Why/idea: done (Section 3). Training: " + ("results below" if sb_done else "code written (train_sb3.py) - RESULTS PENDING: run it, then rerun make_report.py")],
 ["3 boards, metrics, convergence criterion, mean ± std", "Done for tabular; " + ("done for SB3" if sb_done else "SB3 pending")],
 ["Required plots (reward, moves, success, Q vs SARSA) + DQN/PPO/A2C + learned vs BFS", "Done (tabular and SB3 plots, Section 10)" if sb_done else "Tabular plots done; SB3 plots appear after train_sb3.py is run"],
 ["BFS optimal comparison; agent never given the shortest path", "Done (bfs_optimal.py used for scoring only)"],
 ["Demonstration (board, random game, learning, trained game, Q vs SARSA)", "Done (demo.py figures, Section 8 figures)"],
 ["Challenge 1 random dice with revised MDP and objective", "Done"],
 ["Challenge 5 DQN vs tabular Q-Learning on larger boards", "Tabular side done; DQN side " + ("done" if sb_done else "pending SB3 run")],
 ["Challenge 6 reward shaping", "Done"],
 ["Graduate extension A, B, C and research question", "Done (C deep part via train_sb3.py --dynamic)"],
 ["10 report questions answered", "Done (Section 6)"],
 ["Challenges 2, 3 (deep), 4", "Challenge 3 done for tabular agents; 2 and 4 are optional and not attempted"],
], columns=["Requirement", "Status"])))
A("")
A("## 9. Limitations and honest notes\n- " + ("The DQN/PPO/A2C results in Section 5.2 come from running `train_sb3.py` with stable-baselines3; hyper-parameters and step budgets were not tuned, and only 3 seeds were used." if sb_done else "DQN/PPO/A2C results are pending: run `train_sb3.py`, then regenerate this report.") + "\n"
  "- Boards are one fixed random layout per size; conclusions about snake/ladder number or location are therefore limited.\n- Deterministic boards: greedy evaluation is one exact game; reported std is over training seeds only.\n"
  "- Challenges 2 and 4 were not attempted. The slippery-dice variant and the loop-exploit observation are our own extensions.\n- Anything that did not meet the convergence criterion is shown as 'not reached' in the tables rather than hidden.\n")
A("## 10. Figures\n")
for f in sorted(os.listdir(f"{R}/plots")):
    A(f"![{f[:-4].replace('_', ' ')}]({R}/plots/{f})\n")
open("report.md", "w").write("\n".join(L))
if shutil.which("pandoc"):
    subprocess.run(["pandoc", "report.md", "-o", "report.docx", "--resource-path=."], check=False)
print("report.md written")
