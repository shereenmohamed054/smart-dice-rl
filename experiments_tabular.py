"""Tabular experiments (pure NumPy/python, no SB3 needed):
  main      : Q-Learning vs SARSA on the 3 boards (also the 'tabular baseline' for DQN vs Q-Learning, Challenge 5)
  eps       : Q-Learning vs SARSA with a CONSTANT epsilon -> why their policies can differ (report Q5/Q6)
  ch1       : random dice (MRP) - TD(0) vs exact solution, win probability / expected rolls
  ch6       : reward shaping variants + a loop-exploit demo
  gradB     : slippery dice MDP: Q-Learning vs exact value iteration
  gradC     : dynamic board: adaptation of a tabular agent (warm start vs scratch) and no-adaptation baseline
Run: python experiments_tabular.py [--quick]
"""
import argparse, os
import numpy as np, pandas as pd
from env import *
from bfs_optimal import *
from hparams import SEEDS_TAB, TAB_EPISODES
from tabular import *

OUT = "results"; os.makedirs(f"{OUT}/curves", exist_ok=True)


def main_exp(seeds, scale):
    rows, evrows = [], []
    for N in (30, 50, 100):
        b = canonical_board(N); dist, _, _ = bfs_optimal(b); V, _, _ = optimal_return(b)
        E = int(TAB_EPISODES[N] * scale)
        for algo in ("qlearning", "sarsa"):
            for s in seeds:
                r = train_tabular(b, algo, E, s, opt_dist=dist, snapshots=(0, 20, 100, 500, E))
                ev = r["eval"]; conv = converged_episode(ev, dist[1])
                sw, sm, sr = stochastic_eval(b, r["Q"], seed=s)
                rows.append(dict(board=N, algo=algo, seed=s, episodes=E, opt_moves=dist[1], opt_return=V[1], greedy_success=ev[-1, 1], greedy_moves=ev[-1, 2],
                                 greedy_return=ev[-1, 3], allstart_success=ev[-1, 4], allstart_ratio=ev[-1, 5], conv_episodes=conv,
                                 stoch_success=sw, stoch_moves=sm, stoch_return=sr))
                np.savez_compressed(f"{OUT}/curves/tab_{algo}_N{N}_s{s}.npz", ep_return=r["ep_return"], ep_len=r["ep_len"], ep_success=r["ep_success"], eval=ev, Q=r["Q"])
                for row in ev: evrows.append((N, algo, s, *row))
    pd.DataFrame(rows).to_csv(f"{OUT}/tabular_summary.csv", index=False)
    pd.DataFrame(evrows, columns=["board", "algo", "seed", "episode", "success", "moves", "return", "allstart_success", "allstart_ratio"]).to_csv(f"{OUT}/tabular_eval_curves.csv", index=False)


def eps_exp(seeds, scale):
    """Constant epsilon=0.3: SARSA learns the value of the eps-greedy policy it follows (avoids squares next to
    snakes), Q-learning learns the greedy optimum. Compare greedy policies after training."""
    rows = []
    for N in (30, 50, 100):
        b = canonical_board(N); dist, best, _ = bfs_optimal(b); NEXT, REW, TERM = transition_tables(b)
        for s in seeds:
            pol = {}
            for algo in ("qlearning", "sarsa"):
                r = train_tabular(b, algo, int(TAB_EPISODES[N] * scale), s, eps_constant=0.3, opt_dist=dist)
                pol[algo] = greedy_policy(r["Q"]); ev = r["eval"][-1]
                # expected return under the eps-greedy(0.3) behaviour (the quantity SARSA optimises)
                succ, mv, rt = stochastic_eval(b, r["Q"], n_eps=300, eps=0.3, seed=s)
                rows.append(dict(board=N, algo=algo, seed=s, greedy_moves=ev[2], greedy_return=ev[3], eps03_return=rt, eps03_success=succ, eps03_moves=mv))
            diff = np.mean(pol["qlearning"][1:N] != pol["sarsa"][1:N])
            rows.append(dict(board=N, algo="policy_disagreement", seed=s, greedy_moves=diff))
    pd.DataFrame(rows).to_csv(f"{OUT}/eps_constant_qlearning_vs_sarsa.csv", index=False)


def ch1(seeds):
    rows = []
    for N in (30, 50, 100):
        b = canonical_board(N); V, T = random_dice_td_truth(b); st = exact_policy_stats(b, None)
        NEXT, REW, TERM = transition_tables(b); gamma, alpha = 0.99, 0.05
        occ = np.array([q for q in range(1, N) if q not in b.jumps])   # squares a token can stand on (snake heads / ladder feet are never occupied)
        for s in seeds:
            rng = np.random.default_rng(s); Vh = np.zeros(N + 1)
            for ep in range(1, 20001):
                p = 1
                for t in range(3 * N):
                    d = int(rng.integers(1, 7)); p2 = NEXT[p, d]
                    Vh[p] += alpha * (REW[p, d] + (0 if TERM[p, d] else gamma * Vh[p2]) - Vh[p]); p = p2
                    if p == N: break
                if ep in (100, 1000, 5000, 20000):
                    rows.append(dict(board=N, seed=s, episodes=ep, rmse_V=float(np.sqrt(np.mean((Vh[occ] - V[occ]) ** 2))), V_start_hat=Vh[1], V_start_exact=V[1]))
        rows.append(dict(board=N, seed=-1, episodes=-1, exact_expected_rolls=st["exp_rolls"], exact_p_win_within_3N=st["p_win"], exact_return_trunc=st["exp_return"], bfs_min_moves=bfs_optimal(b)[0][1]))
    pd.DataFrame(rows).to_csv(f"{OUT}/challenge1_random_dice.csv", index=False)


def ch6(seeds, scale):
    variants = {"default": RewardCfg(), "sparse (goal only)": RewardCfg(goal=100, ladder=0, normal=0, snake=0, invalid=0),
                "no step penalty": RewardCfg(normal=0.0), "potential-based (c=50)": RewardCfg(potential_coef=50.0),
                "progress bonus (non-potential, c=50)": RewardCfg(progress_coef=50.0), "big ladder +60": RewardCfg(ladder=60.0)}
    rows = []
    for N in (30, 50):
        b = canonical_board(N); dist, _, _ = bfs_optimal(b)
        for name, rw in variants.items():
            for s in seeds:
                E = int(3000 * scale)
                r = train_tabular(b, "qlearning", E, s, rw=rw, opt_dist=dist)
                ev = r["eval"]; conv = converged_episode(ev, dist[1])
                # score by TRUE moves / success (not by the shaped reward)
                rows.append(dict(board=N, variant=name, seed=s, optimal_moves=dist[1], greedy_success=ev[-1, 1], greedy_moves=ev[-1, 2], conv_episodes=conv, allstart_success=ev[-1, 4]))
    pd.DataFrame(rows).to_csv(f"{OUT}/challenge6_reward_shaping.csv", index=False)


def gradB(seeds, scale):
    rows = []
    for N in (30, 50):
        b = canonical_board(N)
        for slip in (0.0, 0.2, 0.5):
            Qs, Vs, pi_star = value_iteration_slip(b, slip)
            st_opt = exact_policy_stats(b, pi_star, slip, gamma=0.99)
            for s in seeds:
                r = train_tabular(b, "qlearning", int(20000 * scale), s, slip=slip, eps_decay_frac=0.7)
                pol = greedy_policy(r["Q"]) + 1; pol[0] = 1
                st = exact_policy_stats(b, pol, slip, gamma=0.99)
                occ = np.array([q for q in range(1, N) if q not in b.jumps])
                rows.append(dict(board=N, slip=slip, seed=s, learned_exp_rolls=st["exp_rolls"], optimal_exp_rolls=st_opt["exp_rolls"],
                                 learned_p_win=st["p_win"], optimal_p_win=st_opt["p_win"], policy_agreement=float(np.mean(pol[occ] == pi_star[occ]))))
    pd.DataFrame(rows).to_csv(f"{OUT}/graduateB_stochastic.csv", index=False)


def gradC(seeds, scale):
    """Dynamic board with a POSITION-ONLY tabular agent: (a) no adaptation, (b) re-train from the old Q, (c) from scratch."""
    rows = []
    A = make_board(30, 3, 3, 0)
    for s in seeds:
        rA = train_tabular(A, "qlearning", int(3000 * scale), s)
        for k in range(1, 11):
            B = make_board(30, 3, 3, 100 + k); dist, _, _ = bfs_optimal(B); NEXT, REW, TERM = transition_tables(B)
            ok, m, _ = rollout_policy(NEXT, REW, TERM, greedy_policy(rA["Q"]), 1, 90)
            res = dict(seed=s, new_board=k, opt_moves=dist[1], no_adapt_success=float(ok), no_adapt_moves=m)
            for name, Q0, es in (("warm", rA["Q"], 0.3), ("scratch", None, 1.0)):
                r = train_tabular(B, "qlearning", int(3000 * scale), s, Q0=Q0, eps_start=es, opt_dist=dist)
                res[f"{name}_conv_episodes"] = converged_episode(r["eval"], dist[1])
            rows.append(res)
    pd.DataFrame(rows).to_csv(f"{OUT}/graduateC_dynamic_tabular.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    seeds, sc = (SEEDS_TAB[:2], 0.1) if a.quick else (SEEDS_TAB, 1.0)
    for f, args in ((main_exp, (seeds, sc)), (eps_exp, (seeds, sc)), (ch1, (seeds[:3],)), (ch6, (seeds, sc)), (gradB, (seeds[:3], sc)), (gradC, (seeds[:3], sc))):
        print("running", f.__name__, flush=True); f(*args)
    print("done")
