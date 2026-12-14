"""Builds every PNG in results/plots from the CSV/NPZ files. SB3 plots appear once train_sb3.py has been run."""
import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from env import canonical_board
from bfs_optimal import bfs_optimal

R, P = "results", "results/plots"; os.makedirs(P, exist_ok=True)
COL = {"qlearning": "tab:blue", "sarsa": "tab:orange", "dqn": "tab:green", "ppo": "tab:red", "a2c": "tab:purple"}
LAB = {"qlearning": "Q-Learning", "sarsa": "SARSA", "dqn": "DQN", "ppo": "PPO", "a2c": "A2C"}


def roll(x, w=100):
    return pd.Series(x).rolling(w, min_periods=1).mean().values


def band(ax, xs, curves, label, color):
    L = min(len(c) for c in curves); A = np.array([c[:L] for c in curves]); m, s = A.mean(0), A.std(0)
    ax.plot(xs[:L], m, label=label, color=color); ax.fill_between(xs[:L], m - s, m + s, color=color, alpha=0.2)


def tab_curves():
    for N in (30, 50, 100):
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        for algo in ("qlearning", "sarsa"):
            fs = sorted(glob.glob(f"{R}/curves/tab_{algo}_N{N}_s*.npz"))
            if not fs: continue
            D = [np.load(f) for f in fs]
            for ax, key in zip(axs, ("ep_return", "ep_len", "ep_success")):
                curves = [roll(d[key]) for d in D]; band(ax, np.arange(1, len(curves[0]) + 1), curves, LAB[algo], COL[algo])
        for ax, t in zip(axs, ("Total reward per episode", "Moves per episode", "Success rate")):
            ax.set_title(f"{t} (training, rolling 100) - N={N}"); ax.set_xlabel("training episode"); ax.legend()
        plt.tight_layout(); plt.savefig(f"{P}/tabular_training_N{N}.png", dpi=130); plt.close()
    # Q-learning vs SARSA: greedy-policy moves vs BFS optimum
    if os.path.exists(f"{R}/tabular_eval_curves.csv"):
        ev = pd.read_csv(f"{R}/tabular_eval_curves.csv"); fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        for ax, N in zip(axs, (30, 50, 100)):
            for algo in ("qlearning", "sarsa"):
                d = ev[(ev.board == N) & (ev.algo == algo)]; g = d.groupby("episode").moves.agg(["mean", "std"]).fillna(0)
                ax.plot(g.index, g["mean"], color=COL[algo], label=LAB[algo]); ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=COL[algo], alpha=0.2)
            ax.axhline(bfs_optimal(canonical_board(N))[0][1], color="k", ls="--", label="BFS optimum"); ax.set_title(f"Q-Learning vs SARSA, N={N}")
            ax.set_xlabel("training episode"); ax.set_ylabel("moves of greedy policy"); ax.legend(); ax.set_ylim(0, None)
        plt.tight_layout(); plt.savefig(f"{P}/qlearning_vs_sarsa.png", dpi=130); plt.close()


def sb3_curves():
    if not os.path.isdir(f"{R}/sb3"): return
    for N in (30, 50, 100):
        fig, axs = plt.subplots(2, 3, figsize=(16, 8)); any_ = False
        for algo in ("dqn", "ppo", "a2c"):
            tr = [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/sb3/{algo}_N{N}_s*_train.csv"))]
            ev = [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/sb3/{algo}_N{N}_s*_eval.csv"))]
            if not tr: continue
            any_ = True
            for ax, key in zip(axs[0], ("return", "length", "success")):
                band(ax, np.arange(1, 10 ** 7), [roll(t[key].values) for t in tr], LAB[algo], COL[algo])
            for ax, key in zip(axs[1], ("success", "moves", "return")):
                band(ax, ev[0].step.values, [e[key].values for e in ev], LAB[algo], COL[algo])
        if not any_: plt.close(); continue
        for ax, t in zip(axs[0], ("Total reward / episode", "Moves / episode", "Success rate")):
            ax.set_title(f"{t} (training, rolling 100) N={N}"); ax.set_xlabel("training episode"); ax.legend()
        for ax, t in zip(axs[1], ("Greedy success", "Greedy moves", "Greedy return")):
            ax.set_title(f"{t} vs steps N={N}"); ax.set_xlabel("environment steps"); ax.legend()
        axs[1][1].axhline(bfs_optimal(canonical_board(N))[0][1], color="k", ls="--", label="BFS optimum")
        plt.tight_layout(); plt.savefig(f"{P}/dqn_ppo_a2c_N{N}.png", dpi=130); plt.close()
    if os.path.exists(f"{R}/sb3_summary.csv"):                      # learned vs BFS-optimal
        s = pd.read_csv(f"{R}/sb3_summary.csv"); fig, ax = plt.subplots(figsize=(8, 4.5)); w = 0.2
        for i, algo in enumerate(("dqn", "ppo", "a2c")):
            g = s[s.algo == algo].groupby("board").greedy_moves.agg(["mean", "std"]).reindex(["N30", "N50", "N100"])
            ax.bar(np.arange(3) + i * w, g["mean"], w, yerr=g["std"].fillna(0), label=LAB[algo], color=COL[algo])
        ax.bar(np.arange(3) + 3 * w, [bfs_optimal(canonical_board(N))[0][1] for N in (30, 50, 100)], w, label="BFS optimum", color="k")
        ax.set_xticks(np.arange(3) + 1.5 * w); ax.set_xticklabels(["N=30", "N=50", "N=100"]); ax.set_ylabel("moves (greedy policy)"); ax.legend()
        ax.set_title("Learned policy vs BFS optimum (mean ± std over seeds; failed runs count as step limit)")
        plt.tight_layout(); plt.savefig(f"{P}/learned_vs_bfs.png", dpi=130); plt.close()
    # Challenge 5: DQN vs tabular Q-learning vs environment steps
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, N in zip(axs, (30, 50, 100)):
        fs = sorted(glob.glob(f"{R}/curves/tab_qlearning_N{N}_s*.npz")); cur = []
        for f in fs:
            d = np.load(f); cs = np.cumsum(d["ep_len"]); ev = d["eval"]
            xs = np.array([cs[int(e) - 1] if e > 0 else 0 for e in ev[:, 0]]); cur.append((xs, ev[:, 2]))
        if cur:
            grid = np.linspace(0, max(c[0][-1] for c in cur), 100)
            ax.plot(grid, np.mean([np.interp(grid, x, y) for x, y in cur], 0), color=COL["qlearning"], label="tabular Q-Learning")
        ev = [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/sb3/dqn_N{N}_s*_eval.csv"))]
        if ev: band(ax, ev[0].step.values, [e.moves.values for e in ev], "DQN (SB3)", COL["dqn"])
        ax.axhline(bfs_optimal(canonical_board(N))[0][1], color="k", ls="--", label="BFS optimum"); ax.set_xscale("symlog"); ax.set_title(f"DQN vs tabular Q-Learning N={N}")
        ax.set_xlabel("environment steps"); ax.set_ylabel("greedy moves"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{P}/challenge5_dqn_vs_tabular.png", dpi=130); plt.close()


def misc():
    if os.path.exists(f"{R}/challenge6_reward_shaping.csv"):
        d = pd.read_csv(f"{R}/challenge6_reward_shaping.csv"); fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        for ax, N in zip(axs, (30, 50)):
            g = d[d.board == N].groupby("variant").agg(conv=("conv_episodes", "mean"), succ=("greedy_success", "mean"), moves=("greedy_moves", "mean"))
            g["conv"] = g["conv"].fillna(np.nan); ax.barh(g.index, g.moves, color="tab:gray"); ax.axvline(d[d.board == N].optimal_moves.iloc[0], color="k", ls="--")
            ax.set_title(f"Challenge 6: greedy moves after 3000 episodes, N={N} (dashed = BFS optimum)")
        plt.tight_layout(); plt.savefig(f"{P}/challenge6_reward_shaping.png", dpi=130); plt.close()
    if os.path.exists(f"{R}/challenge1_random_dice.csv"):
        d = pd.read_csv(f"{R}/challenge1_random_dice.csv"); d = d[d.seed >= 0]; fig, ax = plt.subplots(figsize=(6, 4))
        for N, g in d.groupby("board"):
            m = g.groupby("episodes").rmse_V.mean(); ax.plot(m.index, m.values, marker="o", label=f"N={N}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("episodes"); ax.set_ylabel("RMSE of TD(0) V vs exact"); ax.set_title("Challenge 1: random dice, TD(0) policy evaluation"); ax.legend()
        plt.tight_layout(); plt.savefig(f"{P}/challenge1_td0_error.png", dpi=130); plt.close()


if __name__ == "__main__":
    tab_curves(); sb3_curves(); misc(); print("plots written to", P)
