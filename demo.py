"""Section-8 demonstration (tabular agent, N=30): board, random-policy game, learning over episodes,
trained-policy game. Writes results/plots/demo_*.png and results/demo_transcripts.txt."""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from env import SnakesLaddersEnv, canonical_board, step_pos
from bfs_optimal import bfs_optimal
from tabular import greedy_policy, train_tabular

P = "results/plots"; os.makedirs(P, exist_ok=True)
N = 30; board = canonical_board(N); dist, best, opt_path = bfs_optimal(board)


def xy(sq):                                   # boustrophedon layout, 10 columns
    r, c = divmod(sq - 1, 10); c = c if r % 2 == 0 else 9 - c; return c + .5, r + .5


def draw(ax, path=None, title=""):
    for sq in range(1, N + 1):
        x, y = xy(sq); ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="#f4f4f4" if (sq % 2) else "white", ec="gray")); ax.text(x - .42, y + .32, sq, fontsize=7)
    for a, b in board.ladders.items(): ax.annotate("", xy(b), xy(a), arrowprops=dict(arrowstyle="->", color="green", lw=2))
    for a, b in board.snakes.items(): ax.annotate("", xy(b), xy(a), arrowprops=dict(arrowstyle="->", color="red", lw=2))
    if path:
        pts = np.array([xy(s) for s in path]); ax.plot(pts[:, 0], pts[:, 1], "o-", color="tab:blue", alpha=.8, ms=5)
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9)


def play(policy_fn, seed, max_steps=90):
    env = SnakesLaddersEnv(board=board, max_steps=max_steps); o, _ = env.reset(seed=seed); path, log, done, G = [1], [], False, 0
    while not done:
        a = policy_fn(int(o) + 1); o, r, te, tr, info = env.step(a); G += r; path.append(info["position"]); log.append(f"roll {info['dice']} -> square {info['position']} ({info['event']}, reward {r:+.0f})"); done = te or tr
    return path, log, G, te


rng = np.random.default_rng(0)
tx = []
path, log, G, ok = play(lambda s: int(rng.integers(6)), 1)
tx += [f"RANDOM POLICY (untrained): {len(path) - 1} moves, return {G:.0f}, reached goal={ok}", *log, ""]
snaps_at = (0, 20, 100, 500, 3000)
r = train_tabular(board, "qlearning", 3000, seed=0, opt_dist=dist, snapshots=snaps_at)
fig, axs = plt.subplots(3, 2, figsize=(12, 8)); axs = axs.ravel()
draw(axs[0], opt_path, "BFS shortest path (reference only, never given to the agent): %d moves" % dist[1])
for ax, e in zip(axs[1:], snaps_at):
    pol = greedy_policy(r["Q"] if e == 3000 else r["snapshots"][e]); p, _, G, ok = play(lambda s: int(pol[s]), 0)
    draw(ax, p, f"greedy policy after {e} episodes: {len(p) - 1} moves, goal={ok}, return {G:.0f}")
plt.tight_layout(); plt.savefig(f"{P}/demo_learning_montage.png", dpi=130); plt.close()
fig, ax = plt.subplots(figsize=(9, 3.2)); draw(ax, None, f"Board N={N}: green = ladders, red = snakes"); plt.savefig(f"{P}/demo_board.png", dpi=130); plt.close()
pol = greedy_policy(r["Q"]); path, log, G, ok = play(lambda s: int(pol[s]), 0)
tx += [f"TRAINED POLICY (Q-Learning, 3000 episodes): {len(path) - 1} moves, return {G:.0f}, reached goal={ok}  (BFS optimum {dist[1]} moves)", *log]
fig, ax = plt.subplots(figsize=(9, 3.2)); draw(ax, path, "Trained policy game"); plt.savefig(f"{P}/demo_trained_game.png", dpi=130); plt.close()
open("results/demo_transcripts.txt", "w").write("\n".join(tx))
print("\n".join(tx))
