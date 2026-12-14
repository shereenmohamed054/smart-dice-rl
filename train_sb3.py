"""DQN vs PPO vs A2C with stable-baselines3 on the Smart Dice Board Game.

Requires stable-baselines3, torch and gymnasium (see requirements.txt).
Run:   pip install -r requirements.txt
       python train_sb3.py                       # 3 boards x 3 algos x 3 seeds -> results/sb3/
       python train_sb3.py --boards 30 --seeds 0 --smoke   # quick smoke test (2k steps)
       python train_sb3.py --dynamic             # dynamic-board experiment (graduate extension C)

Outputs (per run) in results/sb3/:  <algo>_N<N>_s<seed>_eval.csv  (greedy-eval checkpoints)
                                    <algo>_N<N>_s<seed>_train.csv (every training episode)
and results/sb3_summary.csv (one row per run).
The shortest path (BFS) is used ONLY to score the policy, never given to the agent.
"""
import argparse, os, time
import numpy as np, pandas as pd
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed

from bfs_optimal import bfs_optimal
from env import BOARD_SPECS, SnakesLaddersEnv, canonical_board, make_board, transition_tables
from hparams import EVAL_EVERY, HP, N_ENVS, POLICY_KWARGS, SEEDS_DEEP, STEPS
from tabular import all_start_stats, converged_episode, rollout_policy

ALGOS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}


class EvalLog(BaseCallback):
    """Logs training episodes and, every `every` steps, the greedy policy's play from square 1."""

    def __init__(self, evaluators, every, obs_mode):
        super().__init__()
        self.ev, self.every, self.obs_mode = evaluators, every, obs_mode
        self.rows, self.train, self.next_eval = [], [], 0
        self.G = None

    def _policy(self, board):
        N = board.N
        if self.obs_mode == "position":
            obs = np.arange(N)
        else:
            from env import board_features
            obs = np.zeros((N, 2 * N), np.float32); obs[np.arange(N), np.arange(N)] = 1; obs[:, N:] = board_features(board)
        pol = np.zeros(N + 1, dtype=np.int64)
        pol[1:] = self.model.predict(obs, deterministic=True)[0]
        return pol

    def evaluate(self):
        res = []
        for board, NEXT, REW, TERM, dist in self.ev:
            pol = self._policy(board)
            ok, m, r = rollout_policy(NEXT, REW, TERM, pol, 1, 3 * board.N)
            a_s, a_r = all_start_stats(NEXT, REW, TERM, pol, 3 * board.N, dist)
            res.append((float(ok), m, r, a_s, a_r, float(ok and m <= 1.1 * dist[1])))
        self.rows.append((self.num_timesteps, len(self.train), *np.mean(res, axis=0)))

    def _on_step(self):
        n = len(self.locals["rewards"])
        if self.G is None:
            self.G, self.L = np.zeros(n), np.zeros(n, dtype=int)
        self.G += self.locals["rewards"]; self.L += 1
        for i, done in enumerate(self.locals["dones"]):
            if done:
                self.train.append((self.num_timesteps, self.G[i], self.L[i], float(self.locals["infos"][i].get("event") == "goal")))
                self.G[i], self.L[i] = 0, 0
        if self.num_timesteps >= self.next_eval:
            self.evaluate(); self.next_eval += self.every
        return True


def make_evaluators(boards):
    out = []
    for b in boards:
        NEXT, REW, TERM = transition_tables(b)
        out.append((b, NEXT, REW, TERM, bfs_optimal(b)[0]))
    return out


def run_one(algo, N, seed, steps, board, eval_boards, obs_mode, tag, outdir):
    set_random_seed(seed)
    if obs_mode == "board":
        pool = board  # list of boards
        env_fn = lambda: SnakesLaddersEnv(board_pool=pool, obs_mode="board")
    else:
        env_fn = lambda: SnakesLaddersEnv(board=board)
    venv = make_vec_env(env_fn, n_envs=N_ENVS[algo], seed=seed)
    model = ALGOS[algo]("MlpPolicy", venv, seed=seed, verbose=0, policy_kwargs=POLICY_KWARGS, **HP[algo])
    cb = EvalLog(make_evaluators(eval_boards), EVAL_EVERY[N], obs_mode)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb)
    cb.evaluate()
    ev = pd.DataFrame(cb.rows, columns=["step", "episodes", "success", "moves", "return", "allstart_success", "allstart_ratio", "within10"])
    tr = pd.DataFrame(cb.train, columns=["step", "return", "length", "success"])
    ev.to_csv(f"{outdir}/{algo}_{tag}_s{seed}_eval.csv", index=False)
    tr.to_csv(f"{outdir}/{algo}_{tag}_s{seed}_train.csv", index=False)
    # convergence: first checkpoint from which greedy play stays within 10% of the BFS optimum
    opt = float(np.mean([e[4][1] for e in cb.ev]))
    ok = ev["within10"].values >= (1.0 if len(eval_boards) == 1 else 0.0)
    conv = next((int(ev.step[i]) for i in range(len(ok)) if ok[i:].all()), None) if len(eval_boards) == 1 else None
    conv_ep = None if conv is None else int(ev.episodes[ev.step == conv].iloc[0])
    return ev, tr, conv, conv_ep, time.time() - t0, model


def stochastic_games(model, board, obs_mode, n=100):
    env = SnakesLaddersEnv(board=board) if obs_mode == "position" else SnakesLaddersEnv(board_pool=[board], obs_mode="board")
    wins, moves, rets = [], [], []
    for g in range(n):
        o, _ = env.reset(seed=10_000 + g); done, G, t = False, 0.0, 0
        while not done:
            a, _ = model.predict(int(o) if obs_mode == "position" else o, deterministic=False)   # SB3 wants int, not np.int64, for one Discrete obs
            o, r, te, tr, info = env.step(int(a)); G += r; t += 1; done = te or tr
        wins.append(float(te)); moves.append(t); rets.append(G)
    return np.mean(wins), np.mean(moves), np.mean(rets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", type=int, nargs="+", default=[30, 50, 100])
    ap.add_argument("--algos", nargs="+", default=["dqn", "ppo", "a2c"])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEEP)
    ap.add_argument("--steps-scale", type=float, default=1.0, help="multiply the budgets in hparams.STEPS")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dynamic", action="store_true", help="train on a pool of random N=30 boards, test on unseen boards")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    outdir = f"{a.out}/sb3"; os.makedirs(outdir, exist_ok=True)
    summ = []
    for N in ([30] if a.dynamic else a.boards):
        steps = 2000 if a.smoke else int(STEPS[N] * a.steps_scale * (3 if a.dynamic else 1))
        if a.dynamic:
            train_pool = [make_board(30, 3, 3, 1000 + i) for i in range(500)]
            test_boards = [make_board(30, 3, 3, 5000 + i) for i in range(50)]
            board, eval_boards, obs_mode, tag = train_pool, test_boards, "board", "dynamic30"
        else:
            board = canonical_board(N); eval_boards = [board]; obs_mode, tag = "position", f"N{N}"
        for algo in a.algos:
            for seed in a.seeds:
                ev, tr, conv, conv_ep, secs, model = run_one(algo, N, seed, steps, board, eval_boards, obs_mode, tag, outdir)
                if not a.smoke:                     # keep the trained model so the game UI can load it
                    os.makedirs("models", exist_ok=True)
                    model.save(f"models/{algo}_{tag}_s{seed}")
                sw, sm, sr = stochastic_games(model, eval_boards[0], obs_mode)
                last = ev.iloc[-1]
                summ.append(dict(board=tag, algo=algo, seed=seed, steps=steps, greedy_success=last.success, greedy_moves=last.moves,
                                 greedy_return=last["return"], allstart_success=last.allstart_success, within10=last.within10,
                                 conv_steps=conv, conv_episodes=conv_ep, stoch_success=sw, stoch_moves=sm, stoch_return=sr, seconds=secs))
                print(summ[-1], flush=True)
                pd.DataFrame(summ).to_csv(f"{a.out}/sb3_summary{'_dynamic' if a.dynamic else ''}.csv", index=False)


if __name__ == "__main__":
    main()
