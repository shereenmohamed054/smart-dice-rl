"""Tabular Q-Learning and SARSA from scratch (epsilon-greedy with decaying epsilon).

Uses the transition tables built from env.step_pos (single source of truth for the dynamics).
Q-Learning (off-policy):  Q(s,a) += alpha [ r + gamma max_a' Q(s',a') - Q(s,a) ]
SARSA      (on-policy):   Q(s,a) += alpha [ r + gamma Q(s',a')       - Q(s,a) ]   (a' ~ eps-greedy)
Truncation at the step limit is NOT treated as terminal (we still bootstrap), only the goal is.
"""
from __future__ import annotations

import random

import numpy as np

from env import DEFAULT_REWARD, Board, transition_tables


def greedy_policy(Q):
    """argmax over actions (index 0..5) with first-index tie-break -> array indexed by square (row 0 unused)."""
    return np.argmax(Q, axis=1)


def rollout_policy(NEXT, REW, TERM, policy, start=1, max_steps=100):
    """Deterministic rollout of policy[s] in 0..5 (dice = a+1). Returns (success, moves, return)."""
    pos, ret = start, 0.0
    N = NEXT.shape[0] - 1
    for t in range(1, max_steps + 1):
        d = int(policy[pos]) + 1
        ret += REW[pos, d]
        pos = NEXT[pos, d]
        if pos == N:
            return True, t, ret
    return False, max_steps, ret


def all_start_stats(NEXT, REW, TERM, policy, max_steps, opt_dist):
    """Greedy policy from every non-goal square: success fraction and mean moves/optimal ratio on successes."""
    N = NEXT.shape[0] - 1
    succ, ratios = 0, []
    for s in range(1, N):
        ok, m, _ = rollout_policy(NEXT, REW, TERM, policy, s, max_steps)
        succ += ok
        if ok and opt_dist[s] > 0:
            ratios.append(m / opt_dist[s])
    return succ / (N - 1), (float(np.mean(ratios)) if ratios else float("nan"))


def train_tabular(board: Board, algo: str, episodes: int, seed: int, rw=DEFAULT_REWARD,
                  alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05, eps_decay_frac=0.6,
                  eps_constant=None, max_steps=None, eval_every=None, opt_moves=None, slip=0.0,
                  opt_dist=None, snapshots=(), Q0=None):
    """Returns dict with per-episode arrays, periodic greedy-evaluation checkpoints and final Q.

    epsilon schedule: exponential decay eps_e = max(eps_end, eps_start * k**e) with k chosen so that
    eps reaches eps_end after eps_decay_frac * episodes (or constant eps if eps_constant is given)."""
    assert algo in ("qlearning", "sarsa")
    N = board.N
    max_steps = max_steps or 3 * N
    NEXT, REW, TERM = transition_tables(board, rw)
    nxt = NEXT.tolist(); rew = REW.tolist(); term = TERM.tolist()
    rng = random.Random(seed)
    Q = [[0.0] * 6 for _ in range(N + 1)] if Q0 is None else [list(map(float, r)) for r in Q0]
    k = (eps_end / eps_start) ** (1.0 / max(1, eps_decay_frac * episodes))
    eval_every = eval_every or max(1, episodes // 100)

    def pick(s, eps):
        row = Q[s]
        if rng.random() < eps:
            return rng.randrange(6)
        m = max(row)
        best = [i for i in range(6) if row[i] == m]
        return best[0] if len(best) == 1 else rng.choice(best)

    ep_ret, ep_len, ep_succ = [], [], []
    ev = []   # checkpoints: (episode, greedy_success, greedy_moves, greedy_return, allstart_succ, allstart_ratio)
    snaps = {}
    for e in range(episodes + 1):
        if e in snapshots:
            snaps[e] = np.array(Q)
        if e % eval_every == 0 or e == episodes:
            pol = greedy_policy(np.array(Q))
            ok, m, r = rollout_policy(NEXT, REW, TERM, pol, 1, max_steps)
            a_s, a_r = all_start_stats(NEXT, REW, TERM, pol, max_steps, opt_dist) if opt_dist is not None else (np.nan, np.nan)
            ev.append((e, float(ok), m, r, a_s, a_r))
        if e == episodes:
            break
        eps = eps_constant if eps_constant is not None else max(eps_end, eps_start * k ** e)
        s, G, done = 1, 0.0, False
        a = pick(s, eps)
        for t in range(1, max_steps + 1):
            d = a + 1
            if slip and rng.random() < slip:
                d = rng.randint(1, 6)
            s2, r, te = nxt[s][d], rew[s][d], term[s][d]
            G += r
            a2 = pick(s2, eps)
            if algo == "qlearning":
                target = r + (0.0 if te else gamma * max(Q[s2]))
            else:
                target = r + (0.0 if te else gamma * Q[s2][a2])
            Q[s][a] += alpha * (target - Q[s][a])
            s, a = s2, a2
            if te:
                break
        ep_ret.append(G); ep_len.append(t); ep_succ.append(1.0 if te else 0.0)
    return {"ep_return": np.array(ep_ret), "ep_len": np.array(ep_len), "ep_success": np.array(ep_succ),
            "eval": np.array(ev), "Q": np.array(Q), "snapshots": snaps}


def stochastic_eval(board, Q, n_eps=100, eps=0.05, seed=0, rw=DEFAULT_REWARD, max_steps=None, slip=0.0):
    """100 separate eps-greedy games (eps=0.05) -> success rate, mean moves (all games), mean return."""
    N = board.N
    max_steps = max_steps or 3 * N
    NEXT, REW, TERM = transition_tables(board, rw)
    rng = np.random.default_rng(seed)
    pol = greedy_policy(Q)
    succ, moves, rets = [], [], []
    for _ in range(n_eps):
        s, G, ok = 1, 0.0, False
        for t in range(1, max_steps + 1):
            a = int(rng.integers(6)) if rng.random() < eps else int(pol[s])
            d = a + 1 if not (slip and rng.random() < slip) else int(rng.integers(1, 7))
            G += REW[s, d]; s = NEXT[s, d]
            if s == N:
                ok = True
                break
        succ.append(ok); moves.append(t); rets.append(G)
    return float(np.mean(succ)), float(np.mean(moves)), float(np.mean(rets))


def converged_episode(ev, opt_moves, tol=0.10):
    """Convergence criterion (documented in the report): FIRST evaluation checkpoint from which the greedy
    policy (played from square 1) reaches the goal in <= (1+tol)*BFS-optimal moves at this and EVERY later
    checkpoint.  ev rows = (episode, success, moves, return, ...).  Returns None if never."""
    ok = (ev[:, 1] > 0) & (ev[:, 2] <= (1 + tol) * opt_moves)
    for i in range(len(ok)):
        if ok[i:].all():
            return int(ev[i, 0])
    return None
