"""Classical planning baselines (used ONLY for evaluation / validity checks, never given to the agent).

 * bfs_optimal        : minimum number of dice rolls from every square (BFS on the reversed graph)
 * optimal_return     : maximum undiscounted return under the reward function (Bellman-Ford style
                        value iteration; detects positive-reward cycles -> unbounded return)
 * exact solvers for the stochastic variants (random dice / slippery dice) via linear algebra and
   value iteration, used as ground truth for the RL results.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from env import DEFAULT_REWARD, Board, transition_tables

INF = 10 ** 9


def bfs_optimal(board: Board):
    """Returns (dist, best_action, path). dist[s] = min #rolls to reach N from s (INF if impossible),
    best_action[s] in 1..6 is a dice value that starts a shortest path, path = squares from 1."""
    N = board.N
    NEXT, _, _ = transition_tables(board)
    rev = [[] for _ in range(N + 1)]
    for s in range(1, N):
        for d in range(1, 7):
            if s + d <= N:                      # valid moves only
                rev[NEXT[s, d]].append(s)
    dist = np.full(N + 1, INF, dtype=np.int64)
    dist[N] = 0
    q = deque([N])
    while q:
        u = q.popleft()
        for s in rev[u]:
            if dist[s] == INF:
                dist[s] = dist[u] + 1
                q.append(s)
    best = np.zeros(N + 1, dtype=np.int64)
    for s in range(1, N):
        cands = [d for d in range(1, 7) if s + d <= N and dist[NEXT[s, d]] == dist[s] - 1]
        best[s] = cands[0] if cands else 0
    path, s = [1], 1
    while s != N and dist[1] < INF:
        s = int(NEXT[s, best[s]])
        path.append(s)
    return dist, best, path


def optimal_return(board: Board, rw=DEFAULT_REWARD, max_sweeps=None, step_eps=1e-6):
    """Max undiscounted return V*(s) via value iteration (Bellman-Ford style).
    A tiny per-step cost (step_eps) breaks ties in favour of fewer moves: with the default rewards
    a ladder (+20) followed by a snake (-20) is a ZERO-return cycle, so without it argmax can pick
    the loop. Returns (V, policy, converged); converged=False <=> a positive-return cycle exists."""
    N = board.N
    NEXT, REW, _ = transition_tables(board, rw)
    REW = REW - step_eps
    V = np.full(N + 1, -1e9)
    V[N] = 0.0
    sweeps = max_sweeps or (N + 5)
    converged = False
    for _ in range(sweeps):
        Vn = V.copy()
        for s in range(1, N):
            Vn[s] = max(REW[s, d] + V[NEXT[s, d]] for d in range(1, 7))
        if np.allclose(Vn, V, atol=1e-12):
            converged = True
            break
        V = Vn
    pol = np.zeros(N + 1, dtype=np.int64)
    for s in range(1, N):
        pol[s] = 1 + int(np.argmax([REW[s, d] + V[NEXT[s, d]] for d in range(1, 7)]))
    return np.round(V, 3), pol, converged


def board_is_valid(board: Board) -> bool:
    """Goal reachable from every square AND no positive-reward cycle under the default rewards."""
    dist, _, _ = bfs_optimal(board)
    if (dist[1:] >= INF).any():
        return False
    _, _, conv = optimal_return(board)
    return conv


# ---------------------------------------------------------------- exact solvers for stochastic variants
def dice_probs(action_dice: int | None, slip: float):
    """Distribution over actual dice values (index 1..6)."""
    p = np.full(7, slip / 6.0)
    p[0] = 0
    if action_dice is None:           # pure random dice
        p[1:] = 1 / 6
    else:
        p[action_dice] += 1 - slip
    return p


def policy_chain(board: Board, policy, slip=0.0, rw=DEFAULT_REWARD):
    """Transition matrix P (N+1 x N+1), expected one-step reward r (N+1,), for a deterministic
    policy over dice values (policy[s] in 1..6) or policy=None for random dice. Goal is absorbing."""
    N = board.N
    NEXT, REW, _ = transition_tables(board, rw)
    P = np.zeros((N + 1, N + 1))
    r = np.zeros(N + 1)
    for s in range(1, N):
        pr = dice_probs(None if policy is None else int(policy[s]), slip if policy is not None else 0.0)
        for d in range(1, 7):
            P[s, NEXT[s, d]] += pr[d]
            r[s] += pr[d] * REW[s, d]
    P[N, N] = 1.0
    return P, r


def exact_policy_stats(board: Board, policy, slip=0.0, max_steps=None, rw=DEFAULT_REWARD, gamma=1.0):
    """Exact (no sampling) metrics from the start square for a fixed policy:
    expected number of rolls to finish, P(finish within max_steps), expected return (truncated at max_steps)."""
    N = board.N
    max_steps = max_steps or 3 * N
    P, r = policy_chain(board, policy, slip, rw)
    # expected rolls to reach goal: solve (I - Q) T = 1 on transient states
    Q = P[1:N, 1:N]
    try:
        T = np.linalg.solve(np.eye(N - 1) - Q, np.ones(N - 1))
        exp_rolls = float(T[0])
    except np.linalg.LinAlgError:
        exp_rolls = float("inf")
    # finite horizon DP: probability mass at each state, accumulate return and absorption
    dist = np.zeros(N + 1)
    dist[1] = 1.0
    p_win, ret = 0.0, 0.0
    for t in range(max_steps):
        ret += (gamma ** t) * float(dist[1:N] @ r[1:N])
        nd = dist @ P
        p_win += nd[N] - dist[N]
        dist = nd
    return {"exp_rolls": exp_rolls, "p_win": float(p_win), "exp_return": float(ret)}


def value_iteration_slip(board: Board, slip, gamma=0.99, rw=DEFAULT_REWARD, tol=1e-10):
    """Optimal Q/V/policy for the slippery-dice MDP (maximise expected discounted return)."""
    N = board.N
    NEXT, REW, TERM = transition_tables(board, rw)
    V = np.zeros(N + 1)
    for _ in range(100000):
        Q = np.zeros((N + 1, 7))
        for s in range(1, N):
            for a in range(1, 7):
                pr = dice_probs(a, slip)
                Q[s, a] = sum(pr[d] * (REW[s, d] + (0 if TERM[s, d] else gamma * V[NEXT[s, d]]))
                              for d in range(1, 7))
        Vn = np.zeros(N + 1)
        Vn[1:N] = Q[1:N, 1:].max(axis=1)
        if np.abs(Vn - V).max() < tol:
            V = Vn
            break
        V = Vn
    pol = np.zeros(N + 1, dtype=np.int64)
    pol[1:N] = 1 + Q[1:N, 1:].argmax(axis=1)
    return Q, V, pol


def random_dice_td_truth(board: Board, rw=DEFAULT_REWARD, gamma=0.99):
    """Exact V^pi (discounted return) and expected rolls-to-go for the random-dice MRP."""
    N = board.N
    NEXT, REW, TERM = transition_tables(board, rw)
    A = np.eye(N - 1)
    b = np.zeros(N - 1)
    for s in range(1, N):
        for d in range(1, 7):
            b[s - 1] += REW[s, d] / 6
            if not TERM[s, d]:
                A[s - 1, NEXT[s, d] - 1] -= gamma / 6
    V = np.zeros(N + 1)
    V[1:N] = np.linalg.solve(A, b)
    P, _ = policy_chain(board, None)
    T = np.zeros(N + 1)
    T[1:N] = np.linalg.solve(np.eye(N - 1) - P[1:N, 1:N], np.ones(N - 1))
    return V, T
