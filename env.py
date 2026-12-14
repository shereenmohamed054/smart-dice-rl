"""Smart Dice Board Game (snakes & ladders) as a Gymnasium environment.

Conventions (documented in the report, section "MDP formulation"):
  * Squares 1..N.  Start = 1, goal = N.  Observation = Discrete(N) holding (square - 1).
  * Action = Discrete(6); action a means "roll the die value a+1" (agent chooses the dice).
  * Transition (docx 3D): target = pos + dice.
        - target > N  -> INVALID MOVE RULE: the move is rejected, the agent STAYS in place,
                         reward = -10, the step still counts (one turn is used).
        - snake head / ladder foot at target -> jump applied immediately.
        - target == N -> goal, terminated=True.
  * Rewards: goal +100, ladder +20, normal -1, snake -20, invalid -10.
  * Episode ends at the goal (terminated) or after `max_steps` turns (truncated).
  * dice_mode="random": the environment rolls the die; the action space collapses to
    Discrete(1) (a single "roll" action) -> the process is a Markov reward process.
  * slip=p: with probability p the chosen die value is replaced by a uniform random one.

If gymnasium is not installed a minimal API-compatible shim is used (reset/step signatures,
Discrete/Box spaces) so the same code runs; with gymnasium installed the real classes are used.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

try:  # real Gymnasium if available
    import gymnasium as gym
    from gymnasium import spaces
    HAVE_GYMNASIUM = True
except ImportError:  # minimal shim with the same API surface we use
    HAVE_GYMNASIUM = False

    class _Discrete:
        def __init__(self, n):
            self.n = int(n)
            self.shape = ()
            self.dtype = np.int64

        def sample(self, rng=None):
            rng = rng or np.random.default_rng()
            return int(rng.integers(self.n))

        def contains(self, x):
            return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

    class _Box:
        def __init__(self, low, high, shape, dtype=np.float32):
            self.low, self.high, self.shape, self.dtype = low, high, tuple(shape), dtype

        def contains(self, x):
            x = np.asarray(x)
            return x.shape == self.shape and np.all(x >= self.low) and np.all(x <= self.high)

    class spaces:  # noqa: N801
        Discrete = _Discrete
        Box = _Box

    class _Env:
        metadata: dict = {}

        def reset(self, *, seed=None, options=None):
            if seed is not None or not hasattr(self, "np_random"):
                self.np_random = np.random.default_rng(seed)

    class gym:  # noqa: N801
        Env = _Env


# ----------------------------------------------------------------------------- rewards
@dataclass(frozen=True)
class RewardCfg:
    goal: float = 100.0
    ladder: float = 20.0
    normal: float = -1.0
    snake: float = -20.0
    invalid: float = -10.0
    potential_coef: float = 0.0   # potential-based shaping  F = c*(phi(s')-gamma*phi(s)), phi=pos/N
    progress_coef: float = 0.0    # NON-potential shaping: + c * (new_pos - old_pos)/N per move
    gamma_shape: float = 0.99


DEFAULT_REWARD = RewardCfg()


# ----------------------------------------------------------------------------- board
class Board:
    """Immutable-ish description of a board: size, snakes (head->tail), ladders (foot->top)."""

    def __init__(self, N, snakes, ladders):
        self.N = int(N)
        self.snakes = dict(snakes)
        self.ladders = dict(ladders)
        self.jumps = {**self.snakes, **self.ladders}

    def land(self, sq):
        return self.jumps.get(sq, sq)

    def __repr__(self):
        return f"Board(N={self.N}, snakes={self.snakes}, ladders={self.ladders})"


def step_pos(board: Board, pos: int, dice: int, rw: RewardCfg = DEFAULT_REWARD):
    """Single source of truth for the dynamics. Returns (new_pos, reward, terminated, event)."""
    N = board.N
    target = pos + dice
    if target > N:                        # invalid move: reject, stay, -10
        return pos, rw.invalid, False, "invalid"
    if target == N:
        new, r, term, ev = N, rw.goal, True, "goal"
    elif target in board.ladders:
        new, r, term, ev = board.ladders[target], rw.ladder, False, "ladder"
    elif target in board.snakes:
        new, r, term, ev = board.snakes[target], rw.snake, False, "snake"
    else:
        new, r, term, ev = target, rw.normal, False, "normal"
    if rw.potential_coef:                 # policy-invariant shaping (Ng et al. 1999), phi(terminal)=0
        phi_new = 0.0 if term else new / N
        r += rw.potential_coef * (rw.gamma_shape * phi_new - pos / N)
    if rw.progress_coef:                  # naive, non-potential "reward progress" shaping
        r += rw.progress_coef * (new - pos) / N
    return new, r, term, ev


def transition_tables(board: Board, rw: RewardCfg = DEFAULT_REWARD):
    """NEXT[p,d], REW[p,d], TERM[p,d] for p in 1..N, d in 1..6 (index 0 unused)."""
    N = board.N
    NEXT = np.zeros((N + 1, 7), dtype=np.int64)
    REW = np.zeros((N + 1, 7), dtype=np.float64)
    TERM = np.zeros((N + 1, 7), dtype=bool)
    for p in range(1, N + 1):
        for d in range(1, 7):
            if p == N:
                NEXT[p, d] = N
                continue
            n, r, t, _ = step_pos(board, p, d, rw)
            NEXT[p, d], REW[p, d], TERM[p, d] = n, r, t
    return NEXT, REW, TERM


BOARD_SPECS = {30: (3, 3), 50: (5, 5), 100: (8, 8)}   # N -> (snakes, ladders)  (docx section 6)


def make_board(N, n_snakes, n_ladders, seed, require_valid=True, max_tries=5000) -> Board:
    """Random board. Constraints: all endpoints distinct and in [2, N-1]; ladders go up and
    snakes go down by min_len..N//3, ladders up by min_len..N//5 (min_len=max(3,N//10)); no chains. With require_valid the board must also be
    'proper' for the default rewards: the goal is reachable from every square and there is no
    positive-reward cycle (otherwise 'optimal return' is unbounded, see bfs_optimal.py)."""
    from bfs_optimal import board_is_valid
    rng = np.random.default_rng(seed)
    min_len = max(3, N // 10)
    max_lad, max_snk = max(min_len, N // 5), max(min_len, N // 3)   # keep jumps moderate (no 1->96 shortcuts)
    for _ in range(max_tries):
        used, snakes, ladders, ok = set(), {}, {}, True

        def draw(lo_len, hi_len, up):
            for _ in range(200):
                length = int(rng.integers(lo_len, hi_len + 1))
                a = int(rng.integers(2, N - length + 1))      # lower endpoint a, upper a+length (<= N-1)
                lo, hi = a, a + length
                if hi <= N - 1 and lo not in used and hi not in used:
                    used.update((lo, hi))
                    return (lo, hi)
            return None

        for _s in range(n_snakes):
            e = draw(min_len, max_snk, False)
            ok &= e is not None
            if e: snakes[e[1]] = e[0]
        for _l in range(n_ladders):
            e = draw(min_len, max_lad, True)
            ok &= e is not None
            if e: ladders[e[0]] = e[1]
        if not ok:
            continue
        board = Board(N, snakes, ladders)
        if not require_valid or board_is_valid(board):
            return board
    raise RuntimeError("could not generate a valid board")


# ----------------------------------------------------------------------------- features
def board_features(board: Board) -> np.ndarray:
    """(N,) landing displacement of every square, /N. Used as 'board observation' for dynamic boards."""
    f = np.zeros(board.N, dtype=np.float32)
    for s, d in board.jumps.items():
        f[s - 1] = (d - s) / board.N
    return f


# ----------------------------------------------------------------------------- environment
class SnakesLaddersEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, board: Board | None = None, N=30, n_snakes=3, n_ladders=3, board_seed=0,
                 max_steps=None, reward: RewardCfg = DEFAULT_REWARD, dice_mode="choose",
                 slip=0.0, obs_mode="position", board_pool=None, render_mode=None):
        super().__init__()
        assert dice_mode in ("choose", "random") and obs_mode in ("position", "board")
        self.board_pool = board_pool          # list of boards -> dynamic board (new one each reset)
        self.board = board or (board_pool[0] if board_pool else make_board(N, n_snakes, n_ladders, board_seed))
        self.N = self.board.N
        self.max_steps = max_steps or 3 * self.N
        self.reward_cfg, self.dice_mode, self.slip = reward, dice_mode, slip
        self.obs_mode, self.render_mode = obs_mode, render_mode
        self.action_space = spaces.Discrete(6 if dice_mode == "choose" else 1)
        if obs_mode == "position":
            self.observation_space = spaces.Discrete(self.N)
        else:                                  # one-hot position + board displacement vector
            self.observation_space = spaces.Box(-1.0, 1.0, (2 * self.N,), np.float32)
        self.pos, self.t = 1, 0

    # -- helpers
    def _obs(self):
        if self.obs_mode == "position":
            return np.int64(self.pos - 1)
        o = np.zeros(2 * self.N, dtype=np.float32)
        o[self.pos - 1] = 1.0
        o[self.N:] = board_features(self.board)
        return o

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.board_pool is not None:
            self.board = self.board_pool[int(self.np_random.integers(len(self.board_pool)))]
        self.pos, self.t = 1, 0
        return self._obs(), {"position": 1}

    def step(self, action):
        assert self.action_space.contains(action), f"invalid action {action}"
        dice = int(action) + 1 if self.dice_mode == "choose" else int(self.np_random.integers(1, 7))
        if self.dice_mode == "choose" and self.slip > 0 and self.np_random.random() < self.slip:
            dice = int(self.np_random.integers(1, 7))
        self.pos, reward, terminated, event = step_pos(self.board, self.pos, dice, self.reward_cfg)
        self.t += 1
        truncated = (not terminated) and self.t >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, {
            "position": self.pos, "dice": dice, "event": event, "invalid": event == "invalid"}

    def render(self):
        rows = []
        for r in range((self.N + 9) // 10):
            row = []
            for c in range(10):
                sq = r * 10 + c + 1
                if sq > self.N:
                    break
                tag = "*" if sq == self.pos else " "
                j = self.board.jumps.get(sq)
                row.append(f"{tag}{sq:3d}" + (f"->{j:<3d}" if j else "     "))
            rows.append(" ".join(row))
        return "\n".join(rows)


CANONICAL_SEEDS = {30: 0, 50: 0, 100: 0}   # fixed board layouts used in all main experiments


def canonical_board(N: int) -> Board:
    S, L = BOARD_SPECS[N]
    return make_board(N, S, L, CANONICAL_SEEDS[N])
