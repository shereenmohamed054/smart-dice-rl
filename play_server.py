"""Playable board game UI. Boards, moves and rewards all come from env.py.
Put this file next to env.py, run `python play_server.py`, open http://localhost:8000
"""
import json, random
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from env import BOARD_SPECS, DEFAULT_REWARD, canonical_board, step_pos
from hparams import TAB_EPISODES
from tabular import greedy_policy, train_tabular

PAGE = Path(__file__).parent / "ui" / "play.html"
BOARDS = {n: canonical_board(n) for n in BOARD_SPECS}


@lru_cache(maxsize=None)
def policy(n, algo):
    """Train the project's own tabular agent on first use (a few seconds), then reuse it."""
    return greedy_policy(train_tabular(BOARDS[n], algo, TAB_EPISODES[n], seed=0)["Q"])


DEEP = ("dqn", "ppo", "a2c")


@lru_cache(maxsize=None)
def model(n, algo):
    """Load a model saved by train_sb3.py (needs stable-baselines3)."""
    path = Path(__file__).parent / "models" / f"{algo}_N{n}_s0.zip"
    if not path.exists():
        raise FileNotFoundError(f"No saved model models/{path.name}. Run: python train_sb3.py --seeds 0 --out results_demo")
    import stable_baselines3 as sb3                      # imported here so the game runs without it
    return getattr(sb3, algo.upper()).load(path, device="cpu")


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/board":
                b, r = BOARDS[int(q["n"])], DEFAULT_REWARD
                return self.send(dict(N=b.N, snakes=b.snakes, ladders=b.ladders, max_turns=3 * b.N,
                                      rewards=dict(goal=r.goal, ladder=r.ladder, normal=r.normal,
                                                   snake=r.snake, invalid=r.invalid)))
            if url.path == "/move":
                b, pos = BOARDS[int(q["n"])], int(q["pos"])
                agent = q.get("agent")
                if agent in ("qlearning", "sarsa"):
                    dice = int(policy(b.N, agent)[pos]) + 1
                elif agent in DEEP:
                    dice = int(model(b.N, agent).predict(pos - 1, deterministic=True)[0]) + 1
                else:                                                    # a person, or the untrained agent
                    dice = int(q.get("dice", 0)) or random.randint(1, 6)
                if not (1 <= pos < b.N and 1 <= dice <= 6):
                    raise ValueError("bad move")
                new, reward, done, event = step_pos(b, pos, dice)
                return self.send(dict(pos=new, dice=dice, reward=reward, done=done, event=event))
        except (FileNotFoundError, ImportError) as e:
            return self.send({"error": str(e)}, code=500)
        except (KeyError, ValueError):
            return self.send({"error": "bad request"}, code=400)
        self.send({"error": "not found"}, code=404)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Open http://localhost:8000  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
