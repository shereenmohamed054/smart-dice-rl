"""Unit tests / smoke test for env.py and bfs_optimal.py (run: python test_env.py)."""
import itertools, numpy as np
from env import *
from bfs_optimal import *

def test_rules():
    b = Board(30, {17: 4}, {3: 22})
    assert step_pos(b, 1, 2)[:3] == (22, 20, False)          # ladder
    assert step_pos(b, 11, 6)[:3] == (4, -20, False)         # snake
    assert step_pos(b, 1, 4)[:3] == (5, -1, False)           # normal
    assert step_pos(b, 28, 2)[:3] == (30, 100, True)         # goal
    assert step_pos(b, 28, 3)[:3] == (28, -10, False)        # invalid: stay, -10

def test_env_api():
    env = SnakesLaddersEnv(N=30, board_seed=1)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs) and env.action_space.n == 6
    done, n = False, 0
    while not done:
        obs, r, te, tr, info = env.step(env.action_space.sample(env.np_random) if not HAVE_GYMNASIUM else env.action_space.sample())
        assert env.observation_space.contains(obs); n += 1; done = te or tr
    assert n <= env.max_steps
    rnd = SnakesLaddersEnv(N=30, board_seed=1, dice_mode="random")
    assert rnd.action_space.n == 1
    dyn = SnakesLaddersEnv(board_pool=[make_board(30,3,3,s) for s in range(5)], obs_mode="board")
    o,_ = dyn.reset(seed=1); assert o.shape == (60,) and dyn.observation_space.contains(o)
    if HAVE_GYMNASIUM:
        from gymnasium.utils.env_checker import check_env
        check_env(SnakesLaddersEnv(N=30, board_seed=1)); print("gymnasium check_env passed")

def test_bfs_vs_bruteforce():
    for N,(S,L) in BOARD_SPECS.items():
        for seed in range(3):
            b = make_board(N,S,L,seed)
            dist,best,path = bfs_optimal(b)
            # brute-force Dijkstra-free check: replay path in env dynamics
            pos, n = 1, 0
            for s in range(len(path)-1):
                pos,_,term,_ = step_pos(b,pos,int(best[pos])); n+=1
            assert pos==N and n==dist[1], (N,seed,n,dist[1])
            V,pol,conv = optimal_return(b); assert conv
            # no policy beats BFS moves: random rollouts
            rng=np.random.default_rng(0)
            for _ in range(200):
                pos,n=1,0
                while pos!=N and n<10*N:
                    pos=step_pos(b,pos,int(rng.integers(1,7)))[0]; n+=1
                if pos==N: assert n>=dist[1]

def test_stochastic_exact_vs_mc():
    b = make_board(30,3,3,0); rng=np.random.default_rng(0)
    env = SnakesLaddersEnv(board=b, dice_mode="random", max_steps=10**6)
    lens=[]
    for ep in range(4000):
        env.reset(seed=ep); done=False; n=0
        while not done:
            _,_,te,tr,_=env.step(0); n+=1; done=te or tr
        lens.append(n)
    _,T = random_dice_td_truth(b)
    print("exact E[rolls]=%.2f  MC=%.2f+-%.2f"%(T[1],np.mean(lens),np.std(lens)/np.sqrt(len(lens))))
    assert abs(T[1]-np.mean(lens)) < 4*np.std(lens)/np.sqrt(len(lens))

if __name__=="__main__":
    test_rules(); test_env_api(); test_bfs_vs_bruteforce(); test_stochastic_exact_vs_mc()
    print("all tests passed (HAVE_GYMNASIUM=%s)"%HAVE_GYMNASIUM)
