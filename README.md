# smart-dice-rl
A  project that turns snakes and ladders into a decision problem: on every turn
the agent picks the die value (1 to 6). It learns only from rewards, and breadth-first
search is used just to check how close it gets to the shortest route.

## Features
- Gymnasium environment with boards of 30, 50 and 100 squares
- Q-Learning and SARSA written from scratch
- DQN, PPO and A2C using stable-baselines3
- Experiments on random dice, slippery dice, reward shaping and changing boards
- Browser game where you can play or watch an agent

## Play the game
    pip install -r requirements.txt
    python play_server.py
Then open http://localhost:8000.

DQN, PPO and A2C need saved models first:
    python train_sb3.py --seeds 0 --out results_demo
