#!/usr/bin/env bash
# Full pipeline. Add --smoke to train_sb3.py for a 2-minute check first.
set -e
pip install -r requirements.txt
python test_env.py                       # unit tests + gymnasium check_env
python experiments_tabular.py            # Q-Learning/SARSA, Challenge 1 & 6, graduate B & C (tabular)  (~2 min)
python train_sb3.py                      # DQN / PPO / A2C, 3 boards x 3 seeds (SB3)
python train_sb3.py --dynamic --algos dqn ppo --seeds 0 1 2   # dynamic boards (graduate C, deep)
python demo.py                           # section-8 demonstration figures
python make_plots.py                     # all PNGs in results/plots
python make_report.py                    # report.md (+ report.docx if pandoc is installed)
