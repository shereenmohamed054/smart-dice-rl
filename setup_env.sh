#!/usr/bin/env bash
# macOS / Linux: creates .venv and installs everything.  Run:  bash setup_env.sh
set -e
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python test_env.py
echo "Done. Activate later with: source .venv/bin/activate"
