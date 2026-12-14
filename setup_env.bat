@echo off
REM Windows: creates .venv and installs everything. Run in VS Code terminal (cmd or PowerShell):  setup_env.bat
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python test_env.py
echo.
echo Done. In VS Code press Ctrl+Shift+P, choose "Python: Select Interpreter", pick .venv. Next: python train_sb3.py --boards 30 --seeds 0 --smoke
