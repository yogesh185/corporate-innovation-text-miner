@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo Virtual environment not found. Running setup_env.bat first...
    call setup_env.bat
)
echo Starting Corporate Innovation Text Miner in your browser...
.venv\Scripts\streamlit.exe run app.py
pause
