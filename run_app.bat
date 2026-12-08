@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Running setup_env.bat first...
    call setup_env.bat
)
echo Starting Corporate Innovation Text Miner at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
pause
