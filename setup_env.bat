@echo off
cd /d "%~dp0"
echo Creating Python virtual environment (.venv)...
python -m venv .venv
if errorlevel 1 (
    echo ERROR: Python 3.10+ is required. Please install Python from python.org and check "Add Python to PATH".
    pause
    exit /b 1
)
echo Installing required packages...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\pip.exe install -r requirements.txt
echo.
echo Setup complete! You can now double-click run_app.bat to launch the web dashboard.
pause
