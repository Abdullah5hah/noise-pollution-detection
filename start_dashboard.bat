@echo off
rem Double-click to start the dashboard. Close this window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The .venv folder is missing. Follow "Setup" in README.md first.
    pause
    exit /b 1
)
start "" /b cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8000"
".venv\Scripts\python.exe" -m noise_ai.server
pause
