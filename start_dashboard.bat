@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u -m shorts ui --host 127.0.0.1 --port 8765
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -u -m shorts ui --host 127.0.0.1 --port 8765
) else (
    python -u -m shorts ui --host 127.0.0.1 --port 8765
)

if errorlevel 1 (
    echo.
    echo Dashboard stopped with an error. Check the message above.
    pause
)
