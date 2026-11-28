@echo off
title Offline Voice Studio
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo Starting Offline Voice Studio on http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
"%PY%" -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
