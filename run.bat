@echo off
cd /d "%~dp0"
if "%1"=="--list" (
  .venv\Scripts\python -c "import sounddevice as sd; print(sd.query_devices())"
  exit /b
)
.venv\Scripts\python server.py %*
