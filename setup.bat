@echo off
REM 설치 (Windows).  필요: Python 3.10+, ffmpeg(PATH에), git
cd /d "%~dp0"
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo ffmpeg가 필요해요: winget install Gyan.FFmpeg
  exit /b 1
)
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo GPU 없음 - CPU 버전 torch 설치
  .venv\Scripts\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
) else (
  echo NVIDIA GPU 감지 - CUDA 버전 torch 설치
  .venv\Scripts\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
)
.venv\Scripts\pip install -r requirements.txt
echo 완료! run.bat 로 실행
