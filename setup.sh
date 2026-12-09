#!/bin/bash
# 설치 (Linux / macOS).  필요: Python 3.10+, ffmpeg, git
set -e
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "ffmpeg가 필요해요: Ubuntu → sudo apt install ffmpeg / macOS → brew install ffmpeg"; exit 1; }
PY=${PYTHON:-python3}
$PY -m venv .venv
.venv/bin/pip install -U pip
if command -v nvidia-smi >/dev/null; then
  echo "NVIDIA GPU 감지 → CUDA 버전 torch 설치"
  .venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
elif [ "$(uname)" = "Darwin" ]; then
  .venv/bin/pip install torch torchaudio
else
  echo "GPU 없음 → CPU 버전 torch 설치 (신곡 분석이 느려요)"
  .venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -r requirements.txt
echo "완료! ./run.sh 로 실행"
