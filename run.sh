#!/bin/bash
# AI DJ 실행.  ./run.sh            → 기본 스피커로 재생
#              ./run.sh --fake     → 소리 없이 테스트
#              ./run.sh --device 5 → 특정 오디오 장치 (장치 목록: ./run.sh --list)
cd "$(dirname "$0")"
if [ "$1" = "--list" ]; then .venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"; exit; fi
exec .venv/bin/python server.py "$@"
