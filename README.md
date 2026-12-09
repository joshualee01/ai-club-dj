# AI Club DJ

Guests scan a QR code and request **any song** from their phone → it's fetched and analyzed in ~15–20s →
beat-matched and mixed into the live set automatically → a projector visual reacts to the music in real time.

Runs on one computer. No cloud, no API keys.

> 🇰🇷 한국어 설명은 아래에 있어요.

## How it works

```
📱 request ─▶ acquire.py ─▶ analyze.py ─▶ engine.py ─▶ mixer.py ─▶ 🔊 speakers
             find & fetch    beats·key·    queue &      tempo match,   ─▶ 📽 /screen (WebGL)
             original audio  stems·sections scheduling   blend / cut
```

- **acquire.py**: searches YouTube with yt-dlp and scores results to pick the original audio (skips live, lyric videos, remixes, fancams, translated uploads; prefers the duration most results agree on). Swap this file to use a licensed music source.
- **analyze.py**: [beat_this](https://github.com/CPJKU/beat_this) for beats/downbeats, fitted to a drift-free fixed-tempo grid; [demucs](https://github.com/facebookresearch/demucs) (htdemucs) for drums/bass/other/vocals stems. It also finds the key (Krumhansl → Camelot), per-bar energy, sections, mix-in/out points, and 50 Hz kick/snare/hat/bass/vocal envelopes for the visuals.
- **engine.py**: real-time engine that renders 40 s ahead into an audio tape. It handles the request queue, votes for duplicate requests, picks the next song (tempo/key fit + wait time + votes) and plays an autopilot set when nobody has requested anything.
- **mixer.py**: transitions.
  - **Blend** (tempo within 8%): 8-bar stem crossfade with a bass swap at bar 4. If the keys clash, the melodies take turns instead of overlapping.
  - **Cut**: echo-out with a rising high-pass, then the next track drops on the downbeat.
  - Time-stretching uses ffmpeg's rubberband filter, and falls back to librosa if ffmpeg doesn't have it.
- **server.py**: FastAPI app.
  - `/` is the phone request page and `/screen` is the projector visual.
  - `/ws` streams music features at 60 fps.

## Install

Requirements: Python 3.10+, ffmpeg, git. An NVIDIA GPU is recommended. On CPU it works, but analyzing a new song is much slower.

```bash
# Linux / macOS
./setup.sh
./run.sh

# Windows
setup.bat
run.bat
```

Then:
- Projector: open `http://localhost:8000/screen` and click once to go fullscreen.
- Guests: scan the QR code on screen, or open `http://<this PC's LAN IP>:8000/`. Phones must be on the same network.

Options: `--list` (audio devices), `--device N`, `--port 8000`, `--fake` (no sound, for testing).
Optional: put your own logo at `static/logo.png` and it pulses in the center of the visual.

## Settings (engine.py)

| | default | meaning |
|---|---|---|
| `PLAY_SEC` | GPU (85, 40, 95) / CPU (100, 85, 115) | seconds per song (target, min, max). It exits at the end of the hook within min–max. Without a GPU, songs play longer so analysis (~85 s/song on CPU) keeps up |
| `PLAY_SEC_SHORT` | (60, 30, 70) | used when 4+ songs are waiting |
| `LOOKAHEAD` | 40 s | how far ahead audio is rendered |
| `RECENT_NO_REPEAT` | 25 | autopilot won't repeat the last N songs |
| `MAX_PENDING_PER_IP` (server.py) | 3 | pending requests per guest |

## ⚠️ Legal

This project downloads audio from YouTube via yt-dlp, which may violate YouTube's Terms of Service.
Playing music in a public venue also requires performance licenses (e.g. through your local collecting society).
**You are responsible for how you use it.** For real venues, replace `acquire.py` with a licensed source.
Nothing in this repo contains or redistributes music.

## License

MIT. Uses beat_this (MIT), demucs (MIT), yt-dlp (Unlicense).

---

## 🇰🇷 한국어

손님이 폰으로 QR을 찍고 **아무 곡이나** 신청하면, 15~20초 안에 곡을 받아서 분석해요. 그다음 비트를 맞춰 자동으로 믹싱하고, 빔 화면도 음악에 맞춰 실시간으로 반응해요.
컴퓨터 한 대에서 다 돌아가고, 클라우드나 API 키는 필요 없어요.

**설치·실행**
- Linux/macOS: `./setup.sh` 실행 후 `./run.sh`
- Windows: `setup.bat` 실행 후 `run.bat`
- 빔 화면: `http://localhost:8000/screen`
- 손님: 화면에 뜬 QR을 찍으면 돼요.

**동작 방식**
- 신청이 없으면 받아둔 곡 중에서 템포와 키가 맞는 곡을 자동으로 골라서, 음악이 안 끊겨요.
- 같은 곡을 여러 명이 신청하면 투표로 쳐서 순서가 앞당겨져요. 10분 넘게 기다린 신청은 맨 앞으로 와요.
- 전환은 두 가지예요.
  - **블렌드**: 템포 차이가 8% 이내면 악기를 분리해서 베이스를 바꿔치기하며 8마디 동안 섞어요.
  - **컷**: 템포 차이가 크면 에코로 빠지고 다음 곡을 첫 박에 떨궈요.

⚠️ 유튜브 음원 사용은 약관 위반 소지가 있고, 업장에서 음악을 틀려면 공연권 계약(저작권협회 등)이 필요해요. 실제 업장에서는 `acquire.py`를 정식 음원 소스로 바꿔서 쓰세요.
