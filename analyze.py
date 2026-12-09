"""곡 분석: 비트·다운비트·BPM·키·마디별 에너지/보컬·구간·믹스 포인트 + 스템 + 빔영상용 엔벨로프.

결과: cache/<id>/analysis.json, cache/<id>/stems/*.wav
"""
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

SR = 44100
ENV_HZ = 50  # 빔영상용 엔벨로프 해상도

_beat = None
_sep = None
import threading
_init_lock = threading.Lock()   # 여러 스레드가 동시에 모델 처음 로드하지 않게


def _device() -> str:
    """NVIDIA → cuda, 애플 실리콘 → mps(분리만), 나머지 → cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _device()


def _beat_model():
    global _beat
    with _init_lock:
      if _beat is None:
        from beat_this.inference import File2Beats
        _beat = File2Beats(checkpoint_path="final0", device="cuda" if DEVICE == "cuda" else "cpu", dbn=False)
    return _beat


def _separator():
    global _sep
    with _init_lock:
      if _sep is None:
        import demucs.api
        _sep = demucs.api.Separator(model="htdemucs", device=DEVICE, segment=7)
    return _sep


# ---- 키 검출 (Krumhansl) → 캠벨롯 ----
_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# 캠벨롯 번호: 장조 C=8B, 단조 A=8A 기준 완전5도 순환
CAM_MAJ = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}
CAM_MIN = {9: 8, 4: 9, 11: 10, 6: 11, 1: 12, 8: 1, 3: 2, 10: 3, 5: 4, 0: 5, 7: 6, 2: 7}


def detect_key(y_harm: np.ndarray) -> dict:
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=SR, hop_length=4096).mean(axis=1)
    best = (-2, 0, "maj")
    for k in range(12):
        for prof, mode in ((_MAJ, "maj"), (_MIN, "min")):
            r = np.corrcoef(np.roll(prof, k), chroma)[0, 1]
            if r > best[0]:
                best = (r, k, mode)
    r, k, mode = best
    cam = f"{CAM_MAJ[k]}B" if mode == "maj" else f"{CAM_MIN[k]}A"
    return {"key": NOTES[k] + ("" if mode == "maj" else "m"), "camelot": cam, "conf": round(float(r), 3)}


def _rms_at(y: np.ndarray, t0: float, t1: float) -> float:
    a, b = int(t0 * SR), int(t1 * SR)
    seg = y[a:b]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


def _env(y: np.ndarray) -> np.ndarray:
    hop = SR // ENV_HZ
    n = len(y) // hop
    e = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    return e / (np.percentile(e, 99) + 1e-9)


def _band(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=SR // ENV_HZ))
    f = librosa.fft_frequencies(sr=SR, n_fft=2048)
    e = S[(f >= lo) & (f < hi)].mean(axis=0)
    return e / (np.percentile(e, 99) + 1e-9)


def separate(wav: Path, out: Path) -> dict[str, np.ndarray]:
    out.mkdir(exist_ok=True)
    names = ["drums", "bass", "other", "vocals"]
    if all((out / f"{n}.wav").exists() for n in names):
        return {n: sf.read(out / f"{n}.wav", dtype="float32")[0].mean(axis=1) for n in names}
    _, stems = _separator().separate_audio_file(str(wav))
    res = {}
    for n in names:
        a = stems[n].cpu().numpy().T  # (samples, 2)
        sf.write(out / f"{n}.wav", a, SR, subtype="PCM_16")
        res[n] = a.mean(axis=1)
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return res


def fit_grid(beats: np.ndarray, downbeats: np.ndarray, dur: float):
    """고정 템포 그리드로 정규화 (DJ 소프트웨어 방식). 반환: beats, downbeats, 주기."""
    # 모델 출력이 20ms 단위라 중간값 템포는 반올림돼 있음 → 위상 일관성 최대인 주기를 정밀 탐색
    P0 = float(np.median(np.diff(beats)))

    def coherence(P):
        z = np.exp(2j * np.pi * beats / P)
        return np.abs(z.mean()), z.mean()

    cands = np.linspace(P0 * 0.97, P0 * 1.03, 3001)
    best = max(cands, key=lambda P: coherence(P)[0])
    fine = np.linspace(best - P0 * 2e-5, best + P0 * 2e-5, 201)
    P = float(max(fine, key=lambda P: coherence(P)[0]))
    t0 = np.angle(coherence(P)[1]) / (2 * np.pi) * P  # 비트 = t0 + kP 일 때 위상 = 2πt0/P
    # 곡 전체로 그리드 확장
    t0 = t0 - np.floor(t0 / P) * P
    grid = np.arange(t0, dur, P)
    # 다운비트 위상: 검출된 다운비트와 가장 많이 겹치는 오프셋(0~3)
    idx = np.round((downbeats - t0) / P).astype(int)
    near = np.abs(downbeats - (t0 + idx * P)) < P * 0.2
    votes = np.bincount(idx[near] % 4, minlength=4)
    ph = int(np.argmax(votes))
    return grid, grid[ph::4], float(P)


def analyze(wav: Path) -> dict:
    d = wav.parent
    t = {}
    t0 = time.time()
    y, _ = librosa.load(wav, sr=SR, mono=True)
    dur = len(y) / SR

    beats, downbeats = _beat_model()(str(wav))
    beats, downbeats, P = fit_grid(np.asarray(beats), np.asarray(downbeats), dur)
    t["beats"] = time.time() - t0
    bpm = 60.0 / P
    # 힙합은 하프타임으로 잡히는 경우가 있어 70~180 범위로 정규화
    while bpm < 70:
        bpm *= 2
    while bpm > 180:
        bpm /= 2

    t0 = time.time()
    stems = separate(wav, d / "stems")
    t["stems"] = time.time() - t0

    t0 = time.time()
    key = detect_key(stems["other"] + stems["bass"] * 0.5)

    # 마디 단위 특징
    bars = []
    db = list(downbeats) + [dur]
    for i in range(len(db) - 1):
        a, b = db[i], db[i + 1]
        bars.append({
            "t": round(float(a), 3),
            "e": _rms_at(y, a, b),
            "drums": _rms_at(stems["drums"], a, b),
            "bass": _rms_at(stems["bass"], a, b),
            "vox": _rms_at(stems["vocals"], a, b),
        })
    for k in ("e", "drums", "bass", "vox"):
        mx = max((b[k] for b in bars), default=1) or 1
        for b in bars:
            b[k] = round(b[k] / mx, 3)

    # 구간: 4마디 단위로 에너지 레벨 라벨링, 연속 같은 라벨 병합
    def level(b):
        full = 0.5 * b["drums"] + 0.3 * b["bass"] + 0.2 * b["e"]
        return "low" if full < 0.35 else ("mid" if full < 0.7 else "high")

    sections = []
    for i in range(0, len(bars), 4):
        chunk = bars[i:i + 4]
        lv = max(["low", "mid", "high"],
                 key=lambda L: sum(level(b) == L for b in chunk))
        vox = float(np.mean([b["vox"] for b in chunk]))
        lab = lv + ("+vox" if vox > 0.25 else "")
        if sections and sections[-1]["label"] == lab:
            sections[-1]["bars"] += len(chunk)
        else:
            sections.append({"bar": i, "t": chunk[0]["t"], "bars": len(chunk), "label": lab})

    # 믹스 포인트: 들어오는 곳 = 첫 다운비트, 나가는 곳 = 마지막 보컬 끝난 뒤 or 끝에서 16마디 전
    has_drums = [i for i, b in enumerate(bars) if b["drums"] > 0.3]
    first_drum = has_drums[0] if has_drums else 0
    last_drum = has_drums[-1] if has_drums else len(bars) - 1
    vox_bars = [i for i, b in enumerate(bars) if b["vox"] > 0.25]
    last_vox = vox_bars[-1] if vox_bars else last_drum
    mix_out_bar = max(first_drum + 16, min(last_vox + 1, last_drum - 15))
    mix_out_bar = min(mix_out_bar, max(len(bars) - 8, 0))
    mix_out_bar -= (mix_out_bar - first_drum) % 4  # 프레이즈(4마디) 경계 정렬

    # 빔 영상용 엔벨로프 (50Hz)
    visual = {
        "hz": ENV_HZ,
        "kick": _band(stems["drums"], 30, 150),
        "snare": _band(stems["drums"], 1500, 5000),
        "hat": _band(stems["drums"], 7000, 16000),
        "bass": _env(stems["bass"]),
        "vox": _env(stems["vocals"]),
        "melody": _env(stems["other"]),
        "energy": _env(y),
    }
    n = min(len(v) for k, v in visual.items() if k != "hz")
    visual = {k: (v if k == "hz" else [round(float(x), 2) for x in np.clip(v[:n], 0, 1.5)])
              for k, v in visual.items()}
    t["features"] = time.time() - t0

    res = {
        "duration": round(dur, 3),
        "bpm": round(bpm, 2),
        **key,
        "beats": [round(float(b), 3) for b in beats],
        "downbeats": [round(float(b), 3) for b in downbeats],
        "bars": bars,
        "sections": sections,
        "mix_in_bar": int(first_drum),
        "mix_out_bar": int(mix_out_bar),
        "timing": {k: round(v, 2) for k, v in t.items()},
    }
    (d / "analysis.json").write_text(json.dumps(res))
    (d / "visual.json").write_text(json.dumps(visual))
    return res


if __name__ == "__main__":
    import acquire
    q = " ".join(sys.argv[1:]) or "Travis Scott FE!N"
    T = time.time()
    m = acquire.search(q)[0]
    wav = acquire.fetch(m)
    t_fetch = time.time() - T
    r = analyze(wav)
    print(f"{m['artist']} - {m['title']}")
    print(f"  BPM {r['bpm']} | 키 {r['key']} ({r['camelot']}, conf {r['conf']}) | {r['duration']:.0f}s, {len(r['bars'])}마디")
    print(f"  mix in 마디 {r['mix_in_bar']} ({r['bars'][r['mix_in_bar']]['t']}s), "
          f"mix out 마디 {r['mix_out_bar']} ({r['bars'][r['mix_out_bar']]['t']}s)")
    print("  구간:", " | ".join(f"{s['t']:.0f}s {s['label']}x{s['bars']}" for s in r["sections"]))
    print(f"  시간: 검색+다운 {t_fetch:.1f}s, 분석 {r['timing']}, 총 {time.time() - T:.1f}s")


# ---- 훅(반복되는 보컬 구간) 찾기: 마디별 점수 → 엔진이 "훅 끝나는 마디"에서 빠짐 ----
def hook_profile(tid: str) -> list[float]:
    """마디별 훅 점수 0~1. 보컬 스템 크로마가 곡 안의 다른 곳과 많이 반복될수록 + 보컬·에너지 클수록 높음.
    결과는 cache/<id>/hook.json 에 저장."""
    d = Path(__file__).parent / "cache" / tid
    out = d / "hook.json"
    if out.exists():
        return json.loads(out.read_text())
    a = json.loads((d / "analysis.json").read_text())
    db = np.array(a["downbeats"])
    y, sr = librosa.load(str(d / "stems" / "vocals.wav"), sr=22050, mono=True)
    hop = 512
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)            # (12, F)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    ft = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop)
    nb = len(db)
    edges = np.append(db, db[-1] + np.median(np.diff(db)))
    C = np.zeros((nb, 12)); V = np.zeros(nb)
    for i in range(nb):
        m = (ft >= edges[i]) & (ft < edges[i + 1])
        if m.any():
            w = rms[m] + 1e-6
            C[i] = (chroma[:, m] * w).sum(1) / w.sum()
            V[i] = rms[m].mean()
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    S = C @ C.T                                                                    # 마디 간 유사도
    W = 4                                                                          # 4마디 단위로 비교
    R = np.zeros(nb)
    for i in range(nb - W):
        best = []
        for j in range(nb - W):
            if abs(i - j) < 8:
                continue
            best.append(np.mean([S[i + k, j + k] for k in range(W)]))
        if best:
            R[i:i + W] = np.maximum(R[i:i + W], np.sort(best)[-2:].mean() if len(best) > 1 else best[0])
    Vn = V / (V.max() + 1e-9)
    E = np.array([b["e"] for b in a["bars"]][:nb] + [0] * max(0, nb - len(a["bars"])))
    Rn = np.clip((R - np.percentile(R, 30)) / (np.ptp(R) + 1e-9), 0, 1)
    h = Rn * np.clip(Vn * 1.5, 0, 1) * (0.5 + 0.5 * E)
    h = (h / (h.max() + 1e-9)).round(3).tolist()
    out.write_text(json.dumps(h))
    return h
