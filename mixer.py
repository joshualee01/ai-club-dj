"""믹싱 엔진: 분석된 곡들을 받아 전환(블렌드/컷)을 계획하고 오디오를 렌더.

- 블렌드: 템포 차 ±8% 이내 → B를 A 템포로 스트레치, 스템 기반 전환(드럼→베이스 스왑→보컬 교대)
- 컷: 템포 차 큼 → A 프레이즈 끝 에코아웃, 다음 다운비트에 B 드롭인 (B는 원래 템포)
원본 소리 보존: 트랙 출력 = 원본 - Σ(1-g)·스템  → 게인이 전부 1이면 원본과 비트 단위로 동일.
"""
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
SR = 44100
STEMS = ("drums", "bass", "other", "vocals")
BLEND_MAX = 0.08     # 이 이상 템포 차이면 컷 전환
BLEND_BARS = 8
TARGET_RMS = 0.18    # 트랙 간 음량 맞춤 기준


# ---------------- 캠벨롯 키 궁합 ----------------
def camelot_ok(a: str, b: str) -> bool:
    na, la, nb, lb = int(a[:-1]), a[-1], int(b[:-1]), b[-1]
    if la == lb:
        return min((na - nb) % 12, (nb - na) % 12) <= 1
    return na == nb


# ---------------- 트랙 로딩·스트레치 ----------------
_HAS_RUBBERBAND = None


def _has_rubberband() -> bool:
    global _HAS_RUBBERBAND
    if _HAS_RUBBERBAND is None:
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
            _HAS_RUBBERBAND = " rubberband " in out
        except OSError:
            _HAS_RUBBERBAND = False
        if not _HAS_RUBBERBAND:
            print("[mixer] ffmpeg에 rubberband 필터 없음 → librosa 스트레치로 대체 (음질 약간 낮음)")
    return _HAS_RUBBERBAND


def _ffmpeg_stretch(src: Path, ratio: float) -> np.ndarray:
    if not _has_rubberband():
        import librosa
        x, _ = sf.read(str(src), dtype="float32", always_2d=True)
        y = np.stack([librosa.effects.time_stretch(x[:, c], rate=ratio) for c in range(x.shape[1])], axis=1)
        return np.ascontiguousarray(y[:, :2] if y.shape[1] >= 2 else np.repeat(y, 2, axis=1), dtype=np.float32)
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-af",
         f"rubberband=tempo={ratio:.6f}:transients=crisp:formant=preserved",
         "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
        capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, 2).copy()


@dataclass
class Track:
    id: str
    meta: dict
    a: dict
    ratio: float = 1.0
    audio: np.ndarray = None           # (n, 2) 스트레치 반영
    stems: dict = field(default_factory=dict)

    @property
    def bpm(self):
        return self.a["bpm"] * self.ratio

    def bar_t(self, i: int) -> float:
        """스트레치 반영된 i번째 마디 시작 시간(초). 범위 밖은 외삽."""
        db = self.a["downbeats"]
        bar_len = 240.0 / self.a["bpm"]
        t = db[i] if i < len(db) else db[-1] + (i - len(db) + 1) * bar_len
        return t / self.ratio

    @property
    def bar_len(self):
        return 240.0 / self.bpm

    def load(self, ratio: float = 1.0):
        self.ratio = ratio
        d = CACHE / self.id
        srcs = {"mix": d / "audio.wav", **{s: d / "stems" / f"{s}.wav" for s in STEMS}}
        out = {}
        for k, path in srcs.items():
            if abs(ratio - 1) < 1e-4:
                x, _ = sf.read(path, dtype="float32", always_2d=True)
            else:
                cp = d / "stretch" / f"{k}_{ratio:.4f}.npy"
                if cp.exists():
                    x = np.load(cp)
                else:
                    cp.parent.mkdir(exist_ok=True)
                    x = _ffmpeg_stretch(path, ratio)
                    np.save(cp, x)
            out[k] = np.array(x, dtype=np.float32)
        n = min(len(v) for v in out.values())
        self.audio = out.pop("mix")[:n]
        self.stems = {k: v[:n] for k, v in out.items()}
        # 음량 맞춤: 믹스 아웃 전까지 본문 RMS 기준
        a0, a1 = int(self.bar_t(self.a["mix_in_bar"]) * SR), int(self.bar_t(self.a["mix_out_bar"]) * SR)
        rms = float(np.sqrt(np.mean(self.audio[a0:a1] ** 2))) or 1.0
        g = TARGET_RMS / rms
        self.audio *= g
        for k in self.stems:
            self.stems[k] *= g
        return self


def load_track(tid: str) -> Track:
    d = CACHE / tid
    return Track(tid, json.loads((d / "meta.json").read_text()), json.loads((d / "analysis.json").read_text()))


# ---------------- 전환 계획 ----------------
def tempo_match(eff_prev: float, native: float) -> tuple[float, float]:
    """하프/더블타임 동치를 고려해 native를 eff_prev에 맞추는 비율. (ratio, 상대차)"""
    best = None
    for m in (0.5, 1.0, 2.0):
        r = eff_prev / (native * m)
        if best is None or abs(r - 1) < abs(best - 1):
            best = r
    return best, abs(best - 1)


def plan(tracks: list[Track]) -> list[dict]:
    """각 트랙의 재생 비율과 들어오는 전환 방식 결정."""
    steps = [{"type": "start", "ratio": 1.0}]
    eff = tracks[0].a["bpm"]
    for prev, cur in zip(tracks, tracks[1:]):
        r, diff = tempo_match(eff, cur.a["bpm"])
        if diff <= BLEND_MAX:
            key_ok = camelot_ok(prev.a["camelot"], cur.a["camelot"])
            steps.append({"type": "blend", "ratio": r, "key_ok": key_ok})
            eff = cur.a["bpm"] * r
        else:
            steps.append({"type": "cut", "ratio": 1.0})
            eff = cur.a["bpm"]
    return steps


# ---------------- 게인 엔벨로프 ----------------
def ramp(n_total: int, spb: float, pts: list[tuple[float, float]]) -> np.ndarray:
    """마디 단위 (bar, gain) 꼭짓점 → 샘플 단위 코사인 보간 엔벨로프."""
    x = np.arange(n_total) / spb  # 마디 단위 위치
    bars, gains = zip(*pts)
    lin = np.interp(x, bars, gains)
    # 구간별 코사인 스무딩: 선형 보간을 S커브로
    seg = np.searchsorted(bars, x, side="right") - 1
    seg = np.clip(seg, 0, len(bars) - 2)
    b0, b1 = np.array(bars)[seg], np.array(bars)[seg + 1]
    g0, g1 = np.array(gains)[seg], np.array(gains)[seg + 1]
    u = np.clip((x - b0) / np.maximum(b1 - b0, 1e-9), 0, 1)
    s = (1 - np.cos(np.pi * u)) / 2
    out = g0 + (g1 - g0) * s
    return np.where((x >= bars[0]) & (x <= bars[-1]), out, lin).astype(np.float32)


def blend_env(key_ok: bool):
    """(나가는 곡 게인, 들어오는 곡 게인) — 8마디, 0.05마디 = 짧은 스왑 램프"""
    out_g = {
        "drums":  [(0, 1), (6, 1), (8, 0)],
        "bass":   [(0, 1), (3.95, 1), (4.05, 0), (8, 0)],
        "vocals": [(0, 1), (3, 1), (5, 0), (8, 0)],
        "other":  [(0, 1), (4, 1), (6, 0), (8, 0)] if key_ok else [(0, 1), (3, 1), (4.5, 0), (8, 0)],
    }
    in_g = {
        "drums":  [(0, 0), (2, 1), (8, 1)],
        "bass":   [(0, 0), (3.95, 0), (4.05, 1), (8, 1)],
        "vocals": [(0, 0), (6, 0), (8, 1)],
        "other":  [(0, 0), (2, 0), (4, 1), (8, 1)] if key_ok else [(0, 0), (4.5, 0), (6, 1), (8, 1)],
    }
    return out_g, in_g


def apply_stem_gains(t: Track, a0: int, n: int, spb: float, env: dict) -> np.ndarray:
    """원본 - Σ(1-g)·스템. 잔여(원본-Σ스템)는 게인 평균으로."""
    seg = t.audio[a0:a0 + n].copy()
    gs = []
    for s in STEMS:
        g = ramp(n, spb, env[s])[:, None]
        seg -= (1 - g) * t.stems[s][a0:a0 + n]
        gs.append(g)
    resid = t.audio[a0:a0 + n] - sum(t.stems[s][a0:a0 + n] for s in STEMS)
    seg -= (1 - np.mean(gs, axis=0)) * resid
    return seg


def echo_out(tail: np.ndarray, beat: int, n_out: int) -> np.ndarray:
    """마지막 1박을 1/2박 간격 피드백 딜레이로 늘어뜨리면서 고역만 남기며 사라짐."""
    src = tail[:beat]
    out = np.zeros((n_out, 2), np.float32)
    step, g, k = beat // 2, 0.6, 0
    while k * step < n_out and g ** k > 0.02:
        a = k * step
        b = min(n_out, a + len(src))
        piece = src[: b - a] * (g ** k)
        if k:  # 반복될수록 저역 제거 (1차 하이패스, 점점 세게)
            alpha = min(0.97, 0.6 + 0.08 * k)
            piece = lfilter([alpha, -alpha], [1, -alpha], piece, axis=0).astype(np.float32)
        out[a:b] += piece
        k += 1
    return out


# ---------------- 렌더 ----------------
def render(tracks: list[Track], steps: list[dict]) -> tuple[np.ndarray, list[dict]]:
    for t, st in zip(tracks, steps):
        t.load(st["ratio"])
    out = np.zeros((0, 2), np.float32)
    log = []
    # 첫 곡은 처음부터
    cur_src = 0  # 현재 곡에서 다음에 이어 붙일 샘플 위치
    for i, t in enumerate(tracks):
        nxt = steps[i + 1] if i + 1 < len(tracks) else None
        spb = t.bar_len * SR
        mo = t.a["mix_out_bar"]
        if nxt is None:  # 마지막 곡: 끝까지
            out = np.concatenate([out, t.audio[cur_src:]])
            break
        nt = tracks[i + 1]
        n_spb = nt.bar_len * SR
        if nxt["type"] == "blend":
            a_mo = int(round(t.bar_t(mo) * SR))
            out = np.concatenate([out, t.audio[cur_src:a_mo]])
            n = int(round(BLEND_BARS * spb))
            out_env, in_env = blend_env(nxt["key_ok"])
            a_part = apply_stem_gains(t, a_mo, n, spb, out_env)
            b0 = int(round(nt.bar_t(nt.a["mix_in_bar"]) * SR))
            b_part = apply_stem_gains(nt, b0, n, n_spb, in_env)
            m = min(len(a_part), len(b_part))
            log.append({"at": len(out) / SR, "type": "blend", "key_ok": nxt["key_ok"],
                        "from": t.meta["title"], "to": nt.meta["title"],
                        "bpm": f"{t.bpm:.1f}→{nt.bpm:.1f} (원래 {nt.a['bpm']:.1f})"})
            out = np.concatenate([out, a_part[:m] + b_part[:m]])
            cur_src = b0 + m
        else:  # 컷: mo 이후 4마디 더 듣고 에코아웃 → 다음 다운비트에 드롭
            cut_bar = mo + 4 if mo + 4 < len(t.a["downbeats"]) else mo
            a_cut = int(round(t.bar_t(cut_bar) * SR))
            beat = int(round(spb / 4))
            # 마지막 박은 원음, 그 뒤로 에코
            last_beat_start = a_cut - beat
            out = np.concatenate([out, t.audio[cur_src:last_beat_start]])
            tail = echo_out(t.audio[last_beat_start:a_cut], beat, int(2 * spb))
            at = len(out) + beat  # B는 A의 마지막 박 다음 다운비트에 시작
            b0 = int(round(nt.bar_t(nt.a["mix_in_bar"]) * SR))
            log.append({"at": at / SR, "type": "cut", "from": t.meta["title"], "to": nt.meta["title"],
                        "bpm": f"{t.bpm:.1f}→{nt.bpm:.1f}"})
            need = at + len(nt.audio) - b0
            buf = np.zeros((max(need, len(out) + len(tail)), 2), np.float32)
            buf[:len(out)] = out
            buf[len(out):len(out) + len(tail)] += tail
            seg = nt.audio[b0:b0 + int(2 * n_spb)]
            # 에코가 남아 있는 2마디 동안 B는 드럼부터 바로 (풀 드롭)
            buf[at:at + len(seg)] += seg
            out = buf[:at + len(seg)]
            cur_src = b0 + len(seg)
    # 마스터: 소프트 리미터
    out = np.tanh(out * 1.1) / np.tanh(1.1) * 0.95
    return out.astype(np.float32), log


if __name__ == "__main__":
    ids = sys.argv[1:]
    tracks = [load_track(t) for t in ids]
    steps = plan(tracks)
    mix, log = render(tracks, steps)
    (ROOT / "out").mkdir(exist_ok=True)
    sf.write(ROOT / "out" / "test_mix.wav", mix, SR, subtype="PCM_16")
    for e in log:
        m, s = divmod(e["at"], 60)
        print(f"{int(m)}:{s:04.1f}  {e['type']:5s}  {e['from']} → {e['to']}  {e['bpm']}"
              + ("" if e.get("key_ok", True) else "  (키 불일치→멜로디 교대)"))
    print(f"총 {len(mix) / SR / 60:.1f}분 → out/test_mix.wav")
