"""실시간 AI DJ 엔진.

- 신청 대기열(확보·분석 워커) + 스케줄러(템포·키·대기시간 고려 순서 재배치)
- 테이프: 재생 위치보다 LOOKAHEAD 초 앞까지 미리 렌더된 오디오 → 오디오 콜백이 읽어감
- 빔영상용: 재생 위치 기준 킥/스네어/햇/베이스/보컬/에너지 + 비트 위상 + 다음 드롭까지 시간
"""
import json
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

import acquire
import analyze
from mixer import (CACHE, SR, Track, apply_stem_gains, blend_env, camelot_ok, echo_out,
                   tempo_match, BLEND_MAX, BLEND_BARS)

LOOKAHEAD = 40.0      # 이만큼 앞서 다음 곡 확정
MIN_PLAY_BARS = 24    # 대기열 길 때 최소 재생 마디
N_FETCH = 4           # 동시 다운로드 수
N_ANALYZE = 2 if analyze.DEVICE == "cuda" else 1   # 동시 분석 수
# 곡당 재생 시간(초): (목표, 최소, 최대). 훅 끝을 최소~최대 안에서 찾고, 없으면 목표에서 빠짐.
# GPU 없으면 신곡 분석이 ~85초라, 곡을 그보다 길게 틀어야 신청곡 준비가 따라옴 → 1분 40초.
HAS_GPU = analyze.DEVICE == "cuda"
PLAY_SEC = (85, 40, 95) if HAS_GPU else (100, 85, 115)
PLAY_SEC_SHORT = (60, 30, 70)   # 준비된 곡이 4개+ 밀려 있을 때
RECENT_NO_REPEAT = 25  # 오토파일럿이 최근 N곡은 다시 안 틂


def limiter(x: np.ndarray) -> np.ndarray:
    return (np.tanh(x * 1.1) / np.tanh(1.1) * 0.95).astype(np.float32)


# ---------------- 테이프 ----------------
class Tape:
    def __init__(self):
        self.chunks: deque = deque()  # (start, array)
        self.end = 0
        self.lock = threading.Lock()

    def append(self, a: np.ndarray):
        a = limiter(a)
        with self.lock:
            self.chunks.append((self.end, a))
            self.end += len(a)

    def read(self, pos: int, n: int) -> np.ndarray:
        out = np.zeros((n, 2), np.float32)
        with self.lock:
            for s, a in self.chunks:
                e = s + len(a)
                if e <= pos or s >= pos + n:
                    continue
                lo, hi = max(s, pos), min(e, pos + n)
                out[lo - pos:hi - pos] = a[lo - s:hi - s]
            while len(self.chunks) > 1 and self.chunks[0][0] + len(self.chunks[0][1]) < pos - SR * 5:
                self.chunks.popleft()
        return out


# ---------------- 오디오 출력 ----------------
class SoundOut:
    def __init__(self, tape: Tape, device=None):
        import sounddevice as sd
        self.tape, self.pos = tape, 0
        self.stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32",
                                      blocksize=1024, latency="high", device=device,
                                      callback=self._cb)
        self.stream.start()

    def _cb(self, outdata, frames, t, status):
        outdata[:] = self.tape.read(self.pos, frames)
        self.pos += frames

    @property
    def latency(self):
        return float(self.stream.latency)


class FakeOut:
    """테스트용: 스피커 없이 실시간(또는 배속)으로 재생 위치만 진행, 선택적으로 파일 기록."""
    def __init__(self, tape: Tape, speed: float = 1.0, record: Path | None = None):
        self.tape, self.pos, self.speed = tape, 0, speed
        self.rec = [] if record else None
        self.record_path = record
        self.latency = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        blk = 2048
        t0 = time.time()
        while True:
            target = int((time.time() - t0) * SR * self.speed)
            while self.pos + blk <= target:
                a = self.tape.read(self.pos, blk)
                if self.rec is not None:
                    self.rec.append(a)
                self.pos += blk
            time.sleep(0.01)

    def save(self):
        import soundfile as sf
        sf.write(self.record_path, np.concatenate(self.rec), SR, subtype="PCM_16")


# ---------------- 신청 대기열 ----------------
class Request:
    _n = 0

    def __init__(self, meta: dict, name: str, ip: str = ""):
        Request._n += 1
        self.rid = Request._n
        self.meta, self.id = meta, meta["id"]
        self.names = [name or "익명"]
        self.ips = {ip}
        self.t_req = time.time()
        self.status = "queued"   # queued → fetching → analyzing → ready → playing → played / failed
        self.error = ""

    def public(self):
        return {"rid": self.rid, "id": self.id, "title": self.meta["title"], "artist": self.meta["artist"],
                "art": self.meta.get("art", ""), "names": self.names, "votes": len(self.names),
                "status": self.status, "wait": int(time.time() - self.t_req)}


def is_ready(tid: str) -> bool:
    d = CACHE / tid
    return (d / "analysis.json").exists() and (d / "meta.json").exists()


# ---------------- 엔진 ----------------
STRETCH_CACHE_MAX = 3 * 1024 ** 3   # 템포 늘린 오디오 캐시 상한 (넘으면 오래된 것부터 삭제)


def prune_stretch_cache():
    files = sorted(CACHE.glob("*/stretch/*.npy"), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in files)
    for p in files:
        if total <= STRETCH_CACHE_MAX:
            break
        total -= p.stat().st_size
        p.unlink(missing_ok=True)


class Engine:
    def __init__(self, out_factory, playlist: str | None = None):
        self.playlist_path = Path(playlist) if playlist else None
        self.playlist_ids: list[str] = []   # 플리 곡 id (준비 안 된 것 포함)
        if self.playlist_path:  # 이미 찾아둔 플리 곡은 바로 오토파일럿 후보로 (루프 스레드 시작 전에)
            rp = self.playlist_path.with_suffix(".resolved.json")
            if rp.exists():
                self.playlist_ids = [m["id"] for m in json.loads(rp.read_text()).values()]
        self.gpu_sem = threading.Semaphore(N_ANALYZE)  # 동시에 분석하는 곡 수 (신청곡·플리 공용)
        self.ana_q: deque = deque()                     # 다운 끝나고 분석 기다리는 신청곡
        self.tape = Tape()
        self.out = out_factory(self.tape)
        self.lock = threading.RLock()
        self.requests: list[Request] = []
        self.work_q: deque = deque()
        self.history: list[str] = []
        self.timeline: list[dict] = []  # 빔영상·지금재생용 구간 정보
        self.cur: Track | None = None
        self.cur_req: Request | None = None
        self.cur_src = 0        # 현재 곡에서 테이프에 붙인 마지막 샘플(스트레치 도메인)
        self.cur_origin = 0     # 현재 곡 src 0 이 놓인 테이프 위치
        self.cur_out_bar = 0
        self.eff_bpm = None
        self._vis_cache: dict = {}
        for _ in range(N_FETCH):
            threading.Thread(target=self._fetcher, daemon=True).start()
        for _ in range(N_ANALYZE):
            threading.Thread(target=self._analyzer, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()
        if self.playlist_path:
            threading.Thread(target=self._prefetch, daemon=True).start()

    # ---- 신청 ----
    def request(self, meta: dict, name: str, ip: str = "") -> Request:
        with self.lock:
            for r in self.requests:  # 같은 곡 이미 대기중 → 투표
                if r.id == meta["id"] and r.status not in ("played", "failed", "playing"):
                    if name and name not in r.names:
                        r.names.append(name)
                    r.ips.add(ip)
                    return r
            r = Request(meta, name, ip)
            self.requests.append(r)
            if is_ready(r.id):
                r.status = "ready"
            else:
                self.work_q.append(r)
            return r

    def pending_by_ip(self, ip: str) -> int:
        with self.lock:
            return sum(ip in r.ips for r in self.requests if r.status not in ("played", "failed", "playing"))

    # 다운로드는 여러 곡 동시에(네트워크), 분석은 N_ANALYZE곡씩(GPU) — 파이프라인으로 겹쳐 돌림
    def _fetcher(self):
        while True:
            with self.lock:
                r = self.work_q.popleft() if self.work_q else None
            if r is None:
                time.sleep(0.2)
                continue
            try:
                r.status = "fetching"
                acquire.fetch(r.meta)
                with self.lock:
                    self.ana_q.append(r)
            except Exception as e:
                r.status, r.error = "failed", str(e)[:200]
                traceback.print_exc()

    def _analyzer(self):
        while True:
            with self.lock:
                r = self.ana_q.popleft() if self.ana_q else None
            if r is None:
                time.sleep(0.2)
                continue
            try:
                with self.gpu_sem:
                    r.status = "analyzing"
                    analyze.analyze(acquire.track_dir(r.id) / "audio.wav")
                    analyze.hook_profile(r.id)
                    r.status = "ready"
            except Exception as e:
                r.status, r.error = "failed", str(e)[:200]
                traceback.print_exc()

    # ---- 플리 미리받기 (신청곡이 항상 우선) ----
    def _requests_busy(self) -> bool:
        with self.lock:
            return bool(self.work_q) or bool(self.ana_q) or any(r.status in ("fetching", "analyzing") for r in self.requests)

    def _prefetch(self):
        lines = [l.strip() for l in self.playlist_path.read_text(encoding="utf-8").splitlines()]
        queries = [l for l in lines if l and not l.startswith("#")]
        resolved_p = self.playlist_path.with_suffix(".resolved.json")
        resolved = json.loads(resolved_p.read_text()) if resolved_p.exists() else {}
        todo = [q for q in queries if q not in resolved or not is_ready(resolved[q]["id"])]
        prune_stretch_cache()
        print(f"[플리] {self.playlist_path.name}: {len(queries)}곡 중 {len(queries) - len(todo)}곡 준비됨, {len(todo)}곡 받는 중")
        for q in todo:
            try:
                while self._requests_busy():
                    time.sleep(1)
                meta = resolved.get(q)
                if meta is None:
                    want = acquire._tokens(q.split(" - ", 1)[-1].split(" feat")[0])  # 곡 제목 단어 전부 들어간 결과만
                    hits = [h for h in acquire.search(q, 8) if h["duration"] <= 8 * 60
                            and want <= acquire._tokens(h["artist"] + " " + h["title"])]
                    clean = [h for h in hits if not acquire.BAD.search(h["artist"] + " " + h["title"])]
                    hits = clean or hits
                    if not hits:
                        print(f"[플리] 못 찾음: {q}")
                        continue
                    meta = hits[0]
                    resolved[q] = meta
                    resolved_p.write_text(json.dumps(resolved, ensure_ascii=False, indent=1))
                    self.playlist_ids.append(meta["id"])
                wav = acquire.fetch(meta)
                while self._requests_busy():
                    time.sleep(1)
                with self.gpu_sem:
                    analyze.analyze(wav)
                    analyze.hook_profile(meta["id"])
                print(f"[플리] 준비: {meta['artist']} - {meta['title']}")
                prune_stretch_cache()
            except Exception:
                traceback.print_exc()
        print("[플리] 전부 준비 완료")

    # ---- 스케줄러 ----
    def _cost(self, prev: Track | None, eff: float | None, cand_id: str) -> float:
        if prev is None:
            return 0.0
        a = json.loads((CACHE / cand_id / "analysis.json").read_text())
        _, diff = tempo_match(eff, a["bpm"])
        c = 0.0 if diff <= BLEND_MAX else 1.0 + min(diff, 0.5)
        if not camelot_ok(prev.a["camelot"], a["camelot"]):
            c += 0.5
        return c

    def _pick_next(self) -> tuple[str, Request | None] | None:
        with self.lock:
            ready = [r for r in self.requests if r.status == "ready"]
            for r in list(ready):
                if self.cur is not None and r.id == self.cur.id:  # 지금 나오는 곡 신청 → 신청자만 합침
                    if self.cur_req is None:
                        self.cur_req, r.status = r, "playing"
                        for e in self.timeline:
                            if e["track"] is self.cur:
                                e["req"] = r
                    else:
                        self.cur_req.names += [n for n in r.names if n not in self.cur_req.names]
                        r.status = "played"
                    ready.remove(r)
        if ready:
            def score(r):
                wait_min = (time.time() - r.t_req) / 60
                s = -self._cost(self.cur, self.eff_bpm, r.id) + 0.35 * wait_min + 0.6 * (len(r.names) - 1)
                if wait_min > 10:  # 너무 오래 기다린 신청은 무조건 먼저
                    s += 100
                return s
            r = max(ready, key=score)
            return r.id, r
        with self.lock:
            busy = any(r.status in ("queued", "fetching", "analyzing") for r in self.requests)
        if busy and self.cur is not None and self._can_extend():
            return None  # 곧 준비될 신청곡 기다리며 현재 곡 연장
        # 오토파일럿: 플리(있으면) 중 지금 곡과 가장 잘 어울리는 곡
        recent = set(self.history[-RECENT_NO_REPEAT:])
        pool = [i for i in dict.fromkeys(self.playlist_ids) if is_ready(i)]
        if len(pool) < 3:  # 플리가 아직 거의 안 받아졌으면 받아둔 곡 전체
            pool = [d.name for d in CACHE.iterdir() if is_ready(d.name)]
        lib = [i for i in pool if i not in recent]
        if not lib:
            lib = [i for i in pool if self.cur is None or i != self.cur.id]
        if not lib:
            return None
        rng = np.random.default_rng()
        best = min(lib, key=lambda t: self._cost(self.cur, self.eff_bpm, t) + rng.random() * 0.4)
        return best, None

    def _can_extend(self) -> bool:
        t = self.cur
        return self.cur_out_bar + 8 + BLEND_BARS < len(t.a["downbeats"])

    def _choose_out_bar(self, t: Track) -> int:
        """훅(반복되는 보컬 구간)이 끝나는 마디에서 빠짐. A 보컬은 out_bar 후 4마디까지 들리므로
        out_bar = 훅 끝 - 4. 범위 안에 훅 끝이 없으면 예전처럼 드럼 진입 후 32마디(대기 4곡+면 24)."""
        with self.lock:
            waiting = sum(r.status in ("ready", "queued", "fetching", "analyzing") for r in self.requests)
        mi, nb = t.a["mix_in_bar"], len(t.a["downbeats"])
        hard_max = min(t.a["mix_out_bar"], nb - BLEND_BARS - 1)
        with self.lock:
            ready_n = sum(r.status == "ready" for r in self.requests)
        short = (waiting >= 4) if HAS_GPU else (ready_n >= 4)   # CPU면 준비 끝난 곡이 밀릴 때만 짧게
        sec, sec_lo, sec_hi = PLAY_SEC_SHORT if short else PLAY_SEC
        bar_s = float(np.median(np.diff(t.a["downbeats"])))   # 실제 마디 길이 (bpm은 반/배속일 수 있음)
        bars_for = lambda sec: max(8, int(round(sec / bar_s / 4)) * 4)   # 초 → 4마디 단위
        target = bars_for(sec)
        if HAS_GPU:
            target = min(MIN_PLAY_BARS + (0 if short else 8), target)
        fallback = min(hard_max, mi + max(target, 8))
        try:
            h = np.array(analyze.hook_profile(t.id))
        except Exception:
            traceback.print_exc()
            return fallback
        lo = mi + bars_for(sec_lo)                                           # 훅 끝(E) 허용 범위
        hi = mi + bars_for(sec_hi) + 4
        best, best_s = None, -1e9
        for E in range(lo, min(hi, hard_max + 4) + 1):
            if E + 4 > len(h):
                break
            before, after = h[E - 4:E].mean(), h[E:E + 4].mean()
            if before < 0.45 or before - after < 0.25:
                continue
            sc = before - after + (0.1 if (E - mi) % 4 == 0 else 0) - 0.12 * abs(E - 4 - mi - target) / 8
            if sc > best_s:
                best, best_s = E, sc
        if best is None:
            self.exit_reason = "마디수"
            return fallback
        self.exit_reason = f"훅 끝(마디 {best})"
        return min(hard_max, max(best - 4, mi + 8))

    # ---- 메인 루프 ----
    def _loop(self):
        while True:
            try:
                self._tick()
            except Exception:
                traceback.print_exc()
            time.sleep(0.25)

    def _tick(self):
        pos = self.out.pos
        if self.tape.end - pos > LOOKAHEAD * SR:
            return
        if self.cur is None:
            nxt = self._pick_next()
            if nxt is None:
                return
            tid, req = nxt
            t = Track(tid, json.loads((CACHE / tid / "meta.json").read_text()),
                      json.loads((CACHE / tid / "analysis.json").read_text())).load(1.0)
            self._set_playing(t, req)
            self.cur_origin = max(self.tape.end, pos)  # 첫 곡: 지금 바로 처음부터
            if self.tape.end < self.cur_origin:
                self.tape.append(np.zeros((self.cur_origin - self.tape.end, 2), np.float32))
            self.cur_src = 0
            self.eff_bpm = t.a["bpm"]
            self.cur_out_bar = self._choose_out_bar(t)
            self._tl_add(t, req, self.tape.end, None, 0, 0)
            self._render_body_to(t.bar_t(self.cur_out_bar))
            return

        nxt = self._pick_next()
        if nxt is None:
            if self._can_extend():
                self.cur_out_bar += 8
                self._render_body_to(self.cur.bar_t(self.cur_out_bar))
            else:  # 더 틀 곡이 없음 → 끝까지
                self._render_body_to(len(self.cur.audio) / SR)
                self._tl_end(self.tape.end)
                self.cur = None
            return
        tid, req = nxt
        self._transition_to(tid, req)

    def _render_body_to(self, t_sec: float):
        end = min(int(round(t_sec * SR)), len(self.cur.audio))
        if end > self.cur_src:
            self.tape.append(self.cur.audio[self.cur_src:end])
            self.cur_src = end

    def _set_playing(self, t: Track, req: Request | None):
        with self.lock:
            if self.cur_req:
                self.cur_req.status = "played"
            if req:
                req.status = "playing"
            self.cur, self.cur_req = t, req
            self.history.append(t.id)

    def _transition_to(self, tid: str, req: Request | None):
        A = self.cur
        a = json.loads((CACHE / tid / "analysis.json").read_text())
        r, diff = tempo_match(self.eff_bpm, a["bpm"])
        blend = diff <= BLEND_MAX
        B = Track(tid, json.loads((CACHE / tid / "meta.json").read_text()), a).load(r if blend else 1.0)
        spb, n_spb = A.bar_len * SR, B.bar_len * SR
        b0 = int(round(B.bar_t(B.a["mix_in_bar"]) * SR))
        ob = self.cur_out_bar
        if blend:
            key_ok = camelot_ok(A.a["camelot"], B.a["camelot"])
            self._render_body_to(A.bar_t(ob))
            a_end = self.cur_src
            n = int(round(BLEND_BARS * spb))
            out_env, in_env = blend_env(key_ok)
            pa = apply_stem_gains(A, a_end, n, spb, out_env)
            pb = apply_stem_gains(B, b0, n, n_spb, in_env)
            m = min(len(pa), len(pb))
            block, b_off, b_src_after = pa[:m] + pb[:m], 0, b0 + m
            kind = "blend"
        else:
            cut_bar = ob + 4 if ob + 4 < len(A.a["downbeats"]) else ob
            a_cut = int(round(A.bar_t(cut_bar) * SR))
            beat = int(round(spb / 4))
            self._render_body_to((a_cut - beat) / SR)
            tail = echo_out(A.audio[self.cur_src:self.cur_src + beat], beat, int(2 * spb))
            seg = B.audio[b0:b0 + int(2 * n_spb)]
            block = np.zeros((beat + len(seg), 2), np.float32)
            k = min(len(tail), len(block))
            block[:k] += tail[:k]
            block[beat:] += seg
            b_off, b_src_after = beat, b0 + len(seg)
            kind = "cut"
        block_start = self.tape.end
        self._tl_end(block_start + (len(block) if kind == "blend" else b_off), fade_from=block_start)
        self.tape.append(block)
        self._set_playing(B, req)
        self.eff_bpm = B.bpm
        self.cur_origin = block_start + b_off - b0
        self.cur_src = b_src_after
        self.cur_out_bar = self._choose_out_bar(B)
        self._tl_add(B, req, block_start + b_off, block_start + (len(block) if kind == "blend" else b_off),
                     0, 0, kind=kind)
        self._render_body_to(B.bar_t(self.cur_out_bar))
        print(f"[DJ] {kind}: {A.meta['title']} → {B.meta['title']}  {A.bpm:.1f}→{B.bpm:.1f} "
              f"| 전환 {block_start / SR:.1f}s, B 본문 끝 {self.tape.end / SR:.1f}s (out_bar {self.cur_out_bar}, {getattr(self, 'exit_reason', '')})", flush=True)

    # ---- 타임라인 (지금 재생·빔영상) ----
    def _tl_add(self, t: Track, req, out0, fade_end, *_, kind="start"):
        self.timeline.append({
            "track": t, "id": t.id, "req": req, "origin": self.cur_origin, "ratio": t.ratio,
            "out0": out0 if fade_end is None else out0, "fade_end": fade_end or out0,
            "out1": None, "fade_from": None, "kind": kind,
        })
        self.timeline = self.timeline[-6:]

    def _tl_end(self, out1, fade_from=None):
        if self.timeline:
            e = self.timeline[-1]
            e["out1"], e["fade_from"] = out1, fade_from if fade_from is not None else out1

    def _gain(self, e, p) -> float:
        if p < e["out0"] or (e["out1"] is not None and p >= e["out1"]):
            return 0.0
        g = 1.0
        if e["fade_end"] > e["out0"] and p < e["fade_end"]:
            g = (p - e["out0"]) / (e["fade_end"] - e["out0"])
        if e["out1"] is not None and p >= e["fade_from"]:
            g = min(g, (e["out1"] - p) / max(e["out1"] - e["fade_from"], 1))
        return g

    def _visual(self, tid):
        if tid not in self._vis_cache:
            v = json.loads((CACHE / tid / "visual.json").read_text())
            self._vis_cache[tid] = {k: (np.array(x, np.float32) if k != "hz" else x) for k, x in v.items()}
            if len(self._vis_cache) > 8:
                self._vis_cache.pop(next(iter(self._vis_cache)))
        return self._vis_cache[tid]

    def frame(self) -> dict:
        """빔영상 1프레임 데이터 (출력 레이턴시 보정된 실제 들리는 위치 기준)."""
        p = self.out.pos - int(self.out.latency * SR)
        feats = {k: 0.0 for k in ("kick", "snare", "hat", "bass", "vox", "melody", "energy")}
        main, main_g = None, -1
        for e in list(self.timeline):
            g = self._gain(e, p)
            if g <= 0:
                continue
            src_t = (p - e["origin"]) / SR * e["ratio"]  # 원곡 시간
            v = self._visual(e["id"])
            i = int(src_t * v["hz"])
            for k in feats:
                arr = v[k]
                if 0 <= i < len(arr):
                    feats[k] += g * float(arr[i])
            if g > main_g:
                main, main_g, main_t = e, g, src_t
        out = {"t": p / SR, **{k: round(v, 3) for k, v in feats.items()}}
        if main:
            a = main["track"].a
            beats = a["beats"]
            bi = int(np.searchsorted(beats, main_t)) - 1
            if 0 <= bi < len(beats) - 1:
                out["beat_phase"] = (main_t - beats[bi]) / (beats[bi + 1] - beats[bi])
            db = a["downbeats"]
            bar = int(np.searchsorted(db, main_t)) - 1
            out["bar"] = bar
            sec = None
            nxt_high = None
            for s in a["sections"]:
                if s["t"] <= main_t:
                    sec = s
                elif s["label"].startswith("high") and nxt_high is None and (not sec or not sec["label"].startswith("high")):
                    nxt_high = s["t"] - main_t
            out["section"] = sec["label"] if sec else "low"
            out["to_drop"] = round(nxt_high / main["ratio"], 2) if nxt_high is not None else None
            out["bpm"] = round(a["bpm"] * main["ratio"], 1)
            out["now"] = self._np(main)
        return out

    def _np(self, e):
        m = e["track"].meta
        return {"id": e["id"], "title": m["title"], "artist": m["artist"], "art": m.get("art", ""),
                "by": e["req"].names if e["req"] else ["AI DJ"], "key": e["track"].a["key"]}

    def state(self) -> dict:
        with self.lock:
            q = [r for r in self.requests if r.status in ("queued", "fetching", "analyzing", "ready")]
            # 예상 순서: 대기시간 순(스케줄러가 실제론 템포 흐름 따라 조금 바꿈)
            q.sort(key=lambda r: (-(len(r.names)), r.t_req))
            now = self.frame().get("now")
            cur_left = max(0.0, (self.tape.end - self.out.pos) / SR) if self.cur else 0
            eta, out = cur_left, []
            for r in q:
                d = r.public()
                d["eta"] = int(eta)
                out.append(d)
                eta += 100  # 곡당 평균 재생 약 100초 가정
            played = [r.public() for r in self.requests if r.status == "played"][-10:]
        return {"now": now, "queue": out, "played": played[::-1]}
