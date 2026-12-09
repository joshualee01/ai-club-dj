"""곡 확보 모듈: 검색 → 음원 다운로드 → wav 캐시.

음원 소스는 이 파일만 갈아끼우면 되게 분리해둠 (나중에 라이선스 DJ 스트리밍으로 교체).
현재 소스: YouTube 검색 → 원곡 오디오 후보 점수화(Official Audio/Topic 우선).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

# 원곡이 아닌 버전 걸러내기
BAD = re.compile(r"lyric|live|골든디스크|golden disc|시상식|제\d+회|\bmma\b|\bmama\b|award|studio version|type beat|\[free\]|\bfree\b|beat tape|dance practice|choreograph|안무|릴레이|relay dance|kbs|mbc|sbs|mnet|jtbc|sketchbook|스케치북|더 시즌즈|방송|inkigayo|인기가요|music bank|뮤직뱅크|countdown|엠카|stage|무대|\| [a-z]+ tv|remix|sped|slowed|reverb|nightcore|8d|cover|karaoke|instrumental|"
                 r"visuali[sz]er|music video|official video|\bmv\b|extended|loop|hour|mashup|bass boost|"
                 r"reaction|reacts|tutorial|#|가사|라이브|커버|1시간|축제|온스테이지|stadium|festival|perform|"
                 r"concert|tour|grammy|super ?bowl|half ?time|\b4k\b|\bhd\b|@|\bx\b|^\d{6}|sub\b|자막|和訳|\d+ ?hz|\bep\.|show me the money|쇼미|페스티벌|공연|직캠|fancam|\d{4}\.\d{2}\.\d{2}|subtitulado|çeviri|ceviri|traduc|legendad|letra|перевод|中字|中文|español|türkçe|arabic|مترجم|lời việt|vietsub|español", re.I)


def _tokens(t: str) -> set[str]:
    return {w for w in re.findall(r"\w+", t.lower()) if len(w) > 1}


def _match(r: dict, query: str) -> float:
    q = _tokens(query)
    return len(q & _tokens((r.get("title") or "") + " " + (r.get("channel") or ""))) / max(len(q), 1)


def _score(r: dict, query: str, mode_dur: float | None = None) -> float:
    title, ch = r.get("title") or "", r.get("channel") or ""
    s = 0.0
    q = _tokens(query)
    if q:  # 검색어 단어가 제목/채널에 얼마나 들어있나
        s += 16 * _match(r, query) - 10
    if BAD.search(title) and not BAD.search(query):
        s -= 10
    if re.search(r"clean", title, re.I) and "clean" not in query.lower():
        s -= 5
    if "official audio" in title.lower():
        s += 4
    if ch.endswith(" - Topic"):
        s += 3
    if ch and ch.lower() in title.lower():  # 아티스트 본인 채널
        s += 3
    d = r.get("duration") or 0
    if not 90 <= d <= 480:
        s -= 8
    if mode_dur and abs(d - mode_dur) > 4:  # 원곡 길이와 다르면 MV/편집본일 확률↑
        s -= 6
    return s


def _mode_duration(entries: list[dict], query: str) -> float | None:
    """깨끗한 후보들이 가장 많이 동의하는 길이 = 원곡 길이."""
    ds = [e.get("duration") for e in entries
          if e.get("duration") and _match(e, query) >= 0.99 and _score(e, query) > 0]
    if not ds:
        return None
    return max(ds, key=lambda d: sum(abs(d - x) <= 3 for x in ds))


def search(query: str, limit: int = 8) -> list[dict]:
    """키오스크 검색용. 원곡 오디오 후보를 점수순으로 반환."""
    p = subprocess.run(
        [sys.executable, "-m", "yt_dlp", "--flat-playlist", "-J", "--no-warnings",
         f"ytsearch20:{query}"], capture_output=True, text=True, timeout=60)
    entries = json.loads(p.stdout).get("entries") or []
    md = _mode_duration(entries, query)
    entries.sort(key=lambda r: -_score(r, query, md))
    out = []
    for r in entries:
        if _score(r, query, md) <= -3:
            continue
        title, ch = r.get("title") or "", (r.get("channel") or "").removesuffix(" - Topic")
        if " - " in title:
            artist, song = title.split(" - ", 1)
        else:
            artist, song = ch, title
        song = re.sub(r"\s*[\(\[]official (audio|music)[\)\]]", "", song, flags=re.I)
        out.append({
            "id": r["id"], "title": song.strip(), "artist": artist.strip(),
            "duration": r.get("duration"),
            "art": f"https://i.ytimg.com/vi/{r['id']}/hqdefault.jpg",
        })
        if len(out) >= limit:
            break
    return out


def track_dir(track_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", track_id)
    d = CACHE / safe
    d.mkdir(exist_ok=True)
    return d


def fetch(meta: dict) -> Path:
    """음원 확보. 캐시에 있으면 그대로 반환."""
    d = track_dir(meta["id"])
    wav = d / "audio.wav"
    if wav.exists():
        return wav
    url = f"https://www.youtube.com/watch?v={meta['id']}"
    subprocess.run(
        [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f", "bestaudio",
         "-x", "--audio-format", "wav", "--postprocessor-args", "ffmpeg:-ar 44100 -ac 2",
         "-o", str(d / "audio.%(ext)s"), url],
        check=True,
    )
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return wav


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Travis Scott FE!N"
    res = search(q)
    for r in res:
        print(r["id"], "|", r["artist"], "-", r["title"], r["duration"])
