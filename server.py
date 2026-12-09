"""AI DJ 서버: 신청 페이지(/), 빔 화면(/screen), API, 빔영상 웹소켓.

실행: .venv/bin/python server.py [--fake] [--device N] [--port 8000]
"""
import argparse
import asyncio
import io
import socket
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request as HReq, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import acquire
import engine

ROOT = Path(__file__).parent
MAX_PENDING_PER_IP = 3
MAX_DURATION = 8 * 60

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true", help="스피커 없이 테스트")
ap.add_argument("--device", default=None)
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--playlist", default=str(ROOT / "playlists" / "kr_club.txt"),
                help="신청곡 없을 때 틀 플리 (한 줄=검색어), 빈 값이면 받아둔 곡 전체")
args, _ = ap.parse_known_args()

if args.fake:
    eng = engine.Engine(lambda tape: engine.FakeOut(tape), playlist=args.playlist or None)
else:
    dev = int(args.device) if args.device and args.device.isdigit() else args.device
    eng = engine.Engine(lambda tape: engine.SoundOut(tape, device=dev), playlist=args.playlist or None)

app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


@app.get("/")
def page_request():
    return FileResponse(ROOT / "static" / "request.html")


@app.get("/screen")
def page_screen():
    return FileResponse(ROOT / "static" / "screen.html")


@app.get("/qr.png")
def qr():
    import qrcode
    img = qrcode.make(f"http://{lan_ip()}:{args.port}/", border=1)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


_search_cache: dict = {}


@app.get("/api/search")
async def search(q: str):
    q = q.strip()[:80]
    if not q:
        return []
    if q in _search_cache:
        return _search_cache[q]
    res = await asyncio.to_thread(acquire.search, q, 8)
    res = [r for r in res if (r.get("duration") or 0) <= MAX_DURATION]
    for r in res:
        r["cached"] = engine.is_ready(r["id"])
    _search_cache[q] = res
    return res


class ReqBody(BaseModel):
    id: str
    title: str
    artist: str
    duration: float | None = None
    art: str = ""
    name: str = ""


@app.post("/api/request")
def make_request(body: ReqBody, request: HReq):
    ip = request.client.host if request.client else ""
    if eng.pending_by_ip(ip) >= MAX_PENDING_PER_IP:
        raise HTTPException(429, f"신청은 한 사람당 {MAX_PENDING_PER_IP}곡까지 대기할 수 있어요")
    meta = body.model_dump()
    name = (meta.pop("name") or "").strip()[:12]
    r = eng.request(meta, name, ip)
    return r.public()


@app.get("/api/state")
def state():
    return eng.state()


@app.websocket("/ws")
async def ws(sock: WebSocket):
    """빔 화면: 60fps로 현재 들리는 위치의 음악 특징 전송."""
    await sock.accept()
    try:
        last_state = 0.0
        while True:
            f = eng.frame()
            if time.time() - last_state > 2:
                f["state"] = eng.state()
                last_state = time.time()
            await sock.send_json(f)
            await asyncio.sleep(1 / 60)
    except (WebSocketDisconnect, RuntimeError):
        pass


if __name__ == "__main__":
    print(f"신청 페이지:  http://{lan_ip()}:{args.port}/")
    print(f"빔 화면:      http://localhost:{args.port}/screen")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
