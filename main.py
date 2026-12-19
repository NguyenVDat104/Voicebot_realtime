"""HTTP entry points and WebSocket admission. Run with one Uvicorn worker."""

import asyncio
import logging
import os
import time
from collections import Counter
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from services.auth import COOKIE, routes
from services.gateway import Connection, Settings
from services.store import Store

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
# Never enable URL/request logging for external clients, even for failed calls.
for name in (
    "httpx",
    "httpcore",
    "faster_whisper",
    "huggingface_hub",
    "edge_tts",
    "piper_tts",
    "uvicorn.access",
):
    logging.getLogger(name).setLevel(logging.CRITICAL)


class SafeSocketLog(logging.Filter):
    def filter(self, record):
        return not (
            record.name.startswith("uvicorn")
            and ("WebSocket" in str(record.msg) or "/ws/audio" in str(record.msg))
        )


logging.getLogger("uvicorn.error").addFilter(SafeSocketLog())


def webhook_url():
    url = os.getenv("N8N_WEBHOOK_URL", "http://localhost:5678/webhook/voicebot")
    parts = urlsplit(url)
    if os.getenv("N8N_HOST_GATEWAY") == "host.docker.internal" and parts.hostname in (
        "localhost",
        "127.0.0.1",
    ):
        host = "host.docker.internal" + (f":{parts.port}" if parts.port else "")
        return parts._replace(netloc=host).geturl()
    return url


def create_app(*, db_path=None, offline=False, origins=None, clock=time.time, idle=120):
    from audio_processing.stt import FasterWhisperSTT
    from audio_processing.tts import EdgeTTSStreamer
    from audio_processing.vad import SileroVADDetector
    from services.n8n_client import N8NClient

    port = os.getenv("PORT", "8000")
    allowed = origins or [
        s.strip().rstrip("/")
        for s in os.getenv("ALLOWED_ORIGINS", f"http://127.0.0.1:{port},http://localhost:{port}").split(
            ","
        )
        if s.strip()
    ]
    if not allowed or any(urlsplit(o).scheme not in ("http", "https") or "*" in o for o in allowed):
        raise ValueError("Invalid ALLOWED_ORIGINS")
    secure = not offline and os.getenv("SECURE_COOKIE", "false").lower() == "true"
    connections = Counter()

    async def cleanup(state):
        while True:
            await asyncio.sleep(60)
            state.store.prune()

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.store = Store(db_path or os.getenv("VOICEBOT_DB", ROOT / "data/voicebot.sqlite3"), clock)
        state.settings = Settings() if offline else Settings.from_env()
        state.idle = idle
        state.stt = state.tts = state.brain = state.vad = None
        state.min_speech = 250
        if not offline:
            url = webhook_url()
            if url and urlsplit(url).scheme in ("http", "https") and urlsplit(url).hostname:
                state.brain = N8NClient(url, float(os.getenv("N8N_TIMEOUT_SECONDS", "30")))
            try:
                from audio_processing.local_tts import LocalVietnamese

                local = await asyncio.to_thread(LocalVietnamese)
            except Exception as exc:
                logging.getLogger(__name__).warning("Piper unavailable: %s", type(exc).__name__)
                local = None
            state.tts = EdgeTTSStreamer(pitch=os.getenv("TTS_PITCH", "+0Hz"), local=local)
            state.min_speech = int(os.getenv("VAD_MIN_SPEECH_DURATION_MS", "250"))
            state.vad = await asyncio.to_thread(SileroVADDetector.load_model)
            state.stt = await asyncio.to_thread(
                FasterWhisperSTT,
                model_size=os.getenv("WHISPER_MODEL_SIZE", "mad1999/pho-whisper-small-ct2"),
                device=os.getenv("WHISPER_DEVICE", "cpu"),
                compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
                beam_size=3,
            )
        task = asyncio.create_task(cleanup(state))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            state.store.db.close()

    app = FastAPI(title="Vietnamese Voicebot", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Owner"],
    )

    @app.middleware("http")
    async def privacy(req: Request, call_next):
        origin = req.headers.get("origin")
        if req.method not in ("GET", "HEAD", "OPTIONS") and origin and origin not in allowed:
            return JSONResponse({}, 403)
        if req.method == "POST":
            length = req.headers.get("content-length", "")
            if not length.isdigit() or len(length) > 6 or int(length) > 8192:
                return JSONResponse({}, 413)
        response = await call_next(req)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Permissions-Policy": "microphone=(self)",
                "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; "
                "frame-ancestors 'none'; media-src 'self' blob:; "
                "connect-src 'self'; style-src 'self' 'unsafe-inline'",
            }
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(req, exc):
        return JSONResponse({"detail": "Kiểm tra thông tin đã nhập."}, 422)

    routes(app, secure)
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "static/index.html")

    @app.get("/health")
    async def health():
        return {"status": "alive"}

    @app.get("/ready")
    async def ready():
        stt = app.state.stt
        local = stt is not None and stt.model is not None
        cloud = bool(stt and stt.groq_api_key)
        chat = app.state.brain is not None
        return JSONResponse(
            {
                "status": "ready" if chat and local else "degraded" if chat else "unavailable",
                "chat_configured": chat,
                "tts_local": getattr(app.state.tts, "local", None) is not None,
                "stt": "groq+local"
                if cloud and local
                else "groq"
                if cloud
                else "local"
                if local
                else "unavailable",
                "vad": "onnx" if app.state.vad is not None else "rms",
            },
            200 if chat else 503,
        )

    @app.websocket("/ws/audio")
    async def websocket_audio_endpoint(ws: WebSocket):
        if ws.headers.get("origin") not in allowed or (secure and ws.url.scheme != "wss"):
            return await ws.close(4403)
        token = ws.cookies.get(COOKIE)
        try:
            user = app.state.store.identify(token)
        except HTTPException:
            return await ws.close(4401)
        uid = user["id"]
        if ws.query_params.get("owner", uid) != uid:
            return await ws.close(4401)
        if sum(connections.values()) >= 32 or connections[uid] >= (1 if user["role"] == "guest" else 3):
            return await ws.close(4429)
        connections[uid] += 1
        try:
            await Connection(ws, user, token).run()
        finally:
            connections[uid] -= 1
            if not connections[uid]:
                del connections[uid]

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        ws_max_size=65536,
        ws_max_queue=8,
        access_log=False,
    )
