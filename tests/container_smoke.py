"""Feed this script to an isolated Docker container via python -, no bind mount."""

import asyncio
import io
import json
import os
from pathlib import Path
import subprocess
import time

import httpx
import websockets
import av

assert not Path("/app/.env").exists()
assert os.geteuid() != 0
assert os.environ.get("WHISPER_OFFLINE") == "true"
origin = "http://127.0.0.1:8000"


async def test_ws(token):
    async with websockets.connect(
        "ws://127.0.0.1:8000/ws/audio?v=2",
        origin=origin,
        additional_headers={"Cookie": "voicebot_session=" + token},
        proxy=None,
    ) as ws:
        assert "session_init" in await ws.recv()
        await ws.send('{"type":"ping"}')
        assert "pong" in await ws.recv()
        await ws.send(json.dumps({"type": "preview", "voice": "vi-VN-HoaiMyNeural", "rate": "+0%"}))
        mp3 = bytearray()
        fallback = 0
        while True:
            event = await asyncio.wait_for(ws.recv(), 40)
            if isinstance(event, bytes):
                assert event.startswith(b"VB2")
                mp3.extend(event[23:])
                continue
            kind = json.loads(event)["type"]
            assert kind not in ("error", "tts_error")
            if kind == "tts_fallback":
                fallback += 1
            if kind == "tts_all_done":
                break
        assert fallback == 1
        with av.open(io.BytesIO(mp3)) as audio:
            assert sum(frame.samples for frame in audio.decode(audio=0)) > 8000
        print("Docker offline Vietnamese speech decoded", len(mp3), "bytes", flush=True)


proc = subprocess.Popen(["python", "main.py"])
try:
    with httpx.Client(base_url=origin, trust_env=False, timeout=3) as c:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("Server failed")
            try:
                if c.get("/health").is_success:
                    break
            except httpx.ConnectError:
                pass
            time.sleep(0.25)
        config = c.get("/ready").json()
        print("readiness", config, flush=True)
        assert config["vad"] == "onnx" and config["stt"] == "unavailable" and config["tts_local"]
        assert c.get("/").is_success
        assert c.post("/api/auth/demo").is_success
        asyncio.run(test_ws(c.cookies["voicebot_session"]))
        assert c.post("/api/auth/logout").is_success
        print("Docker offline startup / SQLite / WebSocket / logout OK")
finally:
    proc.terminate()
    proc.wait(10)
