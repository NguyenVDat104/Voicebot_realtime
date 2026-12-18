"""Feed this script to an isolated Docker container via python -, no bind mount."""

import asyncio
import os
from pathlib import Path
import subprocess
import time

import httpx
import websockets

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
        assert config["vad"] == "onnx" and config["stt"] == "unavailable"
        assert c.get("/").is_success
        assert c.post("/api/auth/demo").is_success
        asyncio.run(test_ws(c.cookies["voicebot_session"]))
        assert c.post("/api/auth/logout").is_success
        print("Docker offline startup / SQLite / WebSocket / logout OK")
finally:
    proc.terminate()
    proc.wait(10)
