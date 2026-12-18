"""Use only inside the disposable network-isolated Dockerfile.proxy-test container."""

import asyncio
import os
from pathlib import Path
import ssl
import subprocess
import time

import httpx
import websockets

assert Path("/.dockerenv").exists() and os.environ.get("SECURE_COOKIE") == "true"
directory = Path("/etc/letsencrypt/live/voicebot.example.org")
directory.mkdir(parents=True, exist_ok=False)
cert = directory / "fullchain.pem"
subprocess.run(
    [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-days",
        "1",
        "-keyout",
        str(directory / "privkey.pem"),
        "-out",
        str(cert),
        "-subj",
        "/CN=localhost",
        "-addext",
        "subjectAltName=DNS:localhost",
    ],
    check=True,
    stderr=subprocess.DEVNULL,
)
tls = ssl.create_default_context(cafile=str(cert))
subprocess.run(["nginx", "-t"], check=True)


async def check(cookie):
    async with websockets.connect(
        "wss://localhost/ws/audio?v=2",
        origin="https://localhost",
        additional_headers={"Cookie": "voicebot_session=" + cookie},
        ssl=tls,
        proxy=None,
    ) as ws:
        assert "session_init" in await ws.recv()
        await ws.send('{"type":"ping"}')
        assert "pong" in await ws.recv()


server = subprocess.Popen(["python", "main.py"])
proxy = subprocess.Popen(["nginx", "-g", "daemon off;"])
try:
    with httpx.Client(base_url="https://localhost", trust_env=False, verify=tls) as c:
        for _ in range(120):
            if server.poll() is not None or proxy.poll() is not None:
                raise RuntimeError("Start failed")
            try:
                if c.get("/health").is_success:
                    break
            except httpx.ConnectError:
                pass
            time.sleep(0.25)
        assert c.get("/health").is_success
        data = c.post("/api/auth/demo", headers={"Origin": "https://localhost"})
        assert data.is_success and "secure" in data.headers["set-cookie"].lower()
        asyncio.run(check(c.cookies["voicebot_session"]))
        print("Nginx HTTPS / secure cookie / WSS ping OK")
finally:
    for proc in [proxy, server]:
        proc.terminate()
        proc.wait(10)
