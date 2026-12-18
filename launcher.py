"""Local Windows launcher: the API and browser share a single origin."""

import json
import os
import socket
import threading
import time
import webbrowser
from urllib.request import ProxyHandler, build_opener

from dotenv import load_dotenv
import uvicorn

load_dotenv()
port = int(os.getenv("PORT", "8000"))
address = f"http://127.0.0.1:{port}/"


def ready():
    try:
        with build_opener(ProxyHandler({})).open(address + "ready", timeout=1) as response:
            return json.load(response).get("chat_configured") is True
    except (ValueError, OSError, AttributeError):
        return False


def wait_until_ready(server):
    for _ in range(600):
        if ready():
            print("Voicebot:", address)
            webbrowser.open(address)
            return
        if server.should_exit:
            return
        time.sleep(1)
    print("Readiness timeout. Check N8N_WEBHOOK_URL, the model cache and /ready.")


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.settimeout(0.4)
        busy = sock.connect_ex(("127.0.0.1", port)) == 0
    if busy:
        if ready():
            print("An instance is already listening.")
            webbrowser.open(address)
            raise SystemExit(0)
        raise SystemExit("Port busy. Stop the old instance or change PORT and ALLOWED_ORIGINS.")
    server = uvicorn.Server(
        uvicorn.Config(
            "main:app", host="127.0.0.1", port=port, ws_max_size=65536, ws_max_queue=8, access_log=False
        )
    )
    threading.Thread(target=wait_until_ready, args=(server,), daemon=True).start()
    server.run()
    if not server.started:
        raise SystemExit(1)
