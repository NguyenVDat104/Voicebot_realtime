"""Local-only integration fixture. Never load user configuration or network providers."""

import asyncio
import os
import subprocess
import sys
from contextlib import asynccontextmanager
import uvicorn

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from main import create_app


class Brain:
    async def stream_message(self, sid, text):
        if text == "slow":
            await asyncio.sleep(4)
        yield "Mình đã nghe bạn. "
        await asyncio.sleep(0.09)
        yield "Chúng ta cùng thử nhé!"


class STT:
    model = None
    groq_api_key = None

    async def transcribe(self, samples, **kw):
        await asyncio.sleep(0.04)
        return "Xin chào."


class TTS:
    def __init__(self):
        self.mp3 = subprocess.check_output(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.26",
                "-f",
                "mp3",
                "pipe:1",
            ]
        )

    async def stream_audio_chunks(self, text, **kw):
        await asyncio.sleep(0.02)
        yield self.mp3


if __name__ == "__main__":
    port = int(sys.argv[1])
    app = create_app(db_path=":memory:", offline=True, origins=[f"http://127.0.0.1:{port}"])
    original = app.router.lifespan_context

    @asynccontextmanager
    async def isolated(app):
        async with original(app):
            app.state.stt, app.state.brain, app.state.tts = STT(), Brain(), TTS()
            yield

    app.router.lifespan_context = isolated

    @app.get("/fixture")
    async def fixture():
        return {"offline": True}

    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)
