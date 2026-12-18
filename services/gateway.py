import asyncio
import json
import logging
import os
import struct
import time
from collections import deque
from contextlib import suppress
from typing import Literal

import numpy as np
from fastapi import HTTPException, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.websockets import WebSocketState

from audio_processing.vad import SileroVADDetector
from services.store import new_id

log = logging.getLogger(__name__)


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    voice: Literal["vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"] = "vi-VN-HoaiMyNeural"
    rate: str = Field(default="+0%", pattern=r"^(?:\+(?:[0-9]|[12][0-9]|30)|-(?:[1-9]|1[0-9]|20))%$")
    threshold: float = Field(default=0.50, ge=0.25, le=0.95)
    silence_duration_ms: int = Field(default=700, ge=300, le=2500)
    stt_mode: Literal["auto", "local"] = "auto"

    @classmethod
    def from_env(cls):
        return cls(
            voice=os.getenv("TTS_VOICE", "vi-VN-HoaiMyNeural"),
            rate=os.getenv("TTS_RATE", "+0%"),
            threshold=float(os.getenv("VAD_CONFIDENCE_THRESHOLD", ".5")),
            silence_duration_ms=int(os.getenv("VAD_SILENCE_DURATION_MS", "700")),
            stt_mode=os.getenv("STT_MODE", "auto"),
        )


class Connection:
    """A single receive loop owns the active turn. Never reuse turn IDs."""

    def __init__(self, ws, user, token):
        self.ws, self.user, self.token = ws, user, token
        self.state = ws.app.state
        self.db = self.state.store
        self.uid = user["id"]
        self.v2 = ws.query_params.get("v") == "2"
        self.sid = ws.query_params.get("session_id")
        self.settings = self.state.settings
        self.vad = SileroVADDetector(model=self.state.vad, min_speech_duration_ms=self.state.min_speech)
        self.configure(self.settings)
        self.active = self.task = None
        self.lock = asyncio.Lock()
        self.events, self.prompts = deque(), deque()
        self.deadline = time.monotonic() + self.state.idle
        self.bytes = 0
        self.window = time.monotonic()

    def configure(self, settings):
        self.settings = settings
        self.vad.threshold = settings.threshold
        self.vad.min_silence_samples = settings.silence_duration_ms * 16

    async def send(self, event, **fields):
        async with self.lock:
            await asyncio.wait_for(self.ws.send_json(dict(type=event, session_id=self.sid, **fields)), 8)

    async def audio(self, tid, idx, chunk):
        packet = struct.pack(">3s16sI", b"VB2", bytes.fromhex(tid), idx) + chunk if self.v2 else chunk
        async with self.lock:
            await asyncio.wait_for(self.ws.send_bytes(packet), 8)

    async def cancel(self, reason, notify=True):
        turn, task = self.active, self.task
        self.active = self.task = None
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.vad.set_bot_state(False)
        if turn:
            self.db.finish(turn.tid, turn.reply, "interrupted")
            if notify:
                await self.send(
                    "interrupt",
                    turn_id=turn.tid,
                    reason=reason,
                    vad_barge_ms=self.vad.last_barge_ms if reason == "barge_in" else None,
                )

    async def start(self, kind, value, request_id=None, settings=None):
        from services.turn import Turn

        now = time.monotonic()
        while self.prompts and now - self.prompts[0] > 60:
            self.prompts.popleft()
        if len(self.prompts) >= (15 if self.user["role"] == "guest" else 40):
            return await self.send("error", code="rate_limit", request_id=request_id)
        self.prompts.append(now)
        await self.cancel("replaced")
        turn = Turn(self, new_id(), kind, value, settings or self.settings)
        self.active = turn
        self.vad.set_bot_state(False, True)
        if self.v2:
            bounds = self.vad.last_span if kind == "voice" else None
            await self.send(
                "turn_start",
                turn_id=turn.tid,
                kind=kind,
                request_id=request_id,
                span=bounds,
                capture_id=self.vad.capture_id,
            )
        self.task = asyncio.create_task(turn.run())

    async def control(self, data):
        if not isinstance(data, dict):
            raise ValueError()
        event = data.get("type")
        tid = data.get("turn_id")
        rid = data.get("request_id")
        if rid is not None and (not isinstance(rid, str) or len(rid) > 64):
            raise ValueError()
        if event == "ping":
            await self.send("pong")
        elif event == "set_session":
            sid = data.get("session_id")
            if not self.db.owns(self.uid, sid):
                return await self.send("error", code="session_denied")
            if sid != self.sid:
                await self.cancel("changed")
                self.vad.reset_capture()
                self.sid = sid
            await self.send("session_set")
        elif event == "update_settings":
            attrs = {k: v for k, v in data.items() if k not in ("type", "request_id")}
            self.configure(Settings(**{**self.settings.model_dump(), **attrs}))
            await self.send("settings_applied", request_id=rid, **self.settings.model_dump())
        elif event == "user_text":
            value = data.get("text")
            if not isinstance(value, str) or not 0 < len(value.strip()) <= 2000:
                raise ValueError()
            await self.start("text", value.strip(), rid)
        elif event == "preview":
            preview = Settings(voice=data.get("voice"), rate=data.get("rate"))
            await self.start("preview", "Xin chào, mình có thể giúp gì cho bạn hôm nay?", rid, preview)
        elif event == "read_again":
            source = data.get("source")
            if not isinstance(source, str) or not (reply := self.db.answer(self.uid, self.sid, source)):
                raise ValueError()
            await self.start("replay", reply, rid)
        elif event == "mic_start":
            self.voicing = False
            self.vad.reset_capture(rid)
        elif event == "mic_stop":
            self.voicing = False
            self.vad.reset_capture()
        elif event == "force_utterance_complete":
            audio = self.vad.flush()
            self.voicing = False
            if self.v2:
                await self.send("vad_activity", is_speaking=False)
            if audio is not None:
                await self.start("voice", audio, rid)
            elif self.v2:
                await self.send("no_speech", request_id=rid)
        elif event in (
            "client_interrupt",
            "playback_started",
            "playback_ended",
            "playback_failed",
            "playback_paused",
        ):
            turn = self.active
            if not turn or (self.v2 and tid != turn.tid) or (tid and tid != turn.tid):
                return
            if event == "client_interrupt":
                await self.cancel("manual")
            elif event == "playback_started":
                self.vad.set_bot_state(True)
            elif event == "playback_paused":
                self.vad.set_bot_state(False, True)
            elif event == "playback_failed":
                await self.cancel("playback_failed")
            elif turn.sent:
                self.db.finish(
                    turn.tid,
                    turn.reply,
                    "error" if turn.failed or data.get("failed") is True else "complete",
                )
                self.active = None
                self.vad.set_bot_state(False)
                await self.send("status", status="idle" if self.v2 else "listening", turn_id=turn.tid)
        else:
            raise ValueError()

    async def pcm(self, raw):
        if not raw or len(raw) > 16384 or len(raw) % 2:
            raise ValueError()
        active, audio, barge = self.vad.process_chunk(
            np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        )
        if barge:
            await self.cancel("barge_in")
        if active != getattr(self, "voicing", False):
            self.voicing = active
            await self.send("vad_activity", is_speaking=active)
        if audio is not None:
            if self.vad.truncated:
                await self.send("duration_limit")
            await self.start("voice", audio)

    async def run(self):
        await self.ws.accept()
        close_code = 1000
        try:
            if self.sid is None:
                self.sid = self.db.new_chat(self.user)
            if not self.db.owns(self.uid, self.sid):
                await self.send("error", code="session_denied")
                return
            await self.send("session_init", protocol=2 if self.v2 else 1, **self.settings.model_dump())
            while True:
                wait = min(1, max(0, self.deadline - time.monotonic()))
                try:
                    message = await asyncio.wait_for(self.ws.receive(), wait)
                except asyncio.TimeoutError:
                    message = None
                self.db.identify(self.token)
                if not self.db.owns(self.uid, self.sid):
                    await self.send("error", code="session_denied")
                    return
                now = time.monotonic()
                if self.active and self.active.sent and now - self.active.sent > 120:
                    await self.cancel("playback_timeout")
                if now >= self.deadline:
                    await self.send("timeout")
                    return
                if not message:
                    continue
                if message["type"] == "websocket.disconnect":
                    return
                self.deadline = now + self.state.idle
                if now - self.window >= 1:
                    self.bytes, self.window = 0, now
                    self.events.clear()
                self.events.append(now)
                self.bytes += len(message.get("bytes") or b"")
                if len(self.events) > 180 or self.bytes > 128000:
                    close_code = 4429
                    return
                try:
                    if message.get("text") is not None:
                        if len(message["text"]) > 8192:
                            raise ValueError()
                        await self.control(json.loads(message["text"]))
                    else:
                        await self.pcm(message["bytes"])
                except (ValueError, TypeError, ValidationError, RecursionError):
                    await self.send("error", code="invalid")
        except HTTPException as exc:
            close_code = 4401 if exc.status_code == 401 else 4409
        except (WebSocketDisconnect, asyncio.TimeoutError):
            pass
        except Exception as exc:
            log.warning("connection: %s", type(exc).__name__)
            close_code = 1011
        finally:
            await self.cancel("closed", False)
            if self.ws.application_state == WebSocketState.CONNECTED:
                with suppress(Exception):
                    await self.ws.close(close_code)
