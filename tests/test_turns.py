import asyncio
import os
import struct
from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import AsyncMock, patch
import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
import main
from audio_processing import tts

ORIGIN = "http://testserver"
HEADERS = {"origin": ORIGIN}


class Brain:
    def __init__(self):
        self.inputs = []

    async def stream_message(self, sid, text):
        self.inputs.append(text)
        if text == "wait":
            await asyncio.sleep(30)
        yield "Câu thứ nhất. "
        await asyncio.sleep(0.08)
        yield "Câu thứ hai."


class Speech:
    model = None
    groq_api_key = "testing"

    async def transcribe(self, audio, local_only=False):
        return "Đây là tiếng Việt."


class Output:
    async def stream_audio_chunks(self, text, **kwargs):
        yield text.encode()


def receive(ws, kind):
    for _ in range(40):
        m = ws.receive()
        if m.get("type") == "websocket.close":
            raise WebSocketDisconnect(m["code"])
        if "bytes" in m:
            if kind == "binary":
                return m["bytes"]
        else:
            import json

            obj = json.loads(m["text"])
            if obj["type"] == kind:
                return obj
            if obj["type"] == "error":
                raise AssertionError(obj["code"])
    raise AssertionError(kind)


class Turns(TestCase):
    def setUp(self):
        self.clock = 1000
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.app = main.create_app(
            db_path=":memory:", offline=True, origins=[ORIGIN], clock=lambda: self.clock
        )
        self.c = stack.enter_context(TestClient(self.app, headers=HEADERS))
        self.app.state.brain = Brain()
        self.app.state.stt = Speech()
        self.app.state.tts = Output()
        self.c.post("/api/auth/demo")

    def connect(self, version=True, sid=None):
        params = "?v=2" if version else "?v=1"
        if sid:
            params += "&session_id=" + sid
        return self.c.websocket_connect("/ws/audio" + params)

    def test_early_audio_and_late_controls(self):
        with self.connect() as ws:
            sid = ws.receive_json()["session_id"]
            ws.send_json({"type": "user_text", "text": "Một"})
            tid = receive(ws, "turn_start")["turn_id"]
            first = receive(ws, "binary")
            self.assertEqual(first[:23], struct.pack(">3s16sI", b"VB2", bytes.fromhex(tid), 0))
            self.assertEqual(receive(ws, "bot_response")["text"], "Câu thứ nhất. Câu thứ hai.")
            metrics = receive(ws, "latency_metrics")
            self.assertLess(metrics["total_ms"], metrics["llm_ms"])
            self.assertIsNone(metrics["stt_ms"])
            receive(ws, "tts_all_done")
            ws.send_json({"type": "user_text", "text": "Hai"})
            self.assertEqual(receive(ws, "interrupt")["turn_id"], tid)
            next_id = receive(ws, "turn_start")["turn_id"]
            for e in ["playback_ended", "client_interrupt"]:
                ws.send_json({"type": e, "turn_id": tid})
            receive(ws, "tts_all_done")
            for _ in range(2):
                ws.send_json({"type": "playback_ended", "turn_id": next_id})
            self.assertEqual(receive(ws, "status")["status"], "idle")
            ws.send_json({"type": "ping"})
            self.assertEqual(ws.receive_json()["type"], "pong")
            chat = self.c.get("/api/conversations/" + sid).json()
            self.assertEqual([t["status"] for t in chat["turns"]], ["interrupted", "complete"])
            ws.send_json({"type": "read_again", "source": next_id})
            receive(ws, "tts_all_done")
            self.assertEqual(self.app.state.brain.inputs, ["Một", "Hai"])

    def test_legacy_binary_and_complete(self):
        with self.connect(False) as ws:
            ws.receive_json()
            ws.send_json({"type": "user_text", "text": "Cũ"})
            self.assertEqual(receive(ws, "binary"), "Câu thứ nhất.".encode())
            receive(ws, "tts_stream_end")
            receive(ws, "tts_all_done")
            ws.send_json({"type": "playback_ended"})
            self.assertEqual(receive(ws, "status")["status"], "listening")

    def test_two_providers_failed_then_replay_recovers(self):
        backup = AsyncMock(side_effect=ValueError("sensitive local output"))
        self.app.state.tts = tts.EdgeTTSStreamer(local=backup)
        with (
            self.connect() as ws,
            patch.object(
                tts.edge_tts, "Communicate", side_effect=ConnectionError("private response")
            ) as provider,
            self.assertLogs(level="WARNING") as logs,
        ):
            sid = ws.receive_json()["session_id"]
            ws.send_json({"type": "user_text", "text": "Demo"})
            tid = receive(ws, "turn_start")["turn_id"]
            error = receive(ws, "tts_error")
            self.assertEqual((error["code"], error["partial"]), ("unavailable", False))
            receive(ws, "tts_all_done")
            ws.send_json({"type": "playback_ended", "turn_id": tid})
            receive(ws, "status")
            chat = self.c.get("/api/conversations/" + sid).json()
            self.assertEqual(chat["turns"][0]["status"], "error")
            self.assertIn("Câu thứ hai.", chat["turns"][0]["messages"][-1]["text"])
            backup.side_effect = None
            backup.return_value = b"recovered"
            ws.send_json({"type": "read_again", "source": tid})
            self.assertEqual(receive(ws, "tts_fallback")["provider"], "piper")
            self.assertEqual(receive(ws, "binary")[23:], b"recovered")
            self.assertEqual(receive(ws, "binary")[23:], b"recovered")
            receive(ws, "tts_all_done")
            self.assertEqual(self.app.state.brain.inputs, ["Demo"])
            self.assertEqual(provider.call_count, 2)
        for text in ("sensitive", "private", "Câu thứ", "Demo"):
            self.assertNotIn(text, " ".join(logs.output))

    def test_legacy_fallback_preserves_binary_format(self):
        self.app.state.tts = tts.EdgeTTSStreamer(local=AsyncMock(return_value=b"legacy"))
        with (
            self.connect(False) as ws,
            patch.object(tts.edge_tts, "Communicate", side_effect=ConnectionError),
            self.assertLogs("audio_processing.tts"),
        ):
            ws.receive_json()
            ws.send_json({"type": "preview", "voice": "vi-VN-HoaiMyNeural", "rate": "-20%"})
            self.assertEqual(receive(ws, "binary"), b"legacy")
            receive(ws, "tts_all_done")

    def test_no_readable_text_skips_both_voices(self):
        class Symbols:
            async def stream_message(self, *args):
                yield "🎉"

        self.app.state.brain = Symbols()
        with self.connect() as ws:
            ws.receive_json()
            ws.send_json({"type": "user_text", "text": "Test"})
            self.assertEqual(receive(ws, "tts_error")["code"], "no_text")
            receive(ws, "tts_all_done")

    def test_barge_in_keeps_clip(self):
        with self.connect() as ws:
            ws.receive_json()
            ws.send_json({"type": "user_text", "text": "wait"})
            receive(ws, "bot_thinking")
            ws.send_json({"type": "mic_start", "request_id": "test"})
            block = np.full(4000, 8000, dtype="<i2").tobytes()
            ws.send_bytes(block)
            ws.send_bytes(block)
            interrupt = receive(ws, "interrupt")
            self.assertEqual(interrupt["reason"], "barge_in")
            self.assertEqual(interrupt["vad_barge_ms"], 448)
            ws.send_json({"type": "force_utterance_complete"})
            self.assertEqual(receive(ws, "turn_start")["span"], [0, 8000])
            receive(ws, "tts_all_done")
            self.assertEqual(self.app.state.brain.inputs[-1], "Đây là tiếng Việt.")

    def test_settings_reconnect_and_two_clients(self):
        self.c.post(
            "/api/auth/register", json=dict(username="test123", password="temporary", name="Test")
        )
        with self.connect() as a, self.connect() as b:
            sid = a.receive_json()["session_id"]
            self.assertNotEqual(sid, b.receive_json()["session_id"])
            a.send_json(dict(type="update_settings", stt_mode="local", threshold=0.65))
            self.assertEqual(a.receive_json()["threshold"], 0.65)
            b.send_json(dict(type="update_settings", rate="+15%"))
            self.assertEqual(b.receive_json()["threshold"], 0.5)
        with self.connect(sid=sid) as ws:
            self.assertEqual(ws.receive_json()["session_id"], sid)

    def test_timeout(self):
        self.app.state.idle = 0.05
        with self.connect() as ws:
            ws.receive_json()
            self.assertEqual(ws.receive_json()["type"], "timeout")
            self.assertEqual(ws.receive()["type"], "websocket.close")

    def test_expiry_and_logout(self):
        with self.connect() as ws:
            ws.receive_json()
            self.clock += 3601
            ws.send_json({"type": "ping"})
            self.assertEqual(ws.receive()["code"], 4401)
        self.assertEqual(self.c.get("/api/auth/me").status_code, 401)
        self.c.post("/api/auth/demo")
        with self.connect() as ws:
            ws.receive_json()
            self.c.post("/api/auth/logout")
            ws.send_json({"type": "ping"})
            self.assertEqual(ws.receive()["code"], 4401)

    def test_readiness_and_docker(self):
        self.assertEqual(self.c.get("/ready").json()["stt"], "groq")
        self.app.state.stt.groq_api_key = None
        self.assertEqual(self.c.get("/ready").json()["status"], "degraded")
        with patch.dict(
            os.environ,
            N8N_HOST_GATEWAY="host.docker.internal",
            N8N_WEBHOOK_URL="http://localhost:5678/test",
        ):
            self.assertEqual(main.webhook_url(), "http://host.docker.internal:5678/test")

    def test_interruption_during_stt_tts(self):
        class Slow:
            async def transcribe(self, *args, **kwargs):
                await asyncio.sleep(30)

            async def stream_audio_chunks(self, *args, **kwargs):
                await asyncio.sleep(30)
                yield b"late"

        self.app.state.stt = self.app.state.tts = Slow()
        with self.connect() as ws:
            ws.receive_json()
            for stage in ["stt", "tts"]:
                if stage == "stt":
                    ws.send_bytes(np.full(6000, 10000, dtype="<i2").tobytes())
                    ws.send_json({"type": "force_utterance_complete"})
                else:
                    ws.send_json({"type": "user_text", "text": "ok"})
                tid = receive(ws, "turn_start")["turn_id"]
                receive(ws, "status" if stage == "stt" else "tts_sentence_start")
                ws.send_json({"type": "client_interrupt", "turn_id": tid})
                self.assertEqual(receive(ws, "interrupt")["turn_id"], tid)
                ws.send_json({"type": "ping"})
                self.assertEqual(ws.receive_json()["type"], "pong")
