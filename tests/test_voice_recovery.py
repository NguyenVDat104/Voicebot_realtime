import asyncio
import io
import os
import threading
import unittest
from unittest.mock import AsyncMock, patch

import av
import numpy as np

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from audio_processing import tts
from audio_processing.local_tts import LocalVietnamese


def sample_mp3(silent=False):
    data = io.BytesIO()
    with av.open(data, "w", "mp3") as audio:
        stream = audio.add_stream("libmp3lame", rate=24000)
        stream.layout = "mono"
        samples = np.sin(np.arange(6000) * 0.1).astype("float32")
        if silent:
            samples.fill(0)
        frame = av.AudioFrame.from_ndarray(samples[None, :], format="flt", layout="mono")
        frame.sample_rate = 24000
        audio.mux(stream.encode(frame))
        audio.mux(stream.encode(None))
    return data.getvalue()


async def collect(stream):
    return b"".join([chunk async for chunk in stream])


class Recovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.mp3 = sample_mp3()
        self.backup = AsyncMock(return_value=self.mp3)
        self.tts = tts.EdgeTTSStreamer(local=self.backup)
        self.route = tts.VoiceRoute("0123456789abcdef")

    async def render(self, route=None):
        return await collect(
            self.tts.stream_audio_chunks(
                "Nội dung riêng", voice="vi-VN-NamMinhNeural", rate="+5%", route=route or self.route
            )
        )

    async def test_preferred_voice_and_no_nested_retries(self):
        async def edge():
            yield {"type": "audio", "data": self.mp3[:320]}
            yield {"type": "audio", "data": self.mp3[320:]}

        with patch.object(tts.edge_tts, "Communicate") as provider:
            provider.return_value.stream = edge
            self.assertEqual(await self.render(), self.mp3)
            self.assertEqual(provider.call_args.kwargs["max_retries"], 0)
            self.assertEqual(provider.call_args.kwargs["voice"], "vi-VN-NamMinhNeural")
        self.assertFalse(self.route.local)
        self.backup.assert_not_awaited()

    async def test_empty_corrupt_partial_disconnect_and_timeout(self):
        for mode in ("empty", "corrupt", "partial", "closed", "timeout", "oversized", "silent"):

            async def edge():
                if mode == "timeout":
                    await asyncio.sleep(10)
                if mode == "partial":
                    yield {"type": "audio", "data": self.mp3[:450]}
                if mode in ("partial", "closed"):
                    raise ConnectionError("private provider details")
                if mode == "corrupt":
                    yield {"type": "audio", "data": b"broken mp3"}
                if mode == "silent":
                    yield {"type": "audio", "data": sample_mp3(silent=True)}
                if mode == "oversized":
                    yield {"type": "audio", "data": bytes(4_000_001)}

            with self.subTest(mode=mode), patch.object(tts.edge_tts, "Communicate") as provider:
                self.route = tts.VoiceRoute("0123456789abcdef")
                self.tts.edge_timeout = 0.06 if mode == "timeout" else 3
                provider.return_value.stream = edge
                with self.assertLogs("audio_processing.tts", "WARNING") as logs:
                    self.assertEqual(await self.render(), self.mp3)
                self.assertTrue(self.route.local)
                self.backup.assert_awaited_with("Nội dung riêng", "+5%")
                self.assertEqual(await self.render(), self.mp3)
                self.assertEqual(provider.call_count, 1)
                log = " ".join(logs.output)
                self.assertIn("01234567", log)
                if mode in ("closed", "partial"):
                    self.assertIn("ConnectionError", log)
                if mode == "empty":
                    self.assertIn("NoAudioReceived", log)
                for secret in ("89abcdef", "private provider", "Nội dung riêng"):
                    self.assertNotIn(secret, log)

    async def test_cancel_during_edge_never_starts_backup(self):
        started = asyncio.Event()
        closed = asyncio.Event()

        async def edge():
            try:
                started.set()
                await asyncio.sleep(10)
                yield {}
            finally:
                closed.set()

        with patch.object(tts.edge_tts, "Communicate") as provider:
            provider.return_value.stream = edge
            task = asyncio.create_task(self.render())
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(closed.is_set())
        self.backup.assert_not_awaited()

    async def test_turns_do_not_share_fallback(self):
        self.route.local = True

        async def edge():
            yield {"type": "audio", "data": self.mp3}

        with patch.object(tts.edge_tts, "Communicate") as provider:
            provider.return_value.stream = edge
            await asyncio.gather(self.render(), self.render(tts.VoiceRoute("other")))
            self.assertEqual(provider.call_count, 1)
        self.backup.assert_awaited_once()

    async def test_cancel_during_inference_keeps_single_worker(self):
        local = object.__new__(LocalVietnamese)
        local.slot = asyncio.Semaphore(1)
        started = threading.Event()
        release = threading.Event()
        calls = []

        def render(text, rate):
            calls.append(text)
            started.set()
            release.wait(timeout=4)
            return text.encode()

        local._render = render
        first = asyncio.create_task(local("old", "+0%"))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(local("new", "+0%"))
            await asyncio.sleep(0.04)
            self.assertEqual(calls, ["old"])
        finally:
            release.set()
        self.assertEqual(await asyncio.wait_for(second, 2), b"new")
        self.assertEqual(calls, ["old", "new"])
        self.assertIsNone(local.worker)

    async def test_bad_local_result_cannot_be_sent_as_audio(self):
        self.route.local = True
        for result in (b"", bytes(4_000_001)):
            self.backup.return_value = result
            with self.assertRaises(ValueError):
                await self.render()

    def test_unpunctuated_text_is_bounded(self):
        long_text = "Giáo dục Việt Nam " * 125
        parts = tts.split_into_sentences(long_text)
        self.assertEqual(" ".join(parts), long_text.strip())
        self.assertTrue(all(len(part) <= 320 for part in parts))
