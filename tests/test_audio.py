import os
import unittest
from unittest.mock import patch
import httpx
import numpy as np

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from audio_processing import stt, tts
from audio_processing.vad import SileroVADDetector
from services.n8n_client import N8NClient


class Audio(unittest.TestCase):
    def test_onset_long_voice_and_remainder(self):
        d = SileroVADDetector(model=None)
        voice = np.full(16000 * 10, 0.12, dtype=np.float32)
        self.assertIsNone(d.process_chunk(voice)[1])
        actual = d.flush()
        self.assertEqual(len(actual), len(voice))
        self.assertEqual(d.last_span, (0, len(voice)))
        self.assertIsNone(d.flush())

    def test_silence_short_noise(self):
        d = SileroVADDetector(model=None)
        self.assertIsNone(d.process_chunk(np.full(32000, 0.002))[1])
        d.process_chunk(np.full(1500, 0.06))
        self.assertIsNone(d.flush())

    def test_barge_in(self):
        for playing, windows in [(True, 19), (False, 14)]:
            d = SileroVADDetector(model=None)
            d.set_bot_state(playing, not playing)
            self.assertFalse(d.process_chunk(np.full(16000, 0.016))[2])
            self.assertFalse(d.process_chunk(np.full((windows - 2) * 512, 0.15))[2])
            self.assertTrue(d.process_chunk(np.full(2 * 512, 0.15))[2])
            d.set_bot_state(False)
            self.assertGreater(len(d.flush()), 5000)

    def test_onnx(self):
        model = SileroVADDetector.load_model()
        self.assertIsNotNone(model)
        a, b = [SileroVADDetector(model=model) for _ in range(2)]
        a.process_chunk(np.zeros(1024, dtype="float32"))
        self.assertEqual(a.mode, "onnx")
        self.assertFalse(np.array_equal(a._h, b._h))

    def test_words(self):
        for text, expected in [
            ("Giảm 15%", "15 phần trăm"),
            ("Nhiệt độ -2°C", "âm 2 độ C"),
            ("Hẹn lúc 8:30 ngày 20/12", "8 giờ 30 phút ngày 20 tháng 12"),
            ("TS. An ở TP. Hà Nội", "Tiến sĩ An ở Thành phố Hà Nội"),
            ("**3,14** và 1.000₫ 😀", "3,14 và 1.000 đồng"),
        ]:
            self.assertIn(expected, tts.sanitize_text_for_tts(text))
        self.assertEqual(len(tts.split_into_sentences("Mã là 123. Tiếp theo…")), 2)
        self.assertNotIn("hoặc", tts.sanitize_text_for_tts("a/b"))
        buf = tts.SentenceBuffer()
        self.assertFalse(buf.feed("TS. An ở TP."))
        self.assertEqual(len(buf.feed(" Hà Nội. Câu")), 1)
        self.assertEqual(buf.feed(" tiếp", final=True), ["Câu tiếp"])


class FakeStream(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        for b in self.data:
            yield bytes([b])


class Providers(unittest.IsolatedAsyncioTestCase):
    async def test_numeric_sse_and_final_without_newline(self):
        body = 'data: Mã là \n\ndata: 123\n\ndata: {"output":"Mã là 123."}'
        client = N8NClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, content=body.encode(), headers={"content-type": "text/event-stream"}
                )
            )
        )
        self.assertEqual(await client.send_message("a", "b"), "Mã là 123.")
        body = "data: Giảm \n\ndata: 15\n\ndata: %"
        self.assertEqual(await client.send_message("a", "b"), "Giảm 15%")

    async def test_json_formats(self):
        for mime, body in [
            ("application/json", '[{"output":"Xin chào"}]'),
            ("application/json", '{\n "text": "Xin chào"\n}'),
            ("application/x-ndjson", '{"type":"item","content":"Xin "}\r\n{"text":"chào"}'),
            ("application/x-ndjson", '{"text":"Xin "}\n{"text":"chào"}\n{"output":"Xin chào"}'),
            (
                "text/event-stream",
                ': test\r\ndata: {"text":"Xin "}\r\n\r\ndata: {"text":"chào"}\n\ndata: [DONE]',
            ),
            ("text/event-stream", "data: Xin \r\rdata: chào"),
        ]:
            with self.subTest(mime=mime):
                resp = httpx.Response(
                    200, stream=FakeStream(body.encode()), headers={"content-type": mime}
                )

                async def handler(req):
                    return resp

                client = N8NClient(transport=httpx.MockTransport(handler))
                self.assertEqual(await client.send_message("a", "b"), "Xin chào")
                self.assertTrue(resp.is_closed)

    async def test_provider_error(self):
        for status, text in [(500, "secret"), (200, ""), (200, '{"error":"secret"}'), (200, "{broken")]:
            client = N8NClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(status, text=text))
            )
            with self.assertRaises(RuntimeError):
                await client.send_message("a", "b")

        def timeout(req):
            raise httpx.ReadTimeout("private")

        with self.assertRaises(RuntimeError):
            await N8NClient(transport=httpx.MockTransport(timeout)).send_message("a", "b")

    async def test_no_fabricated_transcript(self):
        with patch.object(stt.FasterWhisperSTT, "_init_model"):
            engine = stt.FasterWhisperSTT()
        engine.groq_api_key = ""
        with self.assertRaises(RuntimeError):
            engine._transcribe_local_blocking(np.ones(5000))
        self.assertEqual(await engine.transcribe(np.zeros(5000)), "")
        signal = np.sin(np.arange(16000) * 0.01) * 0.02
        msg = "Hẹn gặp lại An, nhớ đăng ký kênh 123."
        engine.groq_api_key = "mock"
        engine.model = object()
        with (
            patch.object(engine, "_transcribe_groq", return_value=None) as groq,
            patch.object(engine, "_transcribe_local_blocking", return_value=msg),
        ):
            self.assertEqual(await engine.transcribe(signal), msg)
            groq.assert_awaited_once()
            self.assertEqual(await engine.transcribe(signal, local_only=True), msg)
            groq.assert_awaited_once()

    async def test_tts_empty_and_partial(self):
        for has_bytes in [False, True]:

            class Empty:
                count = 0

                def __init__(self, **kw):
                    Empty.count += 1

                async def stream(self):
                    if has_bytes:
                        yield {"type": "audio", "data": b"one"}
                    raise RuntimeError("private")

            chunks = []
            with patch.object(tts.edge_tts, "Communicate", Empty):
                with self.assertRaises(RuntimeError):
                    async for chunk in tts.EdgeTTSStreamer().stream_audio_chunks("Xin chào"):
                        chunks.append(chunk)
            self.assertEqual(chunks, [b"one"] if has_bytes else [])
            self.assertEqual(Empty.count, 1 if has_bytes else 3)
