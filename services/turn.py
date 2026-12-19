"""One cancellable STT → concurrent answer / ordered audio pipeline per socket."""

import asyncio
import logging
import time
from contextlib import aclosing

from audio_processing.tts import SentenceBuffer, VoiceRoute

log = logging.getLogger(__name__)


class Turn:
    def __init__(self, conn, tid, kind, value, settings):
        self.conn, self.tid, self.kind, self.value, self.settings = conn, tid, kind, value, settings
        self.reply = ""
        self.sent = self.failed = False
        self.queue = asyncio.Queue(maxsize=6)
        self.metrics = dict(
            stt_ms=None,
            llm_first_ms=None,
            llm_ms=None,
            tts_ms=None,
            total_ms=None,
            llm_start_ms=None,
            tts_start_ms=None,
        )
        self.started = time.perf_counter()
        self.streaming = False
        self.audio_count = 0
        self.stage = "stt"

    def elapsed(self):
        return round((time.perf_counter() - self.started) * 1000, 2)

    async def send(self, event, **data):
        if self.conn.active is self:
            await self.conn.send(event, turn_id=self.tid, **data)

    async def produce(self, prompt):
        splitter = SentenceBuffer()
        if self.kind in ("preview", "replay"):
            self.reply = prompt
            for part in splitter.feed(prompt, final=True):
                await self.queue.put(part)
        else:
            self.stage = "n8n"
            await self.send("status", status="thinking")
            await self.send("bot_thinking")
            if not self.conn.state.brain:
                raise RuntimeError()
            stream = self.conn.state.brain.stream_message(self.conn.sid, prompt)
            self.metrics["llm_start_ms"] = start = self.elapsed()
            async with aclosing(stream):
                async for delta in stream:
                    if len(self.reply) + len(delta) > 16000:
                        raise ValueError()
                    if self.metrics["llm_first_ms"] is None and delta.strip():
                        self.metrics["llm_first_ms"] = self.elapsed() - start
                    self.reply += delta
                    await self.send(
                        "bot_chunk", chunk=delta, text=self.reply if not self.conn.v2 else None
                    )
                    for sentence in splitter.feed(delta):
                        await self.queue.put(sentence)
            self.metrics["llm_ms"] = self.elapsed() - start
            if not self.reply.strip():
                raise ValueError()
            self.conn.db.finish(self.tid, self.reply, "pending")
            await self.send("bot_response", text=self.reply)
            for sentence in splitter.feed("", final=True):
                await self.queue.put(sentence)
        await self.queue.put(None)

    async def consume(self):
        idx = 0
        route = VoiceRoute(self.tid)
        while (sentence := await self.queue.get()) is not None:
            if self.failed:
                continue  # drain while still receiving the written answer
            if not self.streaming:
                self.streaming = True
                await self.send("status", status="synthesizing" if self.conn.v2 else "speaking")
                await self.send("tts_stream_start")
            await self.send("tts_sentence_start", sentence_index=idx, text=sentence)
            if self.metrics["tts_start_ms"] is None:
                self.metrics["tts_start_ms"] = self.elapsed()
            count = 0
            using_local = route.local
            try:
                stream = self.conn.state.tts.stream_audio_chunks(
                    sentence, voice=self.settings.voice, rate=self.settings.rate, route=route
                )
                async with aclosing(stream):
                    async for chunk in stream:
                        if not chunk:
                            continue
                        if route.local and not using_local:
                            using_local = True
                            if self.conn.v2:
                                await self.send("tts_fallback", provider="piper")
                        if self.metrics["total_ms"] is None:
                            self.metrics["total_ms"] = self.elapsed()
                            self.metrics["tts_ms"] = self.elapsed() - self.metrics["tts_start_ms"]
                            if not self.conn.v2:
                                self.conn.vad.set_bot_state(True)
                        count += len(chunk)
                        if count > 4_000_000:
                            raise ValueError()
                        await self.conn.audio(self.tid, idx, chunk)
                if not count:
                    raise RuntimeError()
            except Exception as err:
                log.warning(
                    "turn %.8s tts %s provider=%s",
                    self.tid,
                    type(err).__name__,
                    "piper" if route.local else "edge-tts",
                )
                self.failed = True
                await self.send("tts_error", partial=bool(count or idx), code="unavailable")
                continue
            await self.send("tts_sentence_end", sentence_index=idx)
            idx += 1
            self.audio_count = idx

    async def run(self):
        tasks = []
        try:
            prompt = self.value
            if self.kind == "voice":
                await self.send("status", status="processing")
                if self.conn.state.stt is None:
                    raise RuntimeError()
                stt_start = self.elapsed()
                prompt = await self.conn.state.stt.transcribe(
                    prompt, local_only=self.settings.stt_mode == "local"
                )
                self.metrics["stt_ms"] = self.elapsed() - stt_start
                self.metrics["stt_start_ms"] = stt_start
                if not prompt.strip():
                    self.stage = "no_speech"
                    raise ValueError()
                await self.send("user_transcript", text=prompt)
            if self.kind in ("voice", "text"):
                self.stage = "storage"
                self.conn.db.begin(self.conn.sid, self.tid, self.kind, prompt)
            tasks = [asyncio.create_task(self.produce(prompt)), asyncio.create_task(self.consume())]
            done, pending = await asyncio.wait(tasks, timeout=100, return_when=asyncio.FIRST_EXCEPTION)
            for task in done:
                task.result()
            if pending:
                raise asyncio.TimeoutError()
            if not self.audio_count and not self.failed:
                self.failed = True
                await self.send("tts_error", partial=False, code="no_text")
            await self.send("latency_metrics", **self.metrics)
            self.sent = time.monotonic()
            if not self.conn.v2:
                await self.send("tts_stream_end")
            await self.send("tts_all_done")
        except asyncio.CancelledError:
            raise
        except Exception as err:
            log.warning("turn %.8s %s %s", self.tid, self.stage, type(err).__name__)
            self.failed = True
            self.conn.db.finish(self.tid, self.reply, "error")
            await self.send("error", code=getattr(err, "code", self.stage))
            if not self.conn.v2:
                await self.send("interrupt", reason="error")
                await self.send("status", status="listening")
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if self.conn.active is self and not self.sent:
                self.conn.active = None
                self.conn.vad.set_bot_state(False)
