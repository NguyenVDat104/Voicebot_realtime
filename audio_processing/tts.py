import asyncio
import io
import logging
import re
import ssl
import sys
from contextlib import aclosing
from dataclasses import dataclass

import av
import certifi
import numpy as np

log = logging.getLogger(__name__)
MAX_AUDIO = 4_000_000


def _load_edge():
    # aiohttp creates its default context at import, before passing our own TLS options.
    # Only affected Windows stores need a CA fallback during this synchronous import.
    if sys.platform == "win32":
        try:
            ssl.create_default_context()
        except ssl.SSLError:
            original = ssl.SSLContext.load_default_certs
            try:
                ssl.SSLContext.load_default_certs = lambda ctx, *a, **kw: ctx.load_verify_locations(
                    certifi.where()
                )
                import edge_tts

                return edge_tts
            finally:
                ssl.SSLContext.load_default_certs = original
    import edge_tts

    return edge_tts


edge_tts = _load_edge()

ABBREVIATIONS = {
    "PGS.": "Phó giáo sư",
    "ThS.": "Thạc sĩ",
    "TS.": "Tiến sĩ",
    "GS.": "Giáo sư",
    "TP.": "Thành phố",
    "tp.": "thành phố",
    "v.v.": "vân vân",
    "vs.": "với",
}
SHORT = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in ABBREVIATIONS) + r")$")
PUNCT = re.compile(r"[.!?…;]+(?=\s)|\n+")
EMOJI = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf\ufe0f\u200d]")


def sanitize_text_for_tts(text):
    if not text:
        return ""
    for short, spoken in ABBREVIATIONS.items():
        text = re.sub(r"(?<!\w)" + re.escape(short), spoken + " ", text)
    text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"(?m)^\s*[-*+>]\s+", "", text)
    text = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", r"\1 giờ \2 phút", text)
    text = re.sub(
        r"\b(ngày\s+)(\d{1,2})/(\d{1,2})(?:/(\d{4}))?",
        lambda m: m[1] + m[2] + " tháng " + m[3] + (" năm " + m[4] if m[4] else ""),
        text,
        flags=re.I,
    )
    text = re.sub(r"(?<!\w)[−-](?=\d)", "âm ", text)
    text = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)", " đến ", text)
    text = re.sub(r"(?<=\d)\s*%", " phần trăm", text)
    text = re.sub(r"(?<=\d)\s*(?:₫|đ\b|VND\b)", " đồng", text)
    text = text.replace("°C", " độ C").replace("…", "...").replace("&", " và ")
    text = re.sub(r"[#*_~<>{}\[\]“”\"'|^=]", " ", EMOJI.sub("", text))
    text = text.replace(chr(96), " ")
    text = re.sub(r"(?<!\d)/|/(?!\d)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"[^\W_]", text) else ""


def _bounded(text):
    """Keep long answers without punctuation within the local model's working set."""
    while len(text) > 320:
        end = text.rfind(" ", 0, 321)
        if end < 1:
            end = 320
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


class SentenceBuffer:
    """Wait for punctuation plus a boundary. Never sanitize a partial token twice."""

    def __init__(self):
        self.pending = ""

    def feed(self, delta, final=False):
        self.pending += delta
        start = 0
        sentences = []
        for match in PUNCT.finditer(self.pending):
            prefix = self.pending[start : match.end()]
            if SHORT.search(prefix):
                continue
            sentence = sanitize_text_for_tts(prefix)
            sentences.extend(_bounded(sentence))
            start = match.end()
        self.pending = self.pending[start:]
        if final:
            sentence = sanitize_text_for_tts(self.pending)
            sentences.extend(_bounded(sentence))
            self.pending = ""
        return sentences


def split_into_sentences(text):
    return SentenceBuffer().feed(text, final=True)


@dataclass
class VoiceRoute:
    turn_id: str
    local: bool = False


def _check_audio(data):
    with av.open(io.BytesIO(data), format="mp3") as source:
        for frame in source.decode(audio=0):
            if np.max(np.abs(frame.to_ndarray())) > 0.001:
                return
    raise ValueError("silent_mp3")


class EdgeTTSStreamer:
    edge_timeout = 5

    def __init__(self, voice="vi-VN-HoaiMyNeural", rate="+0%", pitch="+0Hz", local=None):
        self.voice, self.rate, self.pitch = voice, rate, pitch
        self.local = local

    async def _edge(self, text, voice, rate):
        comm = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=rate,
            pitch=self.pitch,
            connect_timeout=4,
            receive_timeout=8,
            max_retries=0,
        )
        async with aclosing(comm.stream()) as stream:
            async for chunk in stream:
                if chunk["type"] == "audio" and chunk["data"]:
                    yield chunk["data"]

    async def _sentence(self, text, voice, rate):
        # A truncated stream must never be spliced to a new rendering of the same words.
        data = bytearray()
        async with aclosing(self._edge(text, voice, rate)) as stream:
            async for chunk in stream:
                if len(data) + len(chunk) > MAX_AUDIO:
                    raise ValueError("oversized_mp3")
                data.extend(chunk)
        if not data:
            raise edge_tts.exceptions.NoAudioReceived("empty_mp3")
        await asyncio.to_thread(_check_audio, data)
        return data

    async def stream_audio_chunks(self, text, voice=None, rate=None, route=None):
        voice, rate = voice or self.voice, rate or self.rate
        route = route or VoiceRoute("direct")
        if self.local is None:
            async with aclosing(self._edge_only(text, voice, rate, route)) as stream:
                async for chunk in stream:
                    yield chunk
            return
        if not route.local:
            started = asyncio.get_running_loop().time()
            try:
                data = await asyncio.wait_for(self._sentence(text, voice, rate), self.edge_timeout)
            except Exception as exc:
                elapsed = (asyncio.get_running_loop().time() - started) * 1000
                log.warning(
                    "turn %.8s tts %s provider=edge-tts elapsed_ms=%.0f fallback=piper",
                    route.turn_id,
                    type(exc).__name__,
                    elapsed,
                )
                route.local = True
        if route.local:
            data = await asyncio.wait_for(self.local(text, rate), timeout=30)
            if not data or len(data) > MAX_AUDIO:
                raise ValueError("invalid_local_mp3")
        for offset in range(0, len(data), 32768):
            yield bytes(data[offset : offset + 32768])

    async def _edge_only(self, text, voice, rate, route):
        """If the model is missing, retain bounded retries only before the first byte."""
        for attempt in range(3):
            emitted = False
            try:
                async with aclosing(self._edge(text, voice, rate)) as stream:
                    async for chunk in stream:
                        emitted = True
                        yield chunk
                if emitted:
                    return
            except Exception as exc:
                log.warning("turn %.8s tts %s provider=edge-tts", route.turn_id, type(exc).__name__)
                if emitted:
                    raise RuntimeError("partial_tts") from None
            if attempt < 2:
                await asyncio.sleep(0.15)
        raise RuntimeError("empty_tts")
