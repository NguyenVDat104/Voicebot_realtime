import asyncio
import re

import ssl
import sys

import certifi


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
            if sentence:
                sentences.append(sentence)
            start = match.end()
        self.pending = self.pending[start:]
        if final:
            sentence = sanitize_text_for_tts(self.pending)
            if sentence:
                sentences.append(sentence)
            self.pending = ""
        return sentences


def split_into_sentences(text):
    return SentenceBuffer().feed(text, final=True)


class EdgeTTSStreamer:
    def __init__(self, voice="vi-VN-HoaiMyNeural", rate="+0%", pitch="+0Hz"):
        self.voice, self.rate, self.pitch = voice, rate, pitch

    async def stream_audio_chunks(self, text, voice=None, rate=None):
        """Input is already spoken text. Never restart a sentence after yielding a byte."""
        for attempt in range(3):
            emitted = False
            try:
                comm = edge_tts.Communicate(
                    text=text, voice=voice or self.voice, rate=rate or self.rate, pitch=self.pitch
                )
                async for chunk in comm.stream():
                    if chunk["type"] == "audio" and chunk["data"]:
                        emitted = True
                        yield chunk["data"]
                if emitted:
                    return
            except Exception:
                if emitted:
                    raise RuntimeError("partial_tts") from None
            if attempt < 2:
                await asyncio.sleep(0.15)
        raise RuntimeError("empty_tts")
