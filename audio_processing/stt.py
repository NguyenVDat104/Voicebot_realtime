import asyncio
import io
import logging
import os
import ssl
import wave

import certifi
import httpx
import numpy as np

log = logging.getLogger("voicebot.stt")


class RecognitionError(RuntimeError):
    def __init__(self, code="stt"):
        self.code = code
        super().__init__(code)


class FasterWhisperSTT:
    """Optional Groq first, bounded CPU fallback. No synthetic transcript on failure."""

    def __init__(
        self,
        model_size="mad1999/pho-whisper-small-ct2",
        device="cpu",
        compute_type="int8",
        language="vi",
        beam_size=3,
    ):
        self.model_size, self.device, self.compute_type = model_size, device, compute_type
        self.language, self.beam_size = language, beam_size
        self.groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = None
        self.slots = asyncio.Semaphore(1)
        self.jobs = set()
        self._init_model()

    def _init_model(self):
        try:
            from faster_whisper import WhisperModel

            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                local_files_only=os.getenv("WHISPER_OFFLINE", "false").lower() == "true",
            )
        except Exception as exc:
            log.warning("local STT unavailable: %s", type(exc).__name__)

    async def _transcribe_groq(self, audio):
        try:
            wav = io.BytesIO()
            with wave.open(wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes((audio * 32767).astype("<i2").tobytes())
            tls = ssl.create_default_context(cafile=certifi.where())
            async with httpx.AsyncClient(timeout=10, verify=tls) as client:
                response = await client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": "Bearer " + self.groq_api_key},
                    files={"file": ("audio.wav", wav.getvalue(), "audio/wav")},
                    data={
                        "model": "whisper-large-v3",
                        "language": "vi",
                        "temperature": "0",
                        "response_format": "json",
                    },
                )
                response.raise_for_status()
                return response.json()["text"].strip()
        except Exception as exc:
            log.warning("Groq STT: %s", type(exc).__name__)
            return None

    def _transcribe_local_blocking(self, audio):
        if self.model is None:
            raise RecognitionError("stt_unavailable")
        try:
            segments, _ = self.model.transcribe(
                audio,
                language=self.language,
                beam_size=self.beam_size,
                temperature=0.0,
                condition_on_previous_text=False,
                repetition_penalty=1.2,
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
                vad_filter=False,
            )
            return "".join(segment.text for segment in segments).strip()
        except Exception as exc:
            log.warning("local STT: %s", type(exc).__name__)
            raise RecognitionError() from None

    def _finished(self, task):
        self.jobs.discard(task)
        self.slots.release()
        if not task.cancelled():
            task.exception()

    async def transcribe(self, audio_float32, *, local_only=False):
        if not len(audio_float32):
            return ""
        audio = audio_float32.astype(np.float32)
        audio -= np.mean(audio)
        peak = np.max(np.abs(audio))
        if not np.isfinite(peak) or peak < 0.008 or np.sqrt(np.mean(audio**2)) < 0.002:
            return ""
        audio *= 0.95 / peak
        if self.groq_api_key and not local_only:
            text = await self._transcribe_groq(audio)
            if text is not None:
                return text
            if self.model is None:
                raise RecognitionError()
        # The native thread outlives a cancelled await. Keep its permit until it actually exits.
        await asyncio.wait_for(self.slots.acquire(), timeout=15)
        task = asyncio.create_task(asyncio.to_thread(self._transcribe_local_blocking, audio))
        self.jobs.add(task)
        task.add_done_callback(self._finished)
        return await asyncio.shield(task)
