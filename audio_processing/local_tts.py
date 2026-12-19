"""Single, CPU-only Vietnamese speaker. No network calls or audio files."""

import asyncio
import io
import json

import av
import numpy as np
import onnxruntime as ort

from audio_processing.voice_model import CONFIG, MODEL, valid


class LocalVietnamese:
    def __init__(self):
        from piper_tts import PiperConfig, PiperVoice

        if not valid(CONFIG) or not valid(MODEL):
            raise FileNotFoundError("Run python -m audio_processing.voice_model")
        av.codec.Codec("libmp3lame", "w")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 4
        self.voice = PiperVoice(
            config=PiperConfig.from_dict(json.loads(CONFIG.read_text(encoding="utf8"))),
            session=ort.InferenceSession(
                str(MODEL), sess_options=options, providers=["CPUExecutionProvider"]
            ),
        )
        self.slot = asyncio.Semaphore(1)
        self.worker = None

    def _render(self, text, rate):
        from piper_tts import SynthesisConfig

        config = SynthesisConfig(length_scale=100 / (100 + int(rate.rstrip("%"))), volume=0.86)
        buffer = io.BytesIO()
        audible = False
        with av.open(buffer, "w", "mp3") as container:
            out = container.add_stream("libmp3lame", rate=self.voice.config.sample_rate)
            out.layout = "mono"
            out.bit_rate = 64000
            for chunk in self.voice.synthesize(text, config):
                samples = chunk.audio_float_array
                if not samples.size:
                    continue
                audible |= bool(np.max(np.abs(samples)) > 0.001)
                frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="flt", layout="mono")
                frame.sample_rate = chunk.sample_rate
                container.mux(out.encode(frame))
            if not audible:
                raise ValueError("silent_tts")
            container.mux(out.encode(None))
        return buffer.getvalue()

    def _done(self, task):
        self.worker = None
        self.slot.release()
        if not task.cancelled():
            task.exception()  # Observe a late failure if the caller already interrupted.

    async def __call__(self, text, rate):
        # Cancelling a turn cannot stop an ONNX thread. Hold its slot until it really exits.
        await self.slot.acquire()
        self.worker = asyncio.create_task(asyncio.to_thread(self._render, text, rate))
        self.worker.add_done_callback(self._done)
        return await asyncio.shield(self.worker)
