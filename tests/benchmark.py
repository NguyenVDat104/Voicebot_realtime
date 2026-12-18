"""Local synthetic comparison of full-buffer and pipelined response policies."""

import asyncio
import statistics
from time import perf_counter
from types import SimpleNamespace

from audio_processing.tts import split_into_sentences
from services.turn import Turn
from tests.test_turns import Brain, Output


class TimerOutput(Output):
    async def stream_audio_chunks(self, text, **kwargs):
        await asyncio.sleep(0.03)
        yield b"synthetic"


async def baseline():
    brain = Brain()
    start = perf_counter()
    answer = "".join([p async for p in brain.stream_message("dummy", "prompt")])
    sentence = split_into_sentences(answer)[0]
    async for _ in TimerOutput().stream_audio_chunks(sentence):
        return (perf_counter() - start) * 1000


async def pipelined():
    async def ignore(*a, **k):
        pass

    conn = SimpleNamespace(
        state=SimpleNamespace(brain=Brain(), tts=TimerOutput()),
        db=SimpleNamespace(begin=lambda *a: None, finish=lambda *a: None),
        sid="dummy",
        v2=True,
        send=ignore,
        audio=ignore,
    )
    conn.active = turn = Turn(conn, "benchmark", "text", "prompt", SimpleNamespace(voice="", rate=""))
    await turn.run()
    assert turn.sent and not turn.failed
    return turn.metrics["total_ms"]


async def main():
    results = [(await baseline(), await pipelined()) for _ in range(10)]
    print("Mock only: n=10, 80ms to last text, 30ms synthesis per sentence, median to first bytes (ms)")
    print("wait-all, streamed:", [round(statistics.median(row), 2) for row in zip(*results)])
    print("Block interval at 16kHz (ms):", 4096 / 16, 1024 / 16)


if __name__ == "__main__":
    asyncio.run(main())
