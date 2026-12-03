"""Speech -> ASR -> LLM pipeline with input checks and per-stage timing.

Both models stay loaded for the whole app session (ASR in-process, LLM in a llama-server child
process), so each request pays inference time only. Peak memory is reported for the app process
plus the llama-server process.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from edgevoice.audio import SAMPLE_RATE, AudioError, check_not_silent, load_audio

# Instruction added around the transcript so the model answers the spoken request in Kinyarwanda.
LLM_INSTRUCTION = "Subiza mu Kinyarwanda, mu magambo make:"


def llm_input(transcript: str) -> str:
    return f"{transcript}\n\n{LLM_INSTRUCTION}"


@dataclass
class Result:
    transcript: str = ""
    answer: str = ""
    audio_s: float = 0.0
    timings: dict = field(default_factory=dict)
    generated_tokens: int = 0
    error: str | None = None


class Pipeline:
    def __init__(self, asr, llm):
        self.asr = asr
        self.llm = llm

    def prepare(self, audio_path: str | Path) -> tuple:
        wav = load_audio(audio_path)
        check_not_silent(wav)
        return wav, len(wav) / SAMPLE_RATE

    def transcribe(self, wav) -> str:
        text = self.asr.transcribe(wav).strip()
        if not text:
            raise AudioError("No words were recognised in the recording.")
        return text

    def answer(self, transcript: str):
        return self.llm.complete(llm_input(transcript))

    def run(self, audio_path: str | Path, transcript_override: str | None = None) -> Result:
        """Full interaction. `transcript_override` replaces the ASR output (used only for the
        clearly labelled error-propagation demo)."""
        res = Result()
        t0 = time.perf_counter()
        try:
            wav, res.audio_s = self.prepare(audio_path)
            t1 = time.perf_counter()
            res.transcript = transcript_override or self.transcribe(wav)
            t2 = time.perf_counter()
            completion = self.answer(res.transcript)
            t3 = time.perf_counter()
            res.answer, res.generated_tokens = completion.text, completion.generated_tokens
            res.timings = {"load_audio_s": t1 - t0, "asr_s": t2 - t1, "llm_s": t3 - t2, "total_s": t3 - t0}
        except (AudioError, RuntimeError) as e:
            res.error = str(e)
            res.timings = {"total_s": time.perf_counter() - t0}
        return res
