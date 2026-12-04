"""One app interaction (audio -> transcript -> streamed answer), reported as a stream of events.

Runs in a worker thread of the web app. `emit(event)` receives dicts that the API forwards to the
browser as NDJSON. `cancel` is checked between stages and between generated tokens; closing the
LLM stream closes the HTTP connection to llama-server, which stops generation. A running ASR
call is not interrupted (it takes about 1 s for 20 s of audio), cancel takes effect right after.

Event stages: check, asr, transcript, llm, token, done (always last, with the metrics).
"""
from __future__ import annotations

import threading
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Callable

from edgevoice.audio import AudioError
from edgevoice.llm import LLMError
from edgevoice.memory import PeakRSS
from edgevoice.metrics import align, edit_counts
from edgevoice.pipeline import Pipeline, llm_input

GB = 1024 ** 3


class Cancelled(Exception):
    pass


def run_interaction(pipeline: Pipeline, audio_path: str | Path, emit: Callable[[dict], None],
                    cancel: threading.Event, *, source: str = "upload", override: str | None = None,
                    reference: str | None = None, llm_pid: int | None = None,
                    llm_options: dict | None = None) -> dict:
    """Run one interaction and return the record that the app logs. Never raises for user errors."""
    record = {"time": datetime.now().isoformat(timespec="seconds"), "source": source}
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    def check_cancel():
        if cancel.is_set():
            raise Cancelled

    with ExitStack() as stack:
        mem_app = stack.enter_context(PeakRSS())
        mem_llm = stack.enter_context(PeakRSS(pid=llm_pid)) if llm_pid else None
        try:
            emit({"stage": "check"})
            t = time.perf_counter()
            wav, audio_s = pipeline.prepare(audio_path)
            timings["check_s"] = time.perf_counter() - t
            record["audio_s"] = round(audio_s, 2)
            check_cancel()

            emit({"stage": "asr", "audio_s": round(audio_s, 2)})
            t = time.perf_counter()
            asr_text = pipeline.transcribe(wav)
            timings["asr_s"] = time.perf_counter() - t
            record["asr_transcript"] = asr_text
            event = {"stage": "transcript", "asr_text": asr_text, "asr_s": round(timings["asr_s"], 3)}
            if reference:
                counts = edit_counts(reference, asr_text)
                record["clip_wer"] = round(counts.errors / counts.ref_words, 4)
                event.update(reference=reference, alignment=align(reference, asr_text),
                             clip_errors=counts.errors, ref_words=counts.ref_words)
            transcript = asr_text
            if override and override.strip():
                transcript = override.strip()
                record["perturbed_transcript"] = transcript
                event["replaced_by"] = transcript
            emit(event)
            check_cancel()

            emit({"stage": "llm"})
            t = time.perf_counter()
            stream = pipeline.llm.stream(llm_input(transcript), **(llm_options or {}))
            try:
                while True:
                    check_cancel()
                    emit({"stage": "token", "answer": next(stream)})
            except StopIteration as stop:
                completion = stop.value
            finally:
                stream.close()
            timings["llm_s"] = time.perf_counter() - t
            record.update(answer=completion.text, generated_tokens=completion.generated_tokens,
                          tokens_per_s=round(completion.tokens_per_s, 2), stop_reason=completion.stop_reason)
            record["status"] = "done"
        except Cancelled:
            record["status"] = "cancelled"
        except (AudioError, LLMError) as e:
            record.update(status="error", error=str(e))

    timings["total_s"] = time.perf_counter() - t0
    record.update({k: round(v, 3) for k, v in timings.items()})
    record["peak_rss_app_gb"] = round(mem_app.peak / GB, 2)
    if mem_llm:
        record["peak_rss_llm_server_gb"] = round(mem_llm.peak / GB, 2)
    emit({"stage": "done", **{k: v for k, v in record.items() if k not in ("asr_transcript",)}})
    return record
