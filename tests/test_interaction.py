"""App interaction events, cancel and error paths, with fake models."""
import threading

import numpy as np
import pytest
import soundfile as sf

from edgevoice.audio import SAMPLE_RATE
from edgevoice.interaction import run_interaction
from edgevoice.llm import Completion, LLMError
from edgevoice.pipeline import Pipeline


class FakeASR:
    def __init__(self, text="umurwa mukuru ni uwuhe"):
        self.text, self.calls = text, 0

    def transcribe(self, wav):
        self.calls += 1
        return self.text


class FakeStreamLLM:
    def __init__(self, words=("Ni", " Kigali", "."), fail=False):
        self.words, self.fail, self.prompts, self.closed = words, fail, [], False

    def stream(self, user_text, **options):
        self.prompts.append(user_text)
        self.options = options
        return self._gen()

    def _gen(self):
        if self.fail:
            raise LLMError("The language model did not answer: connection refused")
        text = ""
        try:
            for w in self.words:
                text += w
                yield text
        finally:
            self.closed = True
        return Completion(text, 12, len(self.words), 5.0, 30.0, "eos", 0.1)


@pytest.fixture
def speech(tmp_path):
    path = tmp_path / "speech.wav"
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    sf.write(path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SAMPLE_RATE)
    return path


def run(pipeline, path, cancel=None, **kw):
    events = []
    record = run_interaction(pipeline, path, events.append, cancel or threading.Event(), **kw)
    return record, events


def test_events_in_order_and_record_complete(speech):
    record, events = run(Pipeline(FakeASR(), FakeStreamLLM()), speech)
    stages = [e["stage"] for e in events]
    assert stages == ["check", "asr", "transcript", "llm", "token", "token", "token", "done"]
    assert events[-2]["answer"] == "Ni Kigali."
    assert record["status"] == "done" and record["answer"] == "Ni Kigali." and record["generated_tokens"] == 3
    for key in ("check_s", "asr_s", "llm_s", "total_s", "peak_rss_app_gb"):
        assert key in record


def test_cancel_stops_generation_and_closes_stream(speech):
    llm, cancel = FakeStreamLLM(words=["a"] * 50), threading.Event()
    events = []

    def emit(e):
        events.append(e)
        if e["stage"] == "token" and len(events) > 5:
            cancel.set()

    record = run_interaction(Pipeline(FakeASR(), llm), speech, emit, cancel)
    assert record["status"] == "cancelled" and llm.closed
    assert sum(e["stage"] == "token" for e in events) < 50
    assert events[-1]["stage"] == "done" and "total_s" in events[-1]


def test_silence_is_an_error_before_asr(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(2 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
    asr = FakeASR()
    record, events = run(Pipeline(asr, FakeStreamLLM()), path)
    assert record["status"] == "error" and "silent" in record["error"] and asr.calls == 0
    assert [e["stage"] for e in events] == ["check", "done"]


def test_invalid_file_is_an_error(tmp_path):
    path = tmp_path / "notes.mp3"
    path.write_bytes(b"definitely not audio" * 100)
    record, _ = run(Pipeline(FakeASR(), FakeStreamLLM()), path)
    assert record["status"] == "error" and "audio" in record["error"].lower()


def test_llm_failure_keeps_the_transcript(speech):
    record, _ = run(Pipeline(FakeASR(), FakeStreamLLM(fail=True)), speech)
    assert record["status"] == "error" and "did not answer" in record["error"]
    assert record["asr_transcript"] == "umurwa mukuru ni uwuhe"


def test_reference_gives_alignment_and_clip_wer(speech):
    record, events = run(Pipeline(FakeASR("umurwa mukuru ni uwuhe"), FakeStreamLLM()), speech,
                         reference="Umurwa mukuru w'u Rwanda ni uwuhe?")
    tr = next(e for e in events if e["stage"] == "transcript")
    assert tr["clip_errors"] == 2 and tr["ref_words"] == 6 and record["clip_wer"] == 0.3333
    assert [op for op, _, _ in tr["alignment"]] == ["ok", "ok", "del", "del", "ok", "ok"]


def test_override_reaches_the_llm_and_is_logged(speech):
    llm = FakeStreamLLM()
    record, events = run(Pipeline(FakeASR(), llm), speech, override="umurwa mukuru wa Kenya ni uwuhe")
    assert '"umurwa mukuru wa Kenya ni uwuhe"' in llm.prompts[0]
    assert record["perturbed_transcript"] == "umurwa mukuru wa Kenya ni uwuhe"
    assert record["asr_transcript"] == "umurwa mukuru ni uwuhe"


def test_app_generation_options_reach_the_llm(speech):
    llm = FakeStreamLLM()
    run(Pipeline(FakeASR(), llm), speech, llm_options={"n_predict": -1, "temperature": 1.0})
    assert llm.options == {"n_predict": -1, "temperature": 1.0}
