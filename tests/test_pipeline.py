"""Pipeline error handling with fake models (the demo app uses the real ones)."""
import numpy as np
import pytest
import soundfile as sf

from edgevoice.audio import SAMPLE_RATE
from edgevoice.llm import Completion, LLMError, build_prompt
from edgevoice.pipeline import Pipeline


class FakeASR:
    def __init__(self, text="muraho"):
        self.text, self.calls = text, 0

    def transcribe(self, wav):
        self.calls += 1
        return self.text


class FakeLLM:
    def __init__(self, fail=False):
        self.fail, self.prompts = fail, []

    def complete(self, user_text):
        self.prompts.append(user_text)
        if self.fail:
            raise LLMError("The language model did not answer: connection refused")
        return Completion("Yego.", 10, 2, 5.0, 10.0, "eos", 0.1)


@pytest.fixture
def speech(tmp_path):
    path = tmp_path / "speech.wav"
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    sf.write(path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SAMPLE_RATE)
    return path


def test_success_runs_both_stages(speech):
    asr, llm = FakeASR(), FakeLLM()
    res = Pipeline(asr, llm).run(speech)
    assert res.error is None and res.transcript == "muraho" and res.answer == "Yego."
    assert set(res.timings) == {"load_audio_s", "asr_s", "llm_s", "total_s"}
    assert llm.prompts[0].startswith("muraho")


def test_silence_stops_before_asr(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(2 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
    asr, llm = FakeASR(), FakeLLM()
    res = Pipeline(asr, llm).run(path)
    assert "silent" in res.error and asr.calls == 0 and llm.prompts == []


def test_invalid_file_is_reported(tmp_path):
    path = tmp_path / "notes.wav"
    path.write_text("not audio" * 50)
    res = Pipeline(FakeASR(), FakeLLM()).run(path)
    assert res.error and "audio" in res.error.lower()


def test_empty_transcript_is_an_error(speech):
    llm = FakeLLM()
    res = Pipeline(FakeASR(text="  "), llm).run(speech)
    assert "No words" in res.error and llm.prompts == []


def test_llm_failure_is_reported(speech):
    res = Pipeline(FakeASR(), FakeLLM(fail=True)).run(speech)
    assert "did not answer" in res.error and res.transcript == "muraho"


def test_perturbed_transcript_reaches_llm(speech):
    llm = FakeLLM()
    res = Pipeline(FakeASR(), llm).run(speech, transcript_override="murahe")
    assert res.transcript == "murahe" and llm.prompts[0].startswith("murahe")


def test_successive_requests_reuse_models(speech):
    asr, llm = FakeASR(), FakeLLM()
    p = Pipeline(asr, llm)
    for _ in range(3):
        assert p.run(speech).error is None
    assert asr.calls == 3


def test_prompt_matches_official_template_without_thinking():
    assert build_prompt(" Q? ") == "<|turn>user\nQ?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
