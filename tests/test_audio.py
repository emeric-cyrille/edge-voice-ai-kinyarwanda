import numpy as np
import pytest
import soundfile as sf

from edgevoice.audio import SAMPLE_RATE, AudioError, check_not_silent, load_audio, rms_dbfs


def _wav(tmp_path, samples, sr=SAMPLE_RATE, name="a.wav"):
    path = tmp_path / name
    sf.write(path, samples, sr)
    return path


def test_load_resamples_and_downmixes(tmp_path):
    stereo = np.random.default_rng(0).uniform(-0.5, 0.5, (44100, 2)).astype(np.float32)
    wav = load_audio(_wav(tmp_path, stereo, sr=44100))
    assert wav.ndim == 1 and abs(len(wav) - SAMPLE_RATE) < 10


def test_silence_is_rejected_before_asr(tmp_path):
    wav = load_audio(_wav(tmp_path, np.zeros(2 * SAMPLE_RATE, dtype=np.float32)))
    assert rms_dbfs(wav) == float("-inf")
    with pytest.raises(AudioError, match="silent"):
        check_not_silent(wav)


def test_speech_level_passes():
    tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)
    check_not_silent(tone.astype(np.float32))


@pytest.mark.parametrize("content", [b"", b"this is not audio at all" * 10])
def test_invalid_or_empty_file(tmp_path, content):
    path = tmp_path / "bad.wav"
    path.write_bytes(content)
    with pytest.raises(AudioError):
        load_audio(path)


def test_missing_file(tmp_path):
    with pytest.raises(AudioError):
        load_audio(tmp_path / "nope.wav")


def test_too_short(tmp_path):
    with pytest.raises(AudioError, match="too short"):
        load_audio(_wav(tmp_path, np.ones(1000, dtype=np.float32) * 0.1))
