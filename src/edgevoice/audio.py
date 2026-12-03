"""Audio loading and input checks shared by the benchmarks and the app."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
MIN_SECONDS = 0.3
MAX_SECONDS = 60.0
# Below this RMS level (dBFS) the clip is treated as silence. The ASR model emits a token
# ('a') on pure silence, so silence must be caught before transcription.
SILENCE_DBFS = -45.0


class AudioError(ValueError):
    """Input audio that the pipeline cannot use; the message is shown to the user."""


def _decode_with_ffmpeg(path: Path) -> np.ndarray:
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
           "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    proc = subprocess.run(cmd, capture_output=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout:
        raise AudioError(f"Cannot read '{path.name}' as audio. Use a WAV, MP3, OGG, FLAC or WEBM file.")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(path: str | Path) -> np.ndarray:
    """Return mono float32 samples at 16 kHz, or raise AudioError."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise AudioError("The audio file is missing or empty.")
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = data.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    except (sf.LibsndfileError, RuntimeError):
        wav = _decode_with_ffmpeg(path)
    duration = len(wav) / SAMPLE_RATE
    if duration < MIN_SECONDS:
        raise AudioError(f"The recording is too short ({duration:.2f} s).")
    if duration > MAX_SECONDS:
        raise AudioError(f"The recording is too long ({duration:.0f} s, maximum {MAX_SECONDS:.0f} s).")
    if not np.isfinite(wav).all():
        raise AudioError("The audio contains invalid samples.")
    return wav.astype(np.float32)


def rms_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
    return 20 * np.log10(rms) if rms > 0 else float("-inf")


def check_not_silent(wav: np.ndarray) -> None:
    level = rms_dbfs(wav)
    if level < SILENCE_DBFS:
        raise AudioError(f"No speech detected: the recording is silent (level {level:.0f} dBFS).")
