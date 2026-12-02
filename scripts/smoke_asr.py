"""Smoke test: restore the baseline .nemo on CPU and transcribe a WAV (2 s of silence by default).

Usage: .venv/bin/python scripts/smoke_asr.py [audio.wav]
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edgevoice import torch_compat  # noqa: E402

MODEL = ROOT / "models/asr-baseline/Mbaza-ASR-Afrivoice-660h.nemo"


def main() -> None:
    print(f"torch.nn.attention shim installed: {torch_compat.install()}")

    t0 = time.perf_counter()
    import nemo.collections.asr as nemo_asr
    print(f"import nemo: {time.perf_counter() - t0:.1f} s")

    t0 = time.perf_counter()
    model = nemo_asr.models.ASRModel.restore_from(str(MODEL), map_location="cpu")
    model.eval()
    print(f"load: {time.perf_counter() - t0:.1f} s, {type(model).__name__}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params")
    torch_compat.assert_sdpa_disabled(model)

    if len(sys.argv) > 1:
        wav = Path(sys.argv[1])
    else:
        wav = Path(tempfile.mkdtemp()) / "silence_2s.wav"
        sf.write(wav, np.zeros(32000, dtype=np.float32), 16000)
    duration = sf.info(wav).duration

    t0 = time.perf_counter()
    out = model.transcribe([str(wav)], batch_size=1, verbose=False)
    elapsed = time.perf_counter() - t0
    hyp = out[0]
    text = getattr(hyp, "text", hyp)
    print(f"transcribe {wav.name} ({duration:.2f} s audio): {elapsed:.2f} s, RTF {elapsed / duration:.3f}")
    print(f"text: {text!r}")


if __name__ == "__main__":
    main()
