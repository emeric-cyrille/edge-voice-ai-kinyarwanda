"""Baseline ASR: the Mbaza Conformer-CTC .nemo checkpoint run with NeMo on CPU (FP32, greedy CTC).

`transcribe` runs the preprocessor, encoder and CTC head directly on one in-memory clip. This
avoids NeMo's `transcribe()` helper, which writes a manifest and builds a DataLoader on every
call and would add that overhead to each timing.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from edgevoice import torch_compat

ROOT = Path(__file__).resolve().parents[2]
NEMO_MODEL = ROOT / "models/asr-baseline/Mbaza-ASR-Afrivoice-660h.nemo"


class NemoASR:
    def __init__(self, path: Path = NEMO_MODEL, threads: int = 8):
        torch.set_num_threads(threads)
        torch_compat.install()
        t0 = time.perf_counter()
        import nemo.collections.asr as nemo_asr
        from nemo.utils import logging as nemo_logging

        nemo_logging.setLevel("ERROR")
        self.import_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.model = nemo_asr.models.ASRModel.restore_from(str(path), map_location="cpu")
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0
        torch_compat.assert_sdpa_disabled(self.model)
        self.path = path

    @torch.inference_mode()
    def transcribe(self, wav: np.ndarray) -> str:
        signal = torch.from_numpy(wav).unsqueeze(0)
        length = torch.tensor([signal.shape[1]])
        log_probs, enc_len, _ = self.model.forward(input_signal=signal, input_signal_length=length)
        out = self.model.decoding.ctc_decoder_predictions_tensor(log_probs, decoder_lengths=enc_len)
        hyps = out[0] if isinstance(out, tuple) else out
        hyp = hyps[0]
        return getattr(hyp, "text", hyp)
