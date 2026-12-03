"""Freeze the ASR evaluation set: 10 clips from the FLEURS Kinyarwanda test split.

Input (downloaded once, not committed):
    data/raw/fleurs-kinyarwanda/test.tsv
    data/raw/fleurs-kinyarwanda/audio/test.tar.xz
Output (committed):
    data/asr/<id>.wav   16 kHz mono 16-bit PCM
    data/asr/manifest.csv

Selection rules, fixed before any model output was seen:
1. Test split only. The ASR model card lists no FLEURS data in training.
2. References with digits are excluded, so number formatting cannot affect WER.
3. Duration between 11 and 20 s, measured on the audio (the tsv `num_samples` column is unreliable).
   A first run with 8-20 s gave 10 clips totalling 107.7 s, below the required 2-3 min, so the
   minimum was raised to 11 s. No clip had been transcribed at that point.
4. One recording per sentence, alternating male and female speakers.
5. Order: SHA-256 of the file name (reproducible, unrelated to content). Stop at 10 clips;
   the total must fall between 120 and 180 s.
The reference is FLEURS `raw_transcription`. The provided `transcription` column is not used:
its punctuation removal glues words together (e.g. "y'ikigoakarusho").
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/fleurs-kinyarwanda"
OUT = ROOT / "data/asr"
N_CLIPS, MIN_S, MAX_S, TOTAL_MIN, TOTAL_MAX = 10, 11.0, 20.0, 120.0, 180.0
SR = 16000


def read_tsv() -> dict[str, dict]:
    rows = {}
    with open(RAW / "test.tsv", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            sentence_id, file, raw, _norm, _chars, _n, gender = r
            rows[file] = {"sentence_id": sentence_id, "reference": raw.strip(), "gender": gender.lower()}
    return rows


def main() -> None:
    rows = read_tsv()
    candidates = {f: r for f, r in rows.items() if not re.search(r"\d", r["reference"])}
    audio: dict[str, tuple[np.ndarray, float]] = {}
    with tarfile.open(RAW / "audio/test.tar.xz", mode="r:xz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in candidates:
                continue
            data, sr = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
            duration = len(data) / sr
            if MIN_S <= duration <= MAX_S:
                mono = data.mean(axis=1)
                audio[name] = (librosa.resample(mono, orig_sr=sr, target_sr=SR) if sr != SR else mono, duration)

    order = sorted(audio, key=lambda f: hashlib.sha256(f.encode()).hexdigest())
    chosen, sentences, want = [], set(), "male"
    for f in order:
        r = candidates[f]
        if r["sentence_id"] in sentences or r["gender"] != want:
            continue
        chosen.append(f)
        sentences.add(r["sentence_id"])
        want = "female" if want == "male" else "male"
        if len(chosen) == N_CLIPS:
            break
    total = sum(audio[f][1] for f in chosen)
    if len(chosen) < N_CLIPS or not TOTAL_MIN <= total <= TOTAL_MAX:
        sys.exit(f"selection failed: {len(chosen)} clips, {total:.1f} s")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "duration_s", "reference", "gender", "fleurs_sentence_id",
                     "fleurs_file", "source", "licence", "reference_check"])
        for i, name in enumerate(chosen, 1):
            wav, duration = audio[name]
            clip_id = f"rw_{i:02d}"
            sf.write(OUT / f"{clip_id}.wav", wav, SR, subtype="PCM_16")
            r = candidates[name]
            w.writerow([clip_id, f"{clip_id}.wav", f"{len(wav) / SR:.3f}", r["reference"], r["gender"],
                        r["sentence_id"], name, "mbazaNLP/fleurs-kinyarwanda (test)", "CC BY 4.0",
                        "FLEURS expert transcript; listened to by E. Kenmegne Fokam for audio/text match "
                        "(not a Kinyarwanda speaker)"])
    print(f"{len(chosen)} clips, {total:.1f} s -> {OUT}")


if __name__ == "__main__":
    main()
