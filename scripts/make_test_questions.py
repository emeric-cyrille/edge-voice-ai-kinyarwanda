"""Make spoken Kinyarwanda questions for trying the app (not part of the frozen evaluation set).

Uses Meta's MMS text-to-speech model for Kinyarwanda (facebook/mms-tts-kin, CC BY-NC 4.0),
downloaded once into models/tts-mms-kin, then runs offline. Synthetic speech is easier for the
ASR than real speakers, so these files are for demos only, never for measurements.

Download:  .venv/bin/hf download facebook/mms-tts-kin --local-dir models/tts-mms-kin
Run:       .venv/bin/python scripts/make_test_questions.py
Output:    data/raw/questions/*.wav (16 kHz mono) and questions.tsv
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/tts-mms-kin"
OUT = ROOT / "data/raw/questions"

# Drafted with an AI coding assistant, not reviewed by a Kinyarwanda speaker.
QUESTIONS = [
    ("q1_capital", "Umurwa mukuru w'u Rwanda ni uwuhe?", "What is the capital of Rwanda?", "Kigali"),
    ("q2_lake", "Ikiyaga kinini mu Rwanda ni ikihe?", "What is the largest lake in Rwanda?", "Lake Kivu"),
    ("q3_malaria", "Ni gute nakwirinda malariya?", "How can I protect myself from malaria?",
     "Mosquito net (inzitiramibu), no standing water, see a health worker"),
    ("q4_umuganda", "Umuganda ni iki?", "What is umuganda?", "Community work on the last Saturday of the month"),
    ("q5_language", "Ururimi rw'igihugu cy'u Rwanda ni uruhe?", "What is the national language of Rwanda?",
     "Kinyarwanda"),
    ("q6_greeting", "Muraho, amakuru yawe?", "Hello, how are you?", "A greeting in return"),
]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = VitsModel.from_pretrained(MODEL).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["file\tkinyarwanda\tenglish\texpected_answer"]
    for name, text, english, expected in QUESTIONS:
        torch.manual_seed(0)  # VITS samples durations and noise: fixed seed, same audio every time
        with torch.inference_mode():
            wav = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
        path = OUT / f"{name}.wav"
        sf.write(path, wav, model.config.sampling_rate, subtype="PCM_16")
        rows.append(f"{path.name}\t{text}\t{english}\t{expected}")
        print(f"{path.name}: {len(wav) / model.config.sampling_rate:.1f} s  {text}")
    (OUT / "questions.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
