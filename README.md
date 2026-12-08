# Offline voice assistant in Kinyarwanda

A voice assistant that runs on one laptop, without internet after setup. Kinyarwanda speech goes through a speech recognition model (ASR), then a language model (LLM) writes the answer.

This repository is my submission to the Edge Voice AI technical test of Digital Umuganda and Deep Learning IndabaX Cameroon (Fellowship on Edge-Based Voice AI Applications).

Author: Kenmegne Fokam Emeric Cyrille

- Technical report: [docs/Technical_report.pdf](docs/Technical_report.pdf) (English) and [docs/Rapport_technique.pdf](docs/Rapport_technique.pdf) (French, same content)
- Demo video (4 min 19 s, English narration, subtitles in [docs/Demo_video.srt](docs/Demo_video.srt)): [docs/Demo_video.mp4](docs/Demo_video.mp4)
- Effort log (time spent, obstacles, unfinished work): [docs/EFFORT_LOG.md](docs/EFFORT_LOG.md)

## How it works

| Stage | Model | How it runs |
|---|---|---|
| Speech recognition | [DigitalUmuganda/Mbaza-ASR-Afrivoice-660h](https://huggingface.co/DigitalUmuganda/Mbaza-ASR-Afrivoice-660h), Conformer-CTC, CC BY 4.0 | As published: NeMo 2.4.1 on PyTorch, CPU, 32-bit weights, greedy decoding |
| Language model | [google/gemma-4-12B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized), Gemma 4 12B, Apache 2.0 | llama.cpp build b12925, CPU. Baseline: 16-bit weights (BF16). Reduced: 4-bit weights (Q4_0), quantized here with `llama-quantize` |
| App | `app.py` and `web/` | A web page served on the laptop itself (127.0.0.1) |

The model weights are not stored in this repository. `setup.sh` downloads them.

## Results

Measured on a MacBook Pro: Intel Core i9-9880H (8 cores), 32 GB of RAM, CPU only, macOS 26.7.1.

Language model before and after the reduction, with the same prompts and the same settings:

| | BF16 (baseline) | Q4_0 (reduced) | Change |
|---|---|---|---|
| File size | 23.83 GB | 6.98 GB | -70.7 % |
| Peak memory | 24.54 GB | 14.07 GB | -42.7 % |
| Load time (1) | 96.3 s | 13.7 s | -85.8 % |
| Generation speed (2) | 1.06 tokens/s | 3.58 tokens/s | x 3.4 |
| Rubric score, series 1 (out of 30) | 24 | 23 | -1 point |
| Rubric score, series 2 (out of 30) | 24 | 22 | -2 points |
| Correct answers, series 2 | 1 of 5 | 1 of 5 | same |

(1) Not a clean comparison: part of the BF16 file was read from the disk again, while the Q4_0 file was in the file cache.

(2) All generated tokens divided by all generation time, on series 1. During series 2 the BF16 model slowed down to 0.28 tokens/s on some runs, probably for lack of memory.

Peak memory and load time are those of the series 2 runs. Series 1 gave 24.26 GB and 14.00 GB of peak memory, and load times of 105.8 s and 16.3 s.

Speech recognition, as published: word error rate of 29.4 % on 10 FLEURS clips (63 errors on 214 words), and 21.5 % without clip rw_03, whose reference turned out not to match the audio. Real-time factor 0.054, load time 2.9 s, peak memory 2.83 GB, file size 487 MB.

App with the reduced model: four complete requests took 20 to 43 s (0.5 to 1.2 s of it for the ASR), with a peak of 13.5 to 14.0 GB for the two processes together.

The full tables for each series are in `results/llm_comparison.csv` and `results/llm_comparison_v2.csv`.

## Requirements

- An Intel Mac with 32 GB of RAM. The baseline model needs about 24.5 GB of memory, the reduced one about 14 GB.
- Python 3.12.
- About 60 GB of free disk space: 51 GB of models (24.4 GB downloaded, 30.8 GB produced by the conversion), 3 GB of Python packages, 0.3 GB for llama.cpp.
- A Hugging Face account that has accepted the terms of the two models (both are gated).

Nothing was tested on another machine. On another platform, the llama.cpp binaries and the PyTorch version in `setup.sh` and `requirements/` would have to change.

## 1. Install

```bash
git clone https://github.com/emeric-cyrille/edge-voice-ai-kinyarwanda.git
cd edge-voice-ai-kinyarwanda
./setup.sh
```

`setup.sh` needs internet and looks for `python3.12` (to use another path: `PY=/path/to/python3.12 ./setup.sh`). It does three things:

1. It creates two Python environments with the exact package versions listed in `requirements/`: `.venv` for the ASR, the benchmarks, the app and the tests, and `.venv-convert` for the model conversion only.
2. It downloads llama.cpp build b12925 (macOS x64 binaries, and the sources for the conversion script) into `tools/`.
3. It downloads the two models into `models/`, at the revisions that were measured, and checks their SHA-256.

Before the downloads, the script stops if you are not logged in to the Hugging Face Hub. In that case run `.venv/bin/hf auth login`, then `./setup.sh` again.

| File | Size in bytes | SHA-256 |
|---|---|---|
| `models/asr-baseline/Mbaza-ASR-Afrivoice-660h.nemo` | 486,707,200 | `fe4de5a3988e138d4b939bfa3a7cdacb511f2adec21821d78ff4886a22a68d95` |
| `models/llm-baseline/model.safetensors` | 23,919,549,408 | `26f2cee4292298a3f9f92209643c37c80e34e011381e22434088870d9439a0a0` |

I built the environments step by step on the test laptop, then gathered the commands in this script. The script as a whole was checked with a dry run of the two package lists and a check of each step, not with a full install on a clean machine.

Quick check after the install:

```bash
.venv/bin/python -m pytest                                # 36 tests, no model needed
.venv/bin/python scripts/smoke_asr.py data/asr/rw_01.wav  # loads the ASR and transcribes one clip
```

## 2. Reduce the language model

```bash
mkdir -p models/llm-gguf

# Input folder for the converter (see below)
.venv/bin/python scripts/prepare_convert_src.py

# Baseline: the same 16-bit weights, in the GGUF format that llama.cpp reads
.venv-convert/bin/python tools/llama.cpp/llama.cpp-b12925/convert_hf_to_gguf.py \
  models/llm-convert-src --outtype bf16 \
  --outfile models/llm-gguf/gemma-4-12b-it-bf16.gguf

# Reduced model: 4-bit quantization (Q4_0), on 8 threads
tools/llama.cpp/llama-b12925/llama-quantize \
  models/llm-gguf/gemma-4-12b-it-bf16.gguf models/llm-gguf/gemma-4-12b-it-q4_0.gguf Q4_0 8
```

| Step | Time | Peak memory | Output file |
|---|---|---|---|
| Conversion to GGUF (BF16) | 710 s | 8.5 GB | 23,832,066,176 bytes |
| Quantization to Q4_0 | 60 s | 7.0 GB | 6,975,879,296 bytes |

Each step was timed once with `/usr/bin/time -l`.

The BF16 file is the baseline. It holds the same weights as the published model in another format (23.92 GB before, 23.83 GB after), so it is not counted as a reduction. Q4_0 stores each block of 32 weights as one 16-bit scale and 32 codes of 4 bits, which gives 4.5 bits per weight instead of 16. I chose this format because Google trained these weights for it, which limits the loss of quality.

Why `prepare_convert_src.py`: llama.cpp b12925 works with transformers 4.57.6, which cannot read the `tokenizer_config.json` of Gemma 4 (it is written in a newer format). The script builds `models/llm-convert-src/` with links to the downloaded files and a corrected copy of that one file. Without it, the conversion fails, or it gives a model that never stops answering because its chat tokens are read as plain text.

## 3. Run the app

```bash
.venv/bin/python app.py        # reduced model (Q4_0); add --llm bf16 for the baseline
```

Wait until both models are loaded, then open http://127.0.0.1:7860.

- Record with the microphone or upload a file (WAV, MP3, OGG, FLAC, WEBM or M4A, from 0.3 to 60 s, 20 MB at most).
- The page shows the current state, the transcript, the answer, the errors, the time of each stage and the peak memory.
- The Cancel button stops a request. The next request starts without restarting anything.
- Every request is added to `results/app_interactions.jsonl`.

The app and llama-server listen on 127.0.0.1 only, and the page loads nothing from the internet.

In the app, the model runs with its default sampling settings (temperature 1.0, top-k 64, top-p 0.95, from its `generation_config.json`), a context of 8192 tokens and no length limit. The benchmarks use other settings (greedy decoding, 128 tokens at most, see below), so that every run gives the same answer.

Cases to try:

- A silent file: refused before the ASR ("No speech detected").
- A file that is not audio, for example a text file renamed to `.mp3`: refused ("Cannot read ... as audio").
- `data/asr/rw_07.wav`: a transcription error that reaches the answer. The reference reads "Falklands" and "Falkland (FKP)"; the ASR writes "frikaranse" and "frikilandi" (6 errors on 19 words). Without the name of the place, the model answers about prices in Rwanda.

The partner logos are not stored in this repository (third-party trademarks). Download them once:

```bash
mkdir -p web/brand
curl -L --retry 5 -o web/brand/digital-umuganda.svg https://digitalumuganda.com/logo.svg
curl -L --retry 5 -o web/brand/digital-umuganda-white.svg https://digitalumuganda.com/logo_white.svg
curl -L --retry 5 -o web/brand/indabax-cameroon-light.png https://www.indabaxcameroon.org/brand/logo-on-light.png
curl -L --retry 5 -o web/brand/indabax-cameroon-dark.png https://www.indabaxcameroon.org/brand/logo-on-dark.png
```

Without them, the page shows the names of the organisations instead.

## 4. Redo the measurements

```bash
# Speech recognition: WER, real-time factor, load time, memory (about 1 minute)
.venv/bin/python scripts/bench_asr.py

# Language model, series 1 (Q4_0: about 9 minutes, BF16: about 32 minutes)
.venv/bin/python scripts/bench_llm.py --model q4_0
.venv/bin/python scripts/bench_llm.py --model bf16

# Language model, series 2 (Q4_0: about 6 minutes, BF16: about 22 minutes)
.venv/bin/python scripts/bench_llm.py --model q4_0 --set v2
.venv/bin/python scripts/bench_llm.py --model bf16 --set v2

# Baseline against reduced model
.venv/bin/python scripts/compare_llm.py
.venv/bin/python scripts/compare_llm.py --set v2
```

Close the other applications before a BF16 run: the model takes 24.5 GB of the 32 GB.

These commands replace the files in `results/`. To redo one measurement without touching them, give another tag:

```bash
.venv/bin/python scripts/bench_asr.py --tag check
.venv/bin/python scripts/bench_llm.py --model q4_0 --prompts p1_qa_capital --tag check
```

The results then go to `results/asr_check_*` and `results/llm_check_*`.

| File in `results/` | Content |
|---|---|
| `asr_nemo_fp32_runs.csv` | Time of every run, for each clip |
| `asr_nemo_fp32_transcripts.csv` | Reference, transcript and error counts for each clip |
| `asr_nemo_fp32_summary.json` | WER, real-time factor, load time, memory, file size, software versions |
| `llm_<tag>_runs.csv` | Token counts and times of every run, for each prompt |
| `llm_<tag>_responses.json` | The answers, next to the expected behaviour (and the automatic check for series 2) |
| `llm_<tag>_summary.json` | Load time, peak memory, speed, settings |
| `llm_scores.csv`, `llm_scores_v2.csv` | Rubric scores, each with its justification and fact check |
| `llm_comparison.csv`, `llm_comparison_v2.csv` | Baseline against reduced model |
| `app_interactions.jsonl` | Every request made in the app: time of each stage, peak memory, status |

The tags are `bf16` and `q4_0` for series 1, `bf16_v2` and `q4_0_v2` for series 2.

The rubric scores are given by hand after reading the answers: 0, 1 or 2 for relevance, for instruction following and for intelligibility. With the benchmark settings a model gives the same answer at every run, so the scores stay valid as long as the answers are the same.

## 5. Tests

```bash
.venv/bin/python -m pytest
```

36 tests. They use stand-ins for the two models, so they run in a few seconds. They cover the metric calculations (text normalisation, WER, real-time factor, median), the audio checks (empty, too short, silent or unreadable file), the errors of the pipeline and of the app, cancellation, consecutive requests, a wrong transcript passed on to the language model, the prompt format, the automatic answer checks of series 2 and the PyTorch compatibility module.

## Evaluation data

The data were frozen before the measurements. The baseline and the reduced model receive the same inputs.

**Speech, `data/asr/`.** 10 clips, 128.5 s in total, from the test split of [FLEURS Kinyarwanda](https://huggingface.co/datasets/mbazaNLP/fleurs-kinyarwanda) (CC BY 4.0). `manifest.csv` gives the reference text, the duration, the speaker's gender, the source file and the licence of each clip. The selection rules were fixed before any transcription and are written in `scripts/prepare_asr_data.py`: test split only, no digits in the reference, 11 to 20 s, one recording per sentence, male and female speakers in turn, order given by the SHA-256 of the file name. The references are the FLEURS transcripts. As the `reference_check` column of the manifest says, I listened to the clips to check that audio and text go together, but I do not speak Kinyarwanda. Clip rw_03 does not match its reference, which I noticed after the measurement: the set was left as it was, and the WER is given with and without this clip.

To build the clips again (the dataset is gated, 557 MB):

```bash
.venv/bin/hf download mbazaNLP/fleurs-kinyarwanda test.tsv audio/test.tar.xz \
  --repo-type dataset --local-dir data/raw/fleurs-kinyarwanda
.venv/bin/python scripts/prepare_asr_data.py
git status --short data/asr    # shows any difference from the frozen set
```

**Prompts, `data/llm/`.** Each prompt comes with its expected behaviour, written before the runs.

- Series 1, `prompts.json`, frozen on 2 December 2026. Five prompts written for this test: two factual questions, one summary and two instruction prompts (a list of three tips, an explanation in two sentences). The Kinyarwanda text was translated from English by machine and was not reviewed by a speaker.
- Series 2, `prompts_v2.json`, frozen on 6 December 2026. Five items taken from published datasets, so that neither the questions nor the expected answers come from me: AfriQA (CC BY-SA 4.0), AfriMGSM (Apache 2.0), Belebele (CC BY-SA 4.0) and two items from SIB-200 (CC BY-SA 4.0). Rules: test split, pinned dataset revisions, fixed random order (seed 42), first item. The instruction around each item is in English and the Kinyarwanda content is unchanged. `scripts/prepare_llm_eval.py` builds the file again. The four AfriQA items that were skipped (wrong or out-of-date reference, unclear question) are listed in the file with the reason.

## How the measurements are made

- Each input is run once to warm up, then three times. The median is reported and every run is kept in the CSV files.
- Language model: greedy decoding (temperature 0, seed 42), 128 new tokens at most, context of 1024 tokens, 8 threads, prompt cache off, thinking turned off. The settings are the same for both versions.
- Tokens are counted by llama.cpp with the model's own tokenizer. The prompt count includes the chat template.
- Memory is the resident memory of the process (RSS), read every 10 ms with psutil; the highest value is kept. For the language model it is the llama-server process, memory-mapped weights included.
- Load time is measured after the model file has already been read once, so it is not a cold start. The 6.98 GB file stays in the file cache of the system; the 23.83 GB file does not stay there entirely on this machine.
- WER is the total number of errors (substitutions, deletions, insertions) over all clips, divided by the total number of reference words. It is not the mean of the WER of each clip.
- Before the WER, the reference and the transcript go through the same rules: Unicode NFC and lowercase; typographic apostrophes become plain ones and stay inside words (n'abana, y'u Rwanda); any other punctuation becomes a space; repeated spaces are merged.
- The real-time factor is the transcription time divided by the duration of the audio.

## Versions

| Component | Version |
|---|---|
| Python | 3.12.1 |
| PyTorch, torchaudio | 2.2.2 (the last release for Intel Macs) |
| NeMo | 2.4.1 |
| NumPy | 1.26.4 |
| llama.cpp | build b12925 (commit 58bd04a05) |
| FastAPI, Uvicorn | 0.115.12, 0.34.0 |
| psutil | 7.2.2 |
| soundfile, librosa, imageio-ffmpeg | 0.14.0, 0.11.0, 0.8.2 |
| pytest | 9.2.0 |
| Conversion environment | transformers 4.57.6, PyTorch 2.2.2 |

Every package with its exact version: `requirements/venv.txt` and `requirements/venv-convert.txt`.

Two things had to be worked around because of the old PyTorch. NeMo 2.4.1 imports a module that only exists from PyTorch 2.3: `src/edgevoice/torch_compat.py` provides a stand-in and checks that the model never uses that code. And pyarrow is kept at 20.0.0, because the version that pip installs by default does not import with NumPy 1.x.

## Repository layout

```
app.py                local server: serves the page, receives the audio, streams the answer
web/                  the page (HTML, CSS, JavaScript, no build step)
src/edgevoice/
  audio.py            audio loading and checks: 16 kHz mono, duration, silence, unreadable file
  asr.py              loads and runs the ASR model with NeMo
  llm.py              starts llama-server and generates the answer
  pipeline.py         audio check, ASR, then LLM, with the time of each stage
  interaction.py      one request of the app: progress, cancellation, log entry
  memory.py           peak memory, read every 10 ms
  metrics.py          text normalisation, WER, real-time factor, median
  answer_check.py     automatic checks of the series 2 answers
  torch_compat.py     lets NeMo 2.4.1 run on PyTorch 2.2.2
scripts/              data preparation, model conversion, benchmarks, comparison
data/                 frozen evaluation data: clips, references, prompts
results/              raw measurements (CSV, JSON) and model answers
tests/                36 automated tests
requirements/         exact package versions of the two environments
setup.sh              installation and downloads
pyproject.toml        pytest settings
docs/                 technical report (English and French), demo video and effort log
```

## Limits

- One laptop and small evaluation sets (10 clips, 5 prompts per series): the figures describe this machine, not the general level of the models in Kinyarwanda.
- I do not speak Kinyarwanda. I read the model answers through machine translation, and the rubric scores have not been confirmed by a speaker.
- Only the language model was reduced. The ASR runs as published.
- The limit of 128 tokens cut one answer of series 1 (the list of tips) in both versions.
- The baseline model fills the memory of this laptop (24.5 GB out of 32 GB), so its runs were less regular than those of the reduced model.
- Nothing was tested on a phone.

## Sources and licences

The models and datasets keep their own licences: Mbaza ASR (CC BY 4.0), Gemma 4 (Apache 2.0), FLEURS Kinyarwanda (CC BY 4.0), AfriQA, Belebele and SIB-200 (CC BY-SA 4.0), AfriMGSM (Apache 2.0). The 10 clips in `data/asr/` come from FLEURS Kinyarwanda and were only converted to 16 kHz mono WAV files; the manifest gives their source. Each item of `data/llm/prompts_v2.json` carries its source, its licence and the paper to cite. The app runs on llama.cpp (MIT) and NVIDIA NeMo (Apache 2.0).
