# Edge Voice AI — Kinyarwanda

Offline voice assistant on a single laptop: Kinyarwanda speech → local ASR → local LLM → text answer, with no internet after setup.
Built for the Digital Umuganda × Deep Learning IndabaX Cameroon technical test (Fellowship on Edge-Based Voice AI Applications).

## Models

| Role | Model | Format | Size |
|---|---|---|---|
| ASR | [DigitalUmuganda/Mbaza-ASR-Afrivoice-660h](https://huggingface.co/DigitalUmuganda/Mbaza-ASR-Afrivoice-660h) (Conformer-CTC, CC BY 4.0) | `.nemo` | 487 MB |
| LLM | [google/gemma-4-12B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized) (Apache 2.0) | safetensors | 23.9 GB |

Model weights are not stored in this repository. `setup.sh` downloads them into `models/` (both repos are gated: accept the terms on the Hub, then `hf auth login`).

## Setup

```bash
./setup.sh                 # one time, needs internet
.venv/bin/python -m pytest # metric tests
```

Tested on: MacBook Pro, Intel Core i9-9880H (8 cores), 32 GB RAM, macOS 26, CPU only, Python 3.12.
The last PyTorch release for Intel Macs is 2.2.2, so NeMo is pinned to 2.4.1.

## Web app

```bash
.venv/bin/python app.py    # then open http://127.0.0.1:7860 (add --llm bf16 for the baseline)
```

The partner logos are not stored in this repository (third-party trademarks). Download them once:

```bash
mkdir -p web/brand
curl -L --retry 5 -o web/brand/digital-umuganda.svg https://digitalumuganda.com/logo.svg
curl -L --retry 5 -o web/brand/digital-umuganda-white.svg https://digitalumuganda.com/logo_white.svg
curl -L --retry 5 -o web/brand/indabax-cameroon-light.png https://www.indabaxcameroon.org/brand/logo-on-light.png
curl -L --retry 5 -o web/brand/indabax-cameroon-dark.png https://www.indabaxcameroon.org/brand/logo-on-dark.png
```

Without them, the page shows the organisations' names instead.

## Layout

```
src/edgevoice/   pipeline code (metrics.py: WER, RTF, median of runs)
tests/           automated tests for metrics and error handling
data/            evaluation clips and prompts (frozen before measuring)
results/         raw measurements (CSV / JSON)
docs/            effort log and report
```

## Status

Work in progress. See `docs/PROJECT_NOTES.md` and `docs/EFFORT_LOG.md`.
