#!/usr/bin/env bash
# One-time setup (needs internet). After this, everything runs offline.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python3.12}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
# Intel Macs: the last PyTorch wheel is 2.2.2, so NeMo is pinned to 2.4.1 (NeMo >= 3.0 needs torch >= 2.6).
.venv/bin/pip install --retries 10 --timeout 60 \
  "torch==2.2.2" "torchaudio==2.2.2" "numpy<2" "nemo_toolkit[asr]==2.4.1" \
  imageio-ffmpeg onnx onnxruntime pytest "huggingface_hub[cli]"
# pyarrow >= 21 needs numpy 2, which breaks torch 2.2.2. NeMo imports `datasets` (-> pyarrow) but
# does not use it for inference, so pip's "datasets requires pyarrow>=21" warning is harmless.
.venv/bin/pip install --retries 10 --timeout 60 --only-binary=pyarrow "pyarrow==20.0.0"
# torch.nn.attention (torch >= 2.3) is provided by src/edgevoice/torch_compat.py at runtime.
# Local web app (app.py): FastAPI + uvicorn only; the page in web/ has no build step and no CDN.
.venv/bin/pip install --retries 10 --timeout 60 "fastapi==0.115.12" "uvicorn==0.34.0"

# Second venv for llama.cpp's convert_hf_to_gguf.py. Deviations from its requirements file:
# torch 2.2.2 instead of 2.11 (no newer Intel Mac wheel), numpy 1.x, and gguf-py is not installed
# (it pins numpy >= 2.2.6); the script imports gguf-py from the llama.cpp sources instead.
[ -d .venv-convert ] || "$PY" -m venv .venv-convert
.venv-convert/bin/pip install --retries 10 --timeout 60 \
  --only-binary=sentencepiece,tokenizers,safetensors \
  "torch==2.2.2" "numpy<2" "transformers==4.57.6" \
  "sentencepiece>=0.1.98,<0.3.0" "protobuf>=4.21.0,<5.0.0" safetensors tqdm pyyaml requests

# Models (gated on the Hub: accept the terms, then `hf auth login`).
.venv/bin/hf download DigitalUmuganda/Mbaza-ASR-Afrivoice-660h Mbaza-ASR-Afrivoice-660h.nemo \
  --local-dir models/asr-baseline
.venv/bin/hf download google/gemma-4-12B-it-qat-q4_0-unquantized \
  model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json \
  chat_template.jinja processor_config.json \
  --local-dir models/llm-baseline

# llama.cpp (pinned build): prebuilt macOS x64 binaries + sources for convert_hf_to_gguf.py
LLAMA_TAG=b12925
mkdir -p tools/llama.cpp && cd tools/llama.cpp
curl -fL --retry 5 -C - -o "llama-$LLAMA_TAG-bin-macos-x64.tar.gz" \
  "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-bin-macos-x64.tar.gz"
curl -fL --retry 5 -C - -o "$LLAMA_TAG.tar.gz" \
  "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMA_TAG.tar.gz"
tar -xzf "llama-$LLAMA_TAG-bin-macos-x64.tar.gz" && tar -xzf "$LLAMA_TAG.tar.gz"
