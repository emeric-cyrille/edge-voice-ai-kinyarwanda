#!/usr/bin/env bash
# One-time setup on an Intel Mac (needs internet and about 60 GB of free disk space).
# After it, everything runs offline. It can be run again: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python3.12}
PIP_OPTS=(--retries 10 --timeout 60 --no-deps)

# 1. Python environments, with the exact package versions used for the measurements.
#    The reasons for the main pins are at the top of the two files in requirements/.
#    torch.nn.attention (torch >= 2.3), which NeMo 2.4.1 imports, is provided at runtime by
#    src/edgevoice/torch_compat.py.
#      .venv          ASR, benchmarks, web app, tests
#      .venv-convert  llama.cpp's convert_hf_to_gguf.py only
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install "${PIP_OPTS[@]}" -r requirements/venv.txt
[ -d .venv-convert ] || "$PY" -m venv .venv-convert
.venv-convert/bin/pip install --upgrade pip
.venv-convert/bin/pip install "${PIP_OPTS[@]}" -r requirements/venv-convert.txt

# 2. llama.cpp, pinned build: prebuilt macOS x64 binaries, and the sources for
#    convert_hf_to_gguf.py.
LLAMA_TAG=b12925
LLAMA_BIN="llama-$LLAMA_TAG-bin-macos-x64.tar.gz"
LLAMA_SRC="$LLAMA_TAG.tar.gz"
mkdir -p tools/llama.cpp
(
  cd tools/llama.cpp
  if [ ! -x "llama-$LLAMA_TAG/llama-server" ]; then
    curl -fL --retry 5 -C - -o "$LLAMA_BIN" \
      "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/$LLAMA_BIN"
    tar -xzf "$LLAMA_BIN"
  fi
  if [ ! -f "llama.cpp-$LLAMA_TAG/convert_hf_to_gguf.py" ]; then
    curl -fL --retry 5 -C - -o "$LLAMA_SRC" \
      "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMA_TAG.tar.gz"
    tar -xzf "$LLAMA_SRC"
  fi
)

# 3. Models, at the revisions that were measured. Both repositories are gated on the Hugging
#    Face Hub: accept their terms on the model pages, then log in.
if ! .venv/bin/python -c "import sys; from huggingface_hub import get_token; sys.exit(0 if get_token() else 1)"; then
  echo "Not logged in to the Hugging Face Hub." >&2
  echo "Run '.venv/bin/hf auth login', then run ./setup.sh again." >&2
  exit 1
fi
.venv/bin/hf download DigitalUmuganda/Mbaza-ASR-Afrivoice-660h Mbaza-ASR-Afrivoice-660h.nemo \
  --revision b0f6082dd0cbeea46e8b99ad01baf0712e41691b --local-dir models/asr-baseline
.venv/bin/hf download google/gemma-4-12B-it-qat-q4_0-unquantized \
  model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json \
  chat_template.jinja processor_config.json \
  --revision b6ed86275a6a5735884e208bfed95b445a684ca2 --local-dir models/llm-baseline

# The two weight files must be the ones that were measured (SHA-256 published on the Hub).
shasum -a 256 -c <<'EOF'
fe4de5a3988e138d4b939bfa3a7cdacb511f2adec21821d78ff4886a22a68d95  models/asr-baseline/Mbaza-ASR-Afrivoice-660h.nemo
26f2cee4292298a3f9f92209643c37c80e34e011381e22434088870d9439a0a0  models/llm-baseline/model.safetensors
EOF

echo "Setup done. Next step: reduce the language model (see the README)."
