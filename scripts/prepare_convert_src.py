"""Build models/llm-convert-src/: the input folder for convert_hf_to_gguf.py.

Gemma 4's tokenizer_config.json uses the transformers 5 format, where `extra_special_tokens`
is a list. llama.cpp b12925 pins transformers 4.57.6, which expects a dict there and fails with
`AttributeError: 'list' object has no attribute 'keys'`.

The downloaded files stay untouched (their SHA-256 matches the Hub). This folder holds symlinks
to them, except tokenizer_config.json, which is a copy where the list and Gemma 4's named chat
tokens go to `additional_special_tokens` (the transformers 4.x key with the same meaning). The
tokens are already in tokenizer.json, so the vocabulary written to the GGUF does not change;
only their type does (CONTROL instead of NORMAL).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models/llm-baseline"
DST = ROOT / "models/llm-convert-src"


def main() -> None:
    DST.mkdir(exist_ok=True)
    for f in SRC.iterdir():
        if f.is_file() and f.name != "tokenizer_config.json":
            link = DST / f.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(f)

    cfg = json.loads((SRC / "tokenizer_config.json").read_text())
    extra = cfg.pop("extra_special_tokens", None)
    if extra is not None and not isinstance(extra, list):
        cfg["extra_special_tokens"] = extra
        extra = []
    # transformers 5 also declares Gemma 4's chat tokens as named attributes (sot_token '<|turn>',
    # eot_token '<turn|>', think_token, soc_token, ...). 4.57 ignores attribute names it does not
    # know, so those tokens were written to the GGUF as NORMAL instead of CONTROL, and llama.cpp
    # then splits '<|turn>' in the prompt into plain text. Listing them as additional special
    # tokens makes 4.57 mark them CONTROL, as transformers 5 does.
    standard = {"bos_token", "eos_token", "unk_token", "pad_token", "mask_token", "sep_token", "cls_token"}
    named = [v for k, v in cfg.items() if k.endswith("_token") and k not in standard and isinstance(v, str)]
    cfg["additional_special_tokens"] = list(dict.fromkeys(named + (extra or [])))

    added = {t["content"] for t in json.loads((SRC / "tokenizer.json").read_text())["added_tokens"]}
    missing = [t for t in cfg.get("additional_special_tokens", []) if t not in added]
    if missing:
        raise SystemExit(f"tokens not in tokenizer.json, the vocabulary would change: {missing}")

    (DST / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(f"{DST}: additional_special_tokens = {cfg['additional_special_tokens']}")


if __name__ == "__main__":
    main()
