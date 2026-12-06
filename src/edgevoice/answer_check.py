"""Automatic checks of LLM answers against a reference (evaluation set v2).

Each check returns {"correct": bool, "format_ok": bool}:
- contains_any: the answer mentions one of the reference strings (case-insensitive). Format: any.
- last_number:  the last number in the answer equals the reference. Format: the last non-empty line
                is "Answer: <number>".
- choice_only:  the first digit 1-4 equals the reference. Format: the answer is only that digit.
- label_only:   the reference label is the only label mentioned. Format: the answer is exactly one
                label from the list.
Markdown emphasis (*, _, `), surrounding punctuation and case are ignored for the format checks.
"""
from __future__ import annotations

import re

_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def _clean(text: str) -> str:
    return re.sub(r"[*_`]", "", text).strip().strip(".:;!\"'()[] ").lower()


def _number(text: str) -> str:
    return text.replace(",", "").rstrip("0").rstrip(".") if "." in text else text.replace(",", "")


def check(answer: str, spec: dict) -> dict:
    kind = spec["type"]
    if kind == "contains_any":
        low = answer.lower()
        return {"correct": any(v.lower() in low for v in spec["values"]), "format_ok": True}
    if kind == "last_number":
        numbers = _NUMBER.findall(answer.replace("$", ""))
        correct = bool(numbers) and _number(numbers[-1]) == _number(spec["value"])
        lines = [line for line in answer.strip().splitlines() if line.strip()]
        last = _clean(lines[-1]) if lines else ""
        return {"correct": correct, "format_ok": bool(re.fullmatch(r"answer\s*:\s*\$?-?[\d.,]+", last))}
    if kind == "choice_only":
        digits = re.findall(r"[1-4]", answer)
        cleaned = _clean(answer)
        return {"correct": bool(digits) and digits[0] == spec["value"], "format_ok": cleaned == spec["value"]}
    if kind == "label_only":
        low = answer.lower()
        mentioned = [label for label in spec["labels"] if label in low]
        return {"correct": mentioned == [spec["value"]], "format_ok": _clean(answer) in spec["labels"]}
    raise ValueError(f"unknown check type: {kind}")
