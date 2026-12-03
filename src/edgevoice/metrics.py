"""ASR and timing metrics.

Normalisation rules (applied to both reference and hypothesis before WER):
1. Unicode NFC, then lowercase.
2. Typographic apostrophes (’ ‘ `) become a plain apostrophe. Apostrophes are kept
   inside words because Kinyarwanda elision (n'abana, y'u Rwanda) is part of the word.
3. Every other punctuation character becomes a space.
4. Runs of whitespace collapse to one space; leading/trailing spaces are removed.

Global WER = (substitutions + deletions + insertions summed over all clips)
             / (reference words summed over all clips).
It is not the mean of per-clip WERs.
"""
from __future__ import annotations

import re
import statistics
import unicodedata
from dataclasses import dataclass

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'", "ʼ": "'"})
_NON_WORD = re.compile(r"[^\w']+", flags=re.UNICODE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().translate(_APOSTROPHES)
    text = _NON_WORD.sub(" ", text)
    # an apostrophe alone or at a word edge is punctuation, not elision
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def edit_counts(reference: str, hypothesis: str) -> EditCounts:
    """Word-level Levenshtein alignment on normalised text."""
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    # dp[i][j] = (cost, subs, dels, ins) for ref[:i] vs hyp[:j]
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                best = prev[j - 1]
            else:
                s, d, n = prev[j - 1], prev[j], cur[j - 1]
                best = min(
                    (s[0] + 1, s[1] + 1, s[2], s[3]),
                    (d[0] + 1, d[1], d[2] + 1, d[3]),
                    (n[0] + 1, n[1], n[2], n[3] + 1),
                )
            cur.append(best)
        prev = cur
    _, subs, dels, ins = prev[-1]
    return EditCounts(subs, dels, ins, len(ref))


def align(reference: str, hypothesis: str) -> list[tuple[str, str, str]]:
    """Word alignment on normalised text, for display: (op, ref_word, hyp_word) with op in
    "ok", "sub", "del" (ref_word missing from the hypothesis), "ins" (extra hyp_word)."""
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    cost = [[i + j if i * j == 0 else 0 for j in range(len(hyp) + 1)] for i in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            same = ref[i - 1] == hyp[j - 1]
            cost[i][j] = min(cost[i - 1][j - 1] + (0 if same else 1), cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    ops, i, j = [], len(ref), len(hyp)
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def global_wer(pairs: list[tuple[str, str]]) -> float:
    """pairs = [(reference, hypothesis), ...]."""
    counts = [edit_counts(r, h) for r, h in pairs]
    ref_words = sum(c.ref_words for c in counts)
    if ref_words == 0:
        raise ValueError("references contain no words after normalisation")
    return sum(c.errors for c in counts) / ref_words


def rtf(processing_seconds: float, audio_seconds: float) -> float:
    """Real-time factor: processing time / audio duration (< 1 is faster than real time)."""
    if audio_seconds <= 0:
        raise ValueError("audio duration must be positive")
    return processing_seconds / audio_seconds


def median_of_runs(values: list[float], warmup: int = 1, measured: int = 3) -> float:
    """Drop the warm-up runs, return the median of the measured runs."""
    if len(values) != warmup + measured:
        raise ValueError(f"expected {warmup + measured} runs, got {len(values)}")
    return statistics.median(values[warmup:])
