"""Baseline vs optimised LLM table, from the benchmark summaries and the 0-1-2 scores.

Reads results/llm_<tag>_summary.json for both tags and results/llm_scores.csv.
Writes results/llm_comparison.csv and prints the same table.

Usage: .venv/bin/python scripts/compare_llm.py [--baseline bf16] [--optimised q4_0]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GB = 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="bf16")
    ap.add_argument("--optimised", default="q4_0")
    args = ap.parse_args()
    tags = (args.baseline, args.optimised)
    s = {t: json.loads((ROOT / f"results/llm_{t}_summary.json").read_text()) for t in tags}
    scores = {t: 0 for t in tags}
    for row in csv.DictReader(open(ROOT / "results/llm_scores.csv", encoding="utf-8")):
        if row["model"] in scores:
            scores[row["model"]] += int(row["total"])

    def wall(t):
        return sum(s[t]["median_wall_s_per_prompt"].values())

    rows = [
        ("Model size on disk (GB)", lambda t: s[t]["disk_bytes"] / GB),
        ("Peak memory, llama-server RSS (GB)", lambda t: s[t]["peak_rss_server_bytes"] / GB),
        ("Load time (s)", lambda t: s[t]["load_s"]),
        ("Generation speed (tokens/s, median)", lambda t: s[t]["median_tokens_per_s"]),
        ("Prompt processing (ms/token, median)", lambda t: s[t]["median_prompt_eval_ms_per_token"]),
        ("Time for the 5 prompts (s, sum of medians)", wall),
        ("Quality score (rubric, out of 30)", lambda t: scores[t]),
    ]
    table = []
    for name, get in rows:
        b, o = get(tags[0]), get(tags[1])
        table.append({"metric": name, tags[0]: round(b, 2), tags[1]: round(o, 2),
                      "change_pct": round((o / b - 1) * 100, 1)})
    out = ROOT / "results/llm_comparison.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"| Metric | {tags[0]} | {tags[1]} | Change |\n|---|---|---|---|")
    for r in table:
        print(f"| {r['metric']} | {r[tags[0]]} | {r[tags[1]]} | {r['change_pct']:+.1f} % |")


if __name__ == "__main__":
    main()
