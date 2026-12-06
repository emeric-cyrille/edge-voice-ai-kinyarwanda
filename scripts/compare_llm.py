"""Baseline vs optimised LLM table, from the benchmark summaries and the 0-1-2 scores.

Reads results/llm_<tag>_summary.json, _runs.csv and _responses.json for both tags, and the scores
file. Writes the comparison CSV and prints the same table.

Generation speed is given two ways: the median of per-run tokens/s (as in the summaries), and the
pooled rate (all generated tokens / all generation time over the measured runs). With 2-token
answers (v2 prompts 3-5), per-run tokens/s is noisy, so the pooled rate is the better figure.

Usage: .venv/bin/python scripts/compare_llm.py                 (v1: bf16 vs q4_0)
       .venv/bin/python scripts/compare_llm.py --set v2        (v2: bf16_v2 vs q4_0_v2)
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
    ap.add_argument("--set", default="v1", choices=["v1", "v2"])
    args = ap.parse_args()
    suffix = "" if args.set == "v1" else f"_{args.set}"
    tags = (f"bf16{suffix}", f"q4_0{suffix}")
    s = {t: json.loads((ROOT / f"results/llm_{t}_summary.json").read_text()) for t in tags}
    scores = {t: 0 for t in tags}
    for row in csv.DictReader(open(ROOT / f"results/llm_scores{suffix}.csv", encoding="utf-8")):
        if row["model"] in scores:
            scores[row["model"]] += int(row["total"])

    def pooled(t):
        runs = [r for r in csv.DictReader(open(ROOT / f"results/llm_{t}_runs.csv", encoding="utf-8"))
                if r["warmup"] == "False"]
        return sum(int(r["generated_tokens"]) for r in runs) / sum(float(r["generation_ms"]) for r in runs) * 1000

    responses = {t: json.loads((ROOT / f"results/llm_{t}_responses.json").read_text()) for t in tags}

    def correct(t):
        return sum(r["auto_check"]["correct"] for r in responses[t])

    def wall(t):
        return sum(s[t]["median_wall_s_per_prompt"].values())

    rows = [
        ("Model size on disk (GB)", lambda t: s[t]["disk_bytes"] / GB),
        ("Peak memory, llama-server RSS (GB)", lambda t: s[t]["peak_rss_server_bytes"] / GB),
        ("Load time (s)", lambda t: s[t]["load_s"]),
        ("Generation speed (tokens/s, median of runs)", lambda t: s[t]["median_tokens_per_s"]),
        ("Generation speed (tokens/s, pooled)", pooled),
        ("Prompt processing (ms/token, median)", lambda t: s[t]["median_prompt_eval_ms_per_token"]),
        ("Time for the 5 prompts (s, sum of medians)", wall),
        ("Quality score (rubric, out of 30)", lambda t: scores[t]),
    ]
    if all("auto_check" in r for t in tags for r in responses[t]):
        rows.append(("Correct answers (automatic check, out of 5)", correct))
    table = []
    for name, get in rows:
        b, o = get(tags[0]), get(tags[1])
        table.append({"metric": name, tags[0]: round(b, 2), tags[1]: round(o, 2),
                      "change_pct": round((o / b - 1) * 100, 1) if b else None})
    out = ROOT / f"results/llm_comparison{suffix}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"| Metric | {tags[0]} | {tags[1]} | Change |\n|---|---|---|---|")
    for r in table:
        change = "n/a" if r["change_pct"] is None else f"{r['change_pct']:+.1f} %"
        print(f"| {r['metric']} | {r[tags[0]]} | {r[tags[1]]} | {change} |")


if __name__ == "__main__":
    main()
