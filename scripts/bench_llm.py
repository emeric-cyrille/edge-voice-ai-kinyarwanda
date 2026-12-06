"""LLM benchmark on the 5 frozen prompts (data/llm/prompts.json), run directly (no ASR).

For each prompt: 1 warm-up run + 3 measured runs with identical settings (greedy, 128 new tokens
max, context 1024, 8 threads, prompt cache off). Every run is kept; medians are reported.
Load time: llama-server start until /health is ok. The GGUF was read before, so the OS file cache
may hold part of it: this is a cached load unless the machine was rebooted just before.
Memory: RSS of the llama-server process sampled every 10 ms during all runs. The weights are
memory-mapped, so resident mapped pages are included.
Token counts: reported by llama.cpp (prompt_n, predicted_n) using the GGUF tokenizer.

Outputs (results/): llm_<tag>_runs.csv, llm_<tag>_responses.json (for 0-1-2 scoring),
llm_<tag>_summary.json

With a prompt set that has `check` fields (v2), each response also gets the automatic check
(edgevoice.answer_check) of its last measured run.

Usage: .venv/bin/python scripts/bench_llm.py --model q4_0 [--prompts p1_qa_capital,...] [--measured 3]
       .venv/bin/python scripts/bench_llm.py --model q4_0 --set v2     (data/llm/prompts_v2.json, tag q4_0_v2)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edgevoice.answer_check import check  # noqa: E402
from edgevoice.llm import CONTEXT, GENERATION, THREADS, LlamaServer  # noqa: E402
from edgevoice.memory import PeakRSS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="bf16, q4_0 or a .gguf path")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--set", default="v1", choices=["v1", "v2"], help="prompt set: v1 prompts.json, v2 prompts_v2.json")
    ap.add_argument("--prompts", default=None, help="comma-separated prompt ids (default: all 5)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--measured", type=int, default=3)
    args = ap.parse_args()
    tag = args.tag or (args.model if args.set == "v1" else f"{args.model}_{args.set}")

    spec = json.loads((ROOT / ("data/llm/prompts.json" if args.set == "v1" else "data/llm/prompts_v2.json")).read_text())
    prompts = spec["prompts"]
    if args.prompts:
        wanted = args.prompts.split(",")
        prompts = [p for p in prompts if p["id"] in wanted]

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    runs, responses = [], []
    with LlamaServer(args.model, log_path=out / f"llm_{tag}_server.log") as llm:
        print(f"loaded {llm.model_path.name} in {llm.load_seconds:.1f} s", flush=True)
        with PeakRSS(pid=llm.pid) as mem:
            for p in prompts:
                comps = []
                for i in range(args.warmup + args.measured):
                    c = llm.complete(p["prompt"])
                    comps.append(c)
                    runs.append({"prompt": p["id"], "run": i, "warmup": i < args.warmup,
                                 "prompt_tokens": c.prompt_tokens, "generated_tokens": c.generated_tokens,
                                 "prompt_ms": round(c.prompt_ms, 1), "generation_ms": round(c.generation_ms, 1),
                                 "tokens_per_s": round(c.tokens_per_s, 3), "wall_s": round(c.wall_s, 3),
                                 "stop_reason": c.stop_reason})
                    print(f"{p['id']} run {i}: {c.generated_tokens} tok, {c.tokens_per_s:.2f} tok/s, "
                          f"{c.wall_s:.1f} s, stop={c.stop_reason}", flush=True)
                measured = comps[args.warmup:]
                responses.append({
                    "prompt_id": p["id"], "task": p["task"], "prompt": p["prompt"],
                    "expected_behaviour": p["expected_behaviour"], "response": measured[-1].text,
                    "identical_across_runs": len({c.text for c in comps}) == 1,
                    "median_wall_s": round(statistics.median(c.wall_s for c in measured), 3),
                    "median_tokens_per_s": round(statistics.median(c.tokens_per_s for c in measured), 3),
                    "generated_tokens": measured[-1].generated_tokens,
                    "stop_reason": measured[-1].stop_reason,
                    **({"reference": p["reference"], "auto_check": check(measured[-1].text, p["check"])}
                       if "check" in p else {}),
                    "scores": {"relevance": None, "instruction_following": None, "intelligibility": None,
                               "justification": None, "factual_issues": None},
                })
        load_s, model_path = llm.load_seconds, llm.model_path

    measured_runs = [r for r in runs if not r["warmup"]]
    summary = {
        "tag": tag,
        "model": str(model_path.relative_to(ROOT)),
        "disk_bytes": model_path.stat().st_size,
        "runtime": "llama.cpp b12925 llama-server, CPU",
        "settings": {**GENERATION, "context": CONTEXT, "threads": THREADS, "thinking": "off"},
        "prompts": [p["id"] for p in prompts],
        "runs": f"{args.warmup} warm-up + {args.measured} measured per prompt",
        "load_s": round(load_s, 2),
        "load_kind": "cached unless stated otherwise (GGUF read earlier in the session)",
        "peak_rss_server_bytes": mem.peak,
        "memory_method": "psutil RSS of llama-server sampled every 10 ms during all runs (mmapped weights included)",
        "median_tokens_per_s": round(statistics.median(r["tokens_per_s"] for r in measured_runs), 3),
        "median_prompt_eval_ms_per_token": round(statistics.median(
            r["prompt_ms"] / r["prompt_tokens"] for r in measured_runs if r["prompt_tokens"]), 2),
        "median_wall_s_per_prompt": {r["prompt_id"]: r["median_wall_s"] for r in responses},
        "token_counting": spec["token_counting"],
    }
    with open(out / f"llm_{tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)
    (out / f"llm_{tag}_responses.json").write_text(json.dumps(responses, indent=2, ensure_ascii=False))
    (out / f"llm_{tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("load_s", "peak_rss_server_bytes", "median_tokens_per_s")}, indent=2))


if __name__ == "__main__":
    main()
