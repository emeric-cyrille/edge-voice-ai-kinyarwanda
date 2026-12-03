"""ASR benchmark on the frozen evaluation set (data/asr/manifest.csv).

For each clip: 1 warm-up run + 3 measured runs; every run is kept, the median is reported.
Load time is measured separately in the same process, after the .nemo file was read at least
once before (OS file cache warm): it is a cached load, not a cold one.

Outputs (results/):
    asr_<tag>_runs.csv         one row per clip and run
    asr_<tag>_transcripts.csv  reference, hypothesis, edit counts per clip
    asr_<tag>_summary.json     WER, RTF, load time, memory, disk size, environment

Usage: .venv/bin/python scripts/bench_asr.py [--tag nemo_fp32]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edgevoice.audio import SAMPLE_RATE, load_audio  # noqa: E402
from edgevoice.memory import PeakRSS, process_max_rss  # noqa: E402
from edgevoice.metrics import edit_counts, global_wer, normalize, rtf  # noqa: E402

WARMUP, MEASURED = 1, 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="nemo_fp32")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    clips = list(csv.DictReader(open(ROOT / "data/asr/manifest.csv", encoding="utf-8")))
    audio = {c["id"]: load_audio(ROOT / "data/asr" / c["file"]) for c in clips}

    from edgevoice.asr import NemoASR

    asr = NemoASR(threads=args.threads)
    rss_after_load = PeakRSS()._proc.memory_info().rss

    runs, transcripts = [], []
    with PeakRSS() as mem:
        for c in clips:
            wav = audio[c["id"]]
            texts, times = [], []
            for i in range(WARMUP + MEASURED):
                t0 = time.perf_counter()
                text = asr.transcribe(wav)
                elapsed = time.perf_counter() - t0
                runs.append({"clip": c["id"], "run": i, "warmup": i < WARMUP,
                             "audio_s": round(len(wav) / SAMPLE_RATE, 3), "seconds": round(elapsed, 4)})
                texts.append(text)
                times.append(elapsed)
            if len(set(texts)) != 1:
                print(f"warning: {c['id']} gave different transcripts across runs", file=sys.stderr)
            ec = edit_counts(c["reference"], texts[-1])
            transcripts.append({
                "clip": c["id"], "audio_s": round(len(wav) / SAMPLE_RATE, 3),
                "median_s": round(statistics.median(times[WARMUP:]), 4),
                "reference": c["reference"], "hypothesis": texts[-1],
                "reference_norm": normalize(c["reference"]), "hypothesis_norm": normalize(texts[-1]),
                "ref_words": ec.ref_words, "sub": ec.substitutions, "del": ec.deletions,
                "ins": ec.insertions, "errors": ec.errors,
            })

    total_audio = sum(t["audio_s"] for t in transcripts)
    total_time = sum(t["median_s"] for t in transcripts)
    summary = {
        "tag": args.tag,
        "model": str(asr.path.relative_to(ROOT)),
        "disk_bytes": asr.path.stat().st_size,
        "precision": "FP32",
        "runtime": "NeMo (PyTorch CPU), greedy CTC",
        "threads": args.threads,
        "clips": len(transcripts),
        "total_audio_s": round(total_audio, 3),
        "ref_words": sum(t["ref_words"] for t in transcripts),
        "errors": sum(t["errors"] for t in transcripts),
        "wer": round(global_wer([(t["reference"], t["hypothesis"]) for t in transcripts]), 4),
        "total_transcription_s_median": round(total_time, 4),
        "rtf": round(rtf(total_time, total_audio), 4),
        "runs": f"{WARMUP} warm-up + {MEASURED} measured per clip; per-clip median, summed",
        "import_s": round(asr.import_seconds, 3),
        "load_s": round(asr.load_seconds, 3),
        "load_kind": "cached (file read before, OS page cache warm); restore_from only, imports excluded",
        "rss_after_load_bytes": rss_after_load,
        "peak_rss_inference_bytes": mem.peak,
        "process_max_rss_bytes": process_max_rss(),
        "memory_method": "psutil RSS sampled every 10 ms during all inference runs; ru_maxrss for the whole process",
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "macos": platform.mac_ver()[0]},
    }
    import torch
    import nemo
    summary["environment"].update(torch=torch.__version__, nemo=nemo.__version__)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for name, rows in (("runs", runs), ("transcripts", transcripts)):
        with open(out / f"asr_{args.tag}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out / f"asr_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("wer", "errors", "ref_words", "rtf", "load_s",
                                              "peak_rss_inference_bytes")}, indent=2))


if __name__ == "__main__":
    main()
