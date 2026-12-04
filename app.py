"""Offline Kinyarwanda voice assistant: speech -> local ASR -> local LLM -> text answer.

Run:  .venv/bin/python app.py [--llm q4_0|bf16] [--port 7860]   then open http://127.0.0.1:7860

Everything runs on this machine. A FastAPI server on 127.0.0.1 serves a static web page (web/,
no build step, no CDN, no web fonts) and a small JSON API. NeMo ASR runs in this process and
llama.cpp `llama-server` runs as a child process on 127.0.0.1. Both models are loaded once at
startup and stay loaded. Each interaction is appended to results/app_interactions.jsonl.

API
  GET  /api/info                  models, load times
  GET  /api/samples               the 10 frozen evaluation clips (with reference transcripts)
  GET  /api/samples/{id}/audio    one clip (WAV)
  POST /api/run                   body = audio bytes (or ?sample=rw_02); streams NDJSON events
                                  (see edgevoice.interaction); ?override= replaces the transcript
                                  for the labelled error-propagation demo
  POST /api/cancel                cancels the running interaction (closing the stream does too)
  GET  /api/history               last logged interactions
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import queue
import shutil
import signal
import sys
import tempfile
import threading
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from edgevoice.interaction import run_interaction  # noqa: E402
from edgevoice.pipeline import Pipeline  # noqa: E402

WEB = ROOT / "web"
DATA = ROOT / "data/asr"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def load_samples() -> dict[str, dict]:
    with open(DATA / "manifest.csv", encoding="utf-8") as f:
        return {r["id"]: {"id": r["id"], "duration_s": float(r["duration_s"]), "gender": r["gender"],
                          "reference": r["reference"], "file": r["file"]} for r in csv.DictReader(f)}


def create_app(pipeline: Pipeline, info: dict, log_path: Path, llm_pid: int | None = None,
               llm_options: dict | None = None) -> FastAPI:
    app = FastAPI(title="Offline Kinyarwanda voice assistant", docs_url=None, redoc_url=None)
    samples = load_samples()
    busy = threading.Lock()  # one interaction at a time: the models are shared
    current: dict[str, threading.Event] = {}

    @app.get("/api/info")
    def get_info():
        return info

    @app.get("/api/samples")
    def get_samples():
        return [{k: v for k, v in s.items() if k != "file"} for s in samples.values()]

    @app.get("/api/samples/{sample_id}/audio")
    def get_sample_audio(sample_id: str):
        if sample_id not in samples:
            raise HTTPException(404, "Unknown clip")
        return FileResponse(DATA / samples[sample_id]["file"], media_type="audio/wav")

    @app.get("/api/history")
    def get_history(limit: int = 20):
        if not log_path.is_file():
            return []
        lines = log_path.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(line) for line in reversed(lines) if line.strip()]

    @app.post("/api/cancel")
    def cancel():
        for event in current.values():
            event.set()
        return {"cancelled": bool(current)}

    @app.post("/api/run")
    async def run(request: Request, sample: str | None = None, override: str | None = None,
                  filename: str = "recording.wav"):
        reference = None
        if sample:
            if sample not in samples:
                raise HTTPException(404, "Unknown clip")
            audio_path, tmp, reference = DATA / samples[sample]["file"], None, samples[sample]["reference"]
            source = f"clip {sample}"
        else:
            body = await request.body()
            if len(body) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "File too large (maximum 20 MB)")
            # Keep the user's file name (shown in error messages) inside a private temp directory.
            source = "".join(c if c.isalnum() or c in "._- " else "_" for c in Path(filename).name)[:80] or "audio"
            tmp = Path(tempfile.mkdtemp())
            audio_path = tmp / source
            audio_path.write_bytes(body)

        events: queue.Queue = queue.Queue()
        stop = threading.Event()

        def work():
            if busy.locked():
                events.put({"stage": "queued"})
            with busy:
                current["run"] = stop
                try:
                    record = run_interaction(pipeline, audio_path, events.put, stop, source=source,
                                             override=override, reference=reference, llm_pid=llm_pid,
                                             llm_options=llm_options)
                    record["llm"] = info.get("llm", {}).get("variant")
                    log_path.parent.mkdir(exist_ok=True)
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                finally:
                    current.pop("run", None)
                    if tmp:
                        shutil.rmtree(tmp, ignore_errors=True)
                    events.put(None)

        threading.Thread(target=work, daemon=True).start()

        async def stream():
            try:
                while True:
                    try:
                        event = await asyncio.to_thread(events.get, True, 0.5)
                    except queue.Empty:
                        if await request.is_disconnected():
                            return
                        continue
                    if event is None:
                        return
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                stop.set()  # browser closed the stream (or the run ended): stop the worker

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="q4_0", help="q4_0 (optimised, default) or bf16 (baseline)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    import uvicorn

    from edgevoice.asr import NemoASR
    from edgevoice.llm import APP_CONTEXT, APP_GENERATION, LlamaServer

    # SIGTERM (kill, closing the terminal) must also run the `finally` below, or llama-server
    # would keep running with the model in memory.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print("Loading ASR...", flush=True)
    asr = NemoASR()
    print(f"Loading LLM ({args.llm})...", flush=True)
    llm = LlamaServer(args.llm, context=APP_CONTEXT, log_path=ROOT / "results/app_llm_server.log")
    info = {
        "asr": {"name": "Mbaza Conformer-CTC (Afrivoice 660 h)", "runtime": "NeMo 2.4.1, PyTorch CPU",
                "precision": "FP32", "load_s": round(asr.load_seconds, 2)},
        "llm": {"name": "Gemma 4 12B instruct", "runtime": "llama.cpp b12925, CPU", "variant": args.llm,
                "precision": args.llm.upper(), "file_gb": round(llm.model_path.stat().st_size / 1e9, 2),
                "load_s": round(llm.load_seconds, 2), "context": APP_CONTEXT, "generation": APP_GENERATION},
    }
    try:
        app = create_app(Pipeline(asr, llm), info, ROOT / "results/app_interactions.jsonl", llm_pid=llm.pid,
                         llm_options=APP_GENERATION)
        print(f"Ready: http://127.0.0.1:{args.port}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        llm.close()


if __name__ == "__main__":
    main()
