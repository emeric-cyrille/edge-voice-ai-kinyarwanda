"""Offline Kinyarwanda voice assistant: speech -> local ASR -> local LLM -> text answer.

Run:  .venv/bin/python app.py [--llm q4_0|bf16]   then open http://127.0.0.1:7860
Everything runs on this machine: Gradio on 127.0.0.1 (no share link, analytics off), NeMo ASR
in this process, llama.cpp `llama-server` as a child process on 127.0.0.1. Both models stay
loaded for the whole session. Each interaction is appended to results/app_interactions.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402

from edgevoice.asr import NemoASR  # noqa: E402
from edgevoice.audio import AudioError  # noqa: E402
from edgevoice.llm import LlamaServer, LLMError  # noqa: E402
from edgevoice.memory import PeakRSS  # noqa: E402
from edgevoice.pipeline import LLM_INSTRUCTION, Pipeline  # noqa: E402

LOG = ROOT / "results/app_interactions.jsonl"
GB = 1024 ** 3


def build(pipeline: Pipeline, llm_name: str, startup: dict) -> gr.Blocks:
    def process(audio_path, perturb, perturb_text):
        record = {"time": datetime.now().isoformat(timespec="seconds"), "llm": llm_name,
                  "audio": Path(audio_path).name if audio_path else None}
        t0 = time.perf_counter()
        mem_app, mem_llm = PeakRSS(), PeakRSS(pid=pipeline.llm.pid)
        mem_app.__enter__(), mem_llm.__enter__()
        transcript = answer = ""
        try:
            if not audio_path:
                raise AudioError("Record or upload an audio file first.")
            yield "Checking audio...", "", "", {}
            wav, audio_s = pipeline.prepare(audio_path)
            record["audio_s"] = round(audio_s, 2)

            yield f"Transcribing {audio_s:.1f} s of audio...", "", "", {}
            t1 = time.perf_counter()
            asr_text = pipeline.transcribe(wav)
            record["asr_s"] = round(time.perf_counter() - t1, 3)
            record["asr_transcript"] = asr_text
            transcript = asr_text
            if perturb and perturb_text.strip():
                transcript = perturb_text.strip()
                record["perturbed_transcript"] = transcript
                shown = f"[ASR output] {asr_text}\n[DEMO: transcript replaced by] {transcript}"
            else:
                shown = asr_text

            yield "Generating the answer...", shown, "", {}
            t2 = time.perf_counter()
            gen = pipeline.llm.stream(f"{transcript}\n\n{LLM_INSTRUCTION}")
            try:
                while True:
                    answer = next(gen)
                    yield "Generating the answer...", shown, answer, {}
            except StopIteration as stop:
                completion = stop.value
            record.update(llm_s=round(time.perf_counter() - t2, 3), answer=completion.text,
                          generated_tokens=completion.generated_tokens,
                          tokens_per_s=round(completion.tokens_per_s, 2))
            status = "Done."
        except (AudioError, LLMError) as e:
            record["error"] = str(e)
            status, shown = f"Error: {e}", transcript
        finally:
            mem_app.__exit__(), mem_llm.__exit__()
        record["total_s"] = round(time.perf_counter() - t0, 3)
        record["peak_rss_app_gb"] = round(mem_app.peak / GB, 2)
        record["peak_rss_llm_server_gb"] = round(mem_llm.peak / GB, 2)
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        metrics = {k: v for k, v in record.items() if k.endswith(("_s", "_gb", "tokens", "per_s"))}
        yield status, shown, record.get("answer", ""), metrics

    def cancelled():
        return "Cancelled. You can submit a new request."

    with gr.Blocks(title="Kinyarwanda voice assistant (offline)",
                   theme=gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"])) as demo:
        gr.Markdown(f"### Offline Kinyarwanda voice assistant\nASR: Mbaza Conformer-CTC (NeMo, FP32) · "
                    f"LLM: Gemma 4 12B **{llm_name}** (llama.cpp) · models loaded at startup: "
                    f"ASR {startup['asr_load_s']:.1f} s, LLM {startup['llm_load_s']:.1f} s")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speech (Kinyarwanda)")
                with gr.Accordion("Error-propagation demo (replaces the ASR output; not a measured result)", open=False):
                    perturb = gr.Checkbox(label="Replace the transcript before the LLM")
                    perturb_text = gr.Textbox(label="Transcript sent to the LLM instead")
                with gr.Row():
                    run_btn = gr.Button("Run", variant="primary")
                    cancel_btn = gr.Button("Cancel", variant="stop")
            with gr.Column():
                status = gr.Textbox(label="Status", interactive=False)
                transcript = gr.Textbox(label="Transcript", interactive=False, lines=3)
                answer = gr.Textbox(label="Answer", interactive=False, lines=8)
                metrics = gr.JSON(label="This interaction (time, peak memory)")
        event = run_btn.click(process, [audio, perturb, perturb_text], [status, transcript, answer, metrics])
        cancel_btn.click(cancelled, None, status, cancels=[event])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="q4_0", help="q4_0 (optimised, default) or bf16 (baseline)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    print("Loading ASR...", flush=True)
    asr = NemoASR()
    print(f"Loading LLM ({args.llm})...", flush=True)
    llm = LlamaServer(args.llm, log_path=ROOT / "results/app_llm_server.log")
    startup = {"asr_load_s": asr.load_seconds, "llm_load_s": llm.load_seconds}
    try:
        demo = build(Pipeline(asr, llm), args.llm, startup)
        demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=args.port,
                                                       share=False, inbrowser=False)
    finally:
        llm.close()


if __name__ == "__main__":
    main()
