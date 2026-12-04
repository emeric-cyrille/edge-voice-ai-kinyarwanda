"""Local LLM: a llama.cpp `llama-server` child process on 127.0.0.1, used by the benchmark and the app.

The prompt is built here rather than by the server's chat template so that every run sends the
exact same tokens. It is the output of Gemma 4's official chat_template.jinja for one user turn,
no system prompt, `add_generation_prompt=True` and `enable_thinking=False` (the empty thought
channel tells the model to answer directly). The server adds <bos> itself.
"""
from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LLAMA_SERVER = ROOT / "tools/llama.cpp/llama-b12925/llama-server"
MODELS = {
    "bf16": ROOT / "models/llm-gguf/gemma-4-12b-it-bf16.gguf",
    "q4_0": ROOT / "models/llm-gguf/gemma-4-12b-it-q4_0.gguf",
}
# Fixed generation settings, identical for every model and every run.
GENERATION = {"n_predict": 128, "temperature": 0.0, "seed": 42, "cache_prompt": False}
CONTEXT, THREADS = 1024, 8

# App settings: the model used as intended, not the frozen benchmark settings. Sampling values are
# Google's defaults from the model's generation_config.json. No length limit (-1): the answer ends
# at the model's end-of-turn token, or at the latest when the context window is full.
APP_GENERATION = {"n_predict": -1, "temperature": 1.0, "top_k": 64, "top_p": 0.95, "cache_prompt": False}
APP_CONTEXT = 8192


def build_prompt(user_text: str) -> str:
    return f"<|turn>user\n{user_text.strip()}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


class LLMError(RuntimeError):
    """Failure of the local LLM server; the message is shown to the user."""


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    generated_tokens: int
    prompt_ms: float
    generation_ms: float
    stop_reason: str
    wall_s: float

    @property
    def tokens_per_s(self) -> float:
        return 1000 * self.generated_tokens / self.generation_ms if self.generation_ms else 0.0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    def __init__(self, model: str | Path, threads: int = THREADS, context: int = CONTEXT,
                 log_path: Path | None = None, timeout_s: float = 900):
        self.model_path = Path(MODELS.get(str(model), model))
        if not self.model_path.is_file():
            raise LLMError(f"Model file not found: {self.model_path}")
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        cmd = [str(LLAMA_SERVER), "-m", str(self.model_path), "--host", "127.0.0.1",
               "--port", str(self.port), "-t", str(threads), "-c", str(context), "-np", "1",
               "--no-webui"]
        self._log = open(log_path, "w") if log_path else subprocess.DEVNULL
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT)
        self._wait_ready(timeout_s)
        # From process start to /health == ok: mmap of the weights + graph setup.
        self.load_seconds = time.perf_counter() - t0

    @property
    def pid(self) -> int:
        return self.proc.pid

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise LLMError(f"llama-server exited during load (code {self.proc.returncode})")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(0.25)
        self.close()
        raise LLMError(f"llama-server not ready after {timeout_s:.0f} s")

    def complete(self, user_text: str, timeout_s: float = 1800, **overrides) -> Completion:
        body = {"prompt": build_prompt(user_text), **GENERATION, **overrides}
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                out = json.load(r)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise LLMError(f"The language model did not answer: {e}") from e
        wall = time.perf_counter() - t0
        t = out.get("timings", {})
        return Completion(
            text=out.get("content", "").strip(),
            prompt_tokens=int(t.get("prompt_n", out.get("tokens_evaluated", 0))),
            generated_tokens=int(t.get("predicted_n", out.get("tokens_predicted", 0))),
            prompt_ms=float(t.get("prompt_ms", 0.0)),
            generation_ms=float(t.get("predicted_ms", 0.0)),
            stop_reason=str(out.get("stop_type", "eos" if out.get("stopped_eos") else "limit")),
            wall_s=wall,
        )

    def stream(self, user_text: str, timeout_s: float = 1800, **overrides):
        """Yield the answer text as it grows, then return a Completion (StopIteration.value).
        Closing the generator closes the HTTP connection, and llama-server stops generating:
        this is how the app cancels a request."""
        body = {"prompt": build_prompt(user_text), **GENERATION, **overrides, "stream": True}
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        text, last = "", {}
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                for raw in r:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    last = json.loads(line[6:])
                    text += last.get("content", "")
                    yield text
                    if last.get("stop"):
                        break
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise LLMError(f"The language model did not answer: {e}") from e
        t = last.get("timings", {})
        return Completion(text=text.strip(), prompt_tokens=int(t.get("prompt_n", 0)),
                          generated_tokens=int(t.get("predicted_n", 0)),
                          prompt_ms=float(t.get("prompt_ms", 0.0)),
                          generation_ms=float(t.get("predicted_ms", 0.0)),
                          stop_reason=str(last.get("stop_type", "")), wall_s=time.perf_counter() - t0)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._log is not subprocess.DEVNULL:
            self._log.close()

    def __enter__(self) -> "LlamaServer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
