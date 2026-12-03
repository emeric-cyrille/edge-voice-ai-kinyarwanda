"""Web API with fake models: info, clips, streamed run, errors, history."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from edgevoice.audio import SAMPLE_RATE  # noqa: E402
from edgevoice.pipeline import Pipeline  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app  # noqa: E402
from test_interaction import FakeASR, FakeStreamLLM  # noqa: E402


@pytest.fixture
def client(tmp_path):
    app = create_app(Pipeline(FakeASR(), FakeStreamLLM()), {"llm": {"variant": "fake"}}, tmp_path / "log.jsonl")
    return TestClient(app)


def wav_bytes(signal):
    buf = io.BytesIO()
    sf.write(buf, signal.astype(np.float32), SAMPLE_RATE, format="WAV")
    return buf.getvalue()


def events(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_page_info_and_clips(client):
    assert "Ijwi" in client.get("/").text
    assert client.get("/api/info").json()["llm"]["variant"] == "fake"
    clips = client.get("/api/samples").json()
    assert len(clips) == 10 and all("reference" in c for c in clips)
    assert client.get("/api/samples/rw_01/audio").headers["content-type"] == "audio/wav"
    assert client.get("/api/samples/../app.py/audio").status_code == 404


def test_uploaded_audio_runs_and_is_logged(client):
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    r = client.post("/api/run?filename=a.wav", content=wav_bytes(0.1 * np.sin(2 * np.pi * 220 * t)))
    ev = events(r)
    assert ev[-1]["stage"] == "done" and ev[-1]["status"] == "done" and ev[-1]["answer"] == "Ni Kigali."
    hist = client.get("/api/history").json()
    assert hist[0]["status"] == "done" and hist[0]["llm"] == "fake"


def test_silence_and_invalid_file_are_reported(client):
    ev = events(client.post("/api/run?filename=s.wav", content=wav_bytes(np.zeros(2 * SAMPLE_RATE))))
    assert ev[-1]["status"] == "error" and "silent" in ev[-1]["error"]
    ev = events(client.post("/api/run?filename=x.mp3", content=b"not audio" * 100))
    assert ev[-1]["status"] == "error" and "Cannot read 'x.mp3'" in ev[-1]["error"]
    assert [h["status"] for h in client.get("/api/history").json()] == ["error", "error"]


def test_clip_run_includes_reference_alignment(client):
    ev = events(client.post("/api/run?sample=rw_01"))
    tr = next(e for e in ev if e["stage"] == "transcript")
    assert tr["reference"] and tr["alignment"] and tr["clip_errors"] > 0
    assert client.post("/api/run?sample=nope").status_code == 404
