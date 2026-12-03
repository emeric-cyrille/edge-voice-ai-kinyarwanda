// Front end of the offline voice assistant. Talks only to the local API (same origin).
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const MAX_REC_S = 60;

const state = { input: null, running: false, controller: null, clips: {}, t0: 0, timer: null };

// ---------- theme ----------
function applyTheme(t) {
  if (t) document.documentElement.dataset.theme = t;
}
try { applyTheme(localStorage.getItem("theme")); } catch {}
$("#theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  const next = dark ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("theme", next); } catch {}
});

// ---------- helpers ----------
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmtS = (v) => (v == null ? "—" : v < 10 ? `${(+v).toFixed(2)} s` : `${(+v).toFixed(1)} s`);
const fmtGB = (v) => (v == null ? "—" : `${(+v).toFixed(2)} GB`);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function setStatus(text, kind = "") {
  const el = $("#status");
  el.textContent = text;
  el.className = `status ${kind}`;
}

function showError(el, msg) {
  el.textContent = msg;
  el.hidden = !msg;
}

// ---------- models ----------
async function loadInfo() {
  try {
    const info = await (await fetch("/api/info")).json();
    const card = (kind, m, sub) => `
      <div class="model"><div class="kind">${kind}</div>
        <div><div class="name">${esc(m.name)}</div><div class="sub">${esc(sub)}</div></div>
        <div class="load"><b>${fmtS(m.load_s)}</b>load time</div></div>`;
    $("#models").innerHTML =
      card("ASR", info.asr, `${info.asr.precision} · ${info.asr.runtime}`) +
      card("LLM", info.llm, `${info.llm.precision} GGUF · ${info.llm.file_gb} GB · ${info.llm.runtime}`);
  } catch {
    $("#models").innerHTML = `<p class="alert">The local server is not responding.</p>`;
  }
}

// ---------- tabs ----------
$$(".tab").forEach((tab) =>
  tab.addEventListener("click", () => {
    $$(".tab").forEach((t) => t.setAttribute("aria-selected", t === tab));
    $$(".pane").forEach((p) => (p.hidden = p.dataset.pane !== tab.dataset.tab));
  })
);

// ---------- input selection ----------
function setInput(input) {
  if (state.input?.url) URL.revokeObjectURL(state.input.url);
  state.input = input;
  showError($("#input-error"), "");
  $$(".clip").forEach((c) => c.setAttribute("aria-pressed", input?.sample === c.dataset.id));
  $("#selected").hidden = !input;
  $("#run").disabled = !input || state.running;
  if (!input) return;
  $("#sel-label").textContent = input.label;
  $("#player").src = input.url;
  const ref = $("#sel-ref");
  ref.hidden = !input.reference;
  if (input.reference) ref.innerHTML = `<b>Reference:</b> ${esc(input.reference)}`;
}
$("#clear").addEventListener("click", () => setInput(null));

// ---------- upload ----------
function useFile(file) {
  if (!file) return;
  setInput({ blob: file, name: file.name, url: URL.createObjectURL(file),
             label: `${file.name} · ${(file.size / 1024).toFixed(0)} KB` });
}
$("#file").addEventListener("change", (e) => useFile(e.target.files[0]));
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => useFile(e.dataTransfer.files[0]));

// ---------- evaluation clips ----------
async function loadClips() {
  try {
    const clips = await (await fetch("/api/samples")).json();
    $("#clips").innerHTML = clips.map((c) => {
      state.clips[c.id] = c;
      return `<li><button class="clip" type="button" data-id="${esc(c.id)}" aria-pressed="false">
        <b>${esc(c.id)}</b><span>${c.duration_s.toFixed(1)} s · ${esc(c.gender)}</span></button></li>`;
    }).join("");
    $$(".clip").forEach((b) => b.addEventListener("click", () => {
      const c = state.clips[b.dataset.id];
      setInput({ sample: c.id, url: `/api/samples/${c.id}/audio`, reference: c.reference,
                 label: `Evaluation clip ${c.id} · ${c.duration_s.toFixed(1)} s` });
    }));
  } catch {
    $("#clips").innerHTML = `<li class="note">Could not load the clips.</li>`;
  }
}

// ---------- recording ----------
const rec = { media: null, stream: null, ctx: null, chunks: [], raf: 0, start: 0, levels: [] };
const canvas = $("#level");

function drawLevels() {
  const dpr = devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent");
  const bar = 4, gap = 3, n = Math.floor(w / (bar + gap));
  const lv = rec.levels.slice(-n);
  lv.forEach((v, i) => {
    const bh = Math.max(3, v * h);
    const x = w - (lv.length - i) * (bar + gap);
    g.beginPath();
    g.roundRect(x, (h - bh) / 2, bar, bh, 2);
    g.fill();
  });
}

async function startRecording() {
  try {
    rec.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    showError($("#input-error"), `Microphone unavailable: ${e.message}. You can upload a file instead.`);
    return;
  }
  rec.ctx = new AudioContext();
  const analyser = rec.ctx.createAnalyser();
  analyser.fftSize = 1024;
  rec.ctx.createMediaStreamSource(rec.stream).connect(analyser);
  const buf = new Float32Array(analyser.fftSize);
  rec.levels = [];
  rec.chunks = [];
  rec.media = new MediaRecorder(rec.stream);
  rec.media.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
  rec.media.onstop = finishRecording;
  rec.media.start();
  rec.start = performance.now();
  $("#mic").classList.add("recording");
  $("#mic").setAttribute("aria-label", "Stop recording");
  $("#rec-hint").textContent = "Recording… tap to stop";
  const tick = () => {
    analyser.getFloatTimeDomainData(buf);
    let sum = 0;
    for (const v of buf) sum += v * v;
    rec.levels.push(Math.min(1, Math.sqrt(sum / buf.length) * 6));
    drawLevels();
    const s = (performance.now() - rec.start) / 1000;
    $("#rec-time").textContent = clock(s);
    if (s >= MAX_REC_S) return stopRecording();
    rec.raf = requestAnimationFrame(tick);
  };
  tick();
}

function stopRecording() {
  cancelAnimationFrame(rec.raf);
  if (rec.media?.state === "recording") rec.media.stop();
  rec.stream?.getTracks().forEach((t) => t.stop());
  rec.ctx?.close();
  $("#mic").classList.remove("recording");
  $("#mic").setAttribute("aria-label", "Start recording");
  $("#rec-hint").textContent = "Tap to record again";
}

async function finishRecording() {
  const blob = new Blob(rec.chunks, { type: rec.media.mimeType });
  try {
    const wav = await toWav16k(blob);
    const secs = (wav.size - 44) / 32000;
    setInput({ blob: wav, name: "recording.wav", url: URL.createObjectURL(wav),
               label: `Microphone recording · ${secs.toFixed(1)} s` });
  } catch {
    // Could not decode in the browser: send the original container, the server decodes it.
    const ext = blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm";
    setInput({ blob, name: `recording.${ext}`, url: URL.createObjectURL(blob), label: "Microphone recording" });
  }
}

$("#mic").addEventListener("click", () =>
  $("#mic").classList.contains("recording") ? stopRecording() : startRecording()
);

// Decode the browser recording and resample to 16 kHz mono 16-bit WAV, the model's input format.
async function toWav16k(blob) {
  const ctx = new AudioContext();
  const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
  ctx.close();
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * 16000)), 16000);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  const pcm = (await off.startRendering()).getChannelData(0);
  const view = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const str = (o, s) => [...s].forEach((c, i) => view.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); view.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true); view.setUint32(28, 32000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  str(36, "data"); view.setUint32(40, pcm.length * 2, true);
  pcm.forEach((v, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 0x7fff, true));
  return new Blob([view], { type: "audio/wav" });
}

// ---------- run ----------
function step(name, cls, time) {
  const li = $(`.steps [data-step="${name}"]`);
  li.className = cls || "";
  if (time !== undefined) li.querySelector(".t").textContent = time == null ? "" : fmtS(time);
}

function resetResult() {
  ["check", "asr", "llm"].forEach((s) => step(s, "", null));
  showError($("#error"), "");
  const t = $("#transcript");
  t.textContent = "The recognised words will appear here.";
  t.className = "text empty";
  const a = $("#answer");
  a.textContent = "The model's answer will stream here.";
  a.className = "text empty";
  $("#replaced").hidden = $("#diff").hidden = $("#wer-badge").hidden = $("#tok-badge").hidden = true;
  $$("#metrics dd").forEach((d) => (d.textContent = "—"));
}

function setRunning(on) {
  state.running = on;
  $("#run").disabled = on || !state.input;
  $("#run").hidden = on;
  $("#cancel").hidden = !on;
  $("#mic").disabled = on;
  clearInterval(state.timer);
  if (on) {
    state.t0 = performance.now();
    $("#status").dataset.elapsed = "0.0";
    state.timer = setInterval(() => {
      const el = $("#status");
      el.dataset.elapsed = ((performance.now() - state.t0) / 1000).toFixed(1);
      el.textContent = `${el.dataset.label} · ${el.dataset.elapsed} s`;
    }, 100);
  }
}

function busy(label) {
  const el = $("#status");
  el.dataset.label = label;
  setStatus(`${label} · ${el.dataset.elapsed || "0.0"} s`, "busy");
}

function renderDiff(ops) {
  return ops.map(([op, r, h]) =>
    op === "ok" ? esc(r)
    : op === "sub" ? `<span class="sub"><del>${esc(r)}</del><ins>${esc(h)}</ins></span>`
    : op === "del" ? `<del>${esc(r)}</del>`
    : `<ins>${esc(h)}</ins>`
  ).join(" ");
}

let current = null;
function handle(ev) {
  switch (ev.stage) {
    case "queued":
      busy("Waiting for the previous request");
      break;
    case "check":
      current = "check"; step("check", "active"); busy("Checking audio");
      break;
    case "asr":
      step("check", "done"); current = "asr"; step("asr", "active");
      busy(`Transcribing ${ev.audio_s.toFixed(1)} s of audio`);
      break;
    case "transcript": {
      step("asr", "done", ev.asr_s);
      const t = $("#transcript");
      t.textContent = ev.asr_text;
      t.className = "text";
      if (ev.replaced_by) {
        $("#replaced").innerHTML = `<b>Demo:</b> the LLM receives <q>${esc(ev.replaced_by)}</q> instead of the ASR output.`;
        $("#replaced").hidden = false;
      }
      if (ev.alignment) {
        $("#diff-text").innerHTML = renderDiff(ev.alignment);
        $("#diff").hidden = false;
        const b = $("#wer-badge");
        b.textContent = `${ev.clip_errors} errors / ${ev.ref_words} words · WER ${(100 * ev.clip_errors / ev.ref_words).toFixed(1)} %`;
        b.className = `badge ${ev.clip_errors ? "warn" : ""}`;
        b.hidden = false;
      }
      break;
    }
    case "llm":
      current = "llm"; step("llm", "active"); busy("Generating the answer");
      $("#answer").className = "text streaming";
      $("#answer").textContent = "";
      break;
    case "token":
      $("#answer").textContent = ev.answer;
      break;
    case "done":
      finish(ev);
      break;
  }
}

function finish(rec) {
  setRunning(false);
  $("#answer").classList.remove("streaming");
  if (rec.check_s != null) step("check", "done", rec.check_s);
  if (rec.llm_s != null) step("llm", "done", rec.llm_s);
  if (rec.status === "done") {
    setStatus(`Done in ${fmtS(rec.total_s)}`);
    const b = $("#tok-badge");
    b.textContent = `${rec.generated_tokens} tokens${rec.stop_reason === "limit" ? " · hit the 128-token limit" : ""}`;
    b.hidden = false;
  } else if (rec.status === "cancelled") {
    if (current) step(current, "error");
    setStatus("Cancelled · you can run a new request", "bad");
  } else {
    if (current) step(current, "error");
    setStatus("Failed", "bad");
    showError($("#error"), rec.error);
  }
  if ($("#answer").textContent === "") {
    $("#answer").textContent = "No answer.";
    $("#answer").className = "text empty";
  }
  $$("#metrics dd").forEach((d) => {
    const v = rec[d.dataset.m];
    d.textContent = d.dataset.m.endsWith("_gb") ? fmtGB(v) : d.dataset.m === "tokens_per_s" ? (v == null ? "—" : `${v} tok/s`) : fmtS(v);
  });
  loadHistory();
}

async function run() {
  if (!state.input || state.running) return;
  resetResult();
  current = null;
  setRunning(true);
  busy("Sending");
  const q = new URLSearchParams();
  if (state.input.sample) q.set("sample", state.input.sample);
  else q.set("filename", state.input.name);
  if ($("#perturb").checked && $("#perturb-text").value.trim()) q.set("override", $("#perturb-text").value.trim());

  state.controller = new AbortController();
  let gotDone = false;
  try {
    const res = await fetch(`/api/run?${q}`, {
      method: "POST", body: state.input.sample ? null : state.input.blob, signal: state.controller.signal,
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.stage === "done") gotDone = true;
        handle(ev);
      }
    }
  } catch (e) {
    if (!gotDone) finish({ status: e.name === "AbortError" ? "cancelled" : "error", error: `Request failed: ${e.message}` });
    return;
  }
  if (!gotDone) finish({ status: "error", error: "The server closed the connection before the end." });
}

async function cancel() {
  setStatus("Cancelling…", "bad");
  try { await fetch("/api/cancel", { method: "POST" }); } catch {}
  // The server answers with a final "cancelled" event; abort only if it does not come.
  setTimeout(() => state.running && state.controller?.abort(), 4000);
}

$("#run").addEventListener("click", run);
$("#cancel").addEventListener("click", cancel);

// ---------- history ----------
async function loadHistory() {
  try {
    const rows = await (await fetch("/api/history?limit=15")).json();
    if (!rows.length) return;
    $("#history").innerHTML = rows.map((r) => `<tr>
      <td>${esc(r.time.slice(11))}</td>
      <td>${esc(r.source || "")}${r.perturbed_transcript ? '<span class="tag demo">demo</span>' : ""}</td>
      <td><span class="tag ${esc(r.status)}" title="${esc(r.error || "")}">${esc(r.status)}</span></td>
      <td class="r">${fmtS(r.audio_s)}</td><td class="r">${fmtS(r.asr_s)}</td><td class="r">${fmtS(r.llm_s)}</td>
      <td class="r"><b>${fmtS(r.total_s)}</b></td><td class="r">${r.tokens_per_s ?? "—"}</td>
      <td class="r">${fmtGB(r.peak_rss_app_gb)} / ${fmtGB(r.peak_rss_llm_server_gb)}</td></tr>`).join("");
  } catch {}
}

loadInfo();
loadClips();
loadHistory();
drawLevels();
