// Front end of the offline voice assistant. Talks only to the local API (same origin).
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const MAX_REC_S = 60;

const state = { input: null, running: false, controller: null, clips: {}, t0: 0, timer: null, stage: null };

// ---------- formatting ----------
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmtS = (v) => (v == null ? "—" : v < 10 ? `${(+v).toFixed(2)} s` : `${(+v).toFixed(1)} s`);
const fmtGB = (v) => (v == null ? "—" : `${(+v).toFixed(1)} GB`);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const FORMAT = {
  audio_s: fmtS, check_s: fmtS, asr_s: fmtS, llm_s: fmtS,
  generated_tokens: (v) => (v == null ? "—" : String(v)),
  tokens_per_s: (v) => (v == null ? "—" : `${v} tokens/s`),
  peak_rss_app_gb: fmtGB, peak_rss_llm_server_gb: fmtGB,
};

// ---------- theme ----------
try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch {}
$("#theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
});

// ---------- info tooltips (hover, focus, tap) ----------
const tip = $("#tip");
function showTip(el) {
  tip.textContent = el.dataset.tip;
  tip.hidden = false;
  const r = el.getBoundingClientRect();
  const w = tip.offsetWidth, h = tip.offsetHeight;
  const left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), innerWidth - w - 8);
  const top = r.top - h - 8 > 8 ? r.top - h - 8 : r.bottom + 8;
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}
function hideTip() { tip.hidden = true; $$(".info.open").forEach((b) => b.classList.remove("open")); }
$$(".info").forEach((b) => {
  b.setAttribute("aria-label", b.dataset.tip);
  b.addEventListener("mouseenter", () => showTip(b));
  b.addEventListener("mouseleave", hideTip);
  b.addEventListener("focus", () => showTip(b));
  b.addEventListener("blur", hideTip);
  b.addEventListener("click", (e) => {
    e.preventDefault();
    const open = b.classList.toggle("open");
    open ? showTip(b) : hideTip();
  });
});
addEventListener("scroll", hideTip, { passive: true });

// ---------- status ----------
function setStatus(text, kind = "idle") {
  $("#status").className = `pill pill-${kind}`;
  $("#status-text").textContent = text;
}
function busy(label) {
  state.stage = label;
  setStatus(`${label} · ${((performance.now() - state.t0) / 1000).toFixed(0)} s`, "busy");
}
function showError(el, msg) { el.textContent = msg || ""; el.hidden = !msg; }

// ---------- models (in "More details") ----------
async function loadInfo() {
  try {
    const info = await (await fetch("/api/info")).json();
    $("#models").innerHTML = `<tbody>
      <tr><th>Speech recognition</th><td>${esc(info.asr.name)}, ${esc(info.asr.precision)}</td></tr>
      <tr><th>Language model</th><td>${esc(info.llm.name)}, ${esc(info.llm.precision)}, ${info.llm.file_gb} GB</td></tr>
      <tr><th>Load time at startup</th><td>${fmtS(info.asr.load_s)} + ${fmtS(info.llm.load_s)}</td></tr></tbody>`;
  } catch {
    showError($("#error"), "The local server is not responding. Start it with: .venv/bin/python app.py");
  }
}

// ---------- source tabs ----------
$$(".seg").forEach((tab) =>
  tab.addEventListener("click", () => {
    $$(".seg").forEach((t) => t.setAttribute("aria-selected", t === tab));
    $$(".pane").forEach((p) => (p.hidden = p.dataset.pane !== tab.dataset.tab));
  })
);

// ---------- selected input ----------
function setInput(input) {
  if (state.input?.objectUrl) URL.revokeObjectURL(state.input.url);
  state.input = input;
  showError($("#input-error"), "");
  $("#selected").hidden = !input;
  $("#run").disabled = !input || state.running;
  if (!input?.sample) $("#clip").value = "";
  if (!input) { $("#player").removeAttribute("src"); return; }
  $("#sel-label").textContent = input.label;
  $("#player").src = input.url;
}
$("#clear").addEventListener("click", () => setInput(null));

// ---------- upload ----------
function useFile(file) {
  if (!file) return;
  setInput({ blob: file, name: file.name, url: URL.createObjectURL(file), objectUrl: true,
             label: `${file.name} · ${Math.max(1, Math.round(file.size / 1024))} KB` });
}
$("#file").addEventListener("change", (e) => { useFile(e.target.files[0]); e.target.value = ""; });
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => useFile(e.dataTransfer.files[0]));

// ---------- evaluation clips ----------
async function loadClips() {
  try {
    const clips = await (await fetch("/api/samples")).json();
    for (const c of clips) {
      state.clips[c.id] = c;
      $("#clip").insertAdjacentHTML("beforeend", `<option value="${esc(c.id)}">${esc(c.id)} · ${c.duration_s.toFixed(1)} s</option>`);
    }
  } catch {}
}
$("#clip").addEventListener("change", (e) => {
  const c = state.clips[e.target.value];
  if (!c) return setInput(null);
  setInput({ sample: c.id, url: `/api/samples/${c.id}/audio`, label: `Clip ${c.id} · ${c.duration_s.toFixed(1)} s` });
});

// ---------- recording ----------
const rec = { media: null, stream: null, ctx: null, chunks: [], raf: 0, start: 0 };

async function startRecording() {
  try {
    rec.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    showError($("#input-error"), `The microphone is not available (${e.message}). You can upload a file instead.`);
    return;
  }
  rec.ctx = new AudioContext();
  const analyser = rec.ctx.createAnalyser();
  analyser.fftSize = 1024;
  rec.ctx.createMediaStreamSource(rec.stream).connect(analyser);
  const buf = new Float32Array(analyser.fftSize);
  rec.chunks = [];
  rec.media = new MediaRecorder(rec.stream);
  rec.media.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
  rec.media.onstop = finishRecording;
  rec.media.start();
  rec.start = performance.now();
  $(".recorder").classList.add("recording");
  $("#rec").setAttribute("aria-label", "Stop recording");
  const tick = () => {
    analyser.getFloatTimeDomainData(buf);
    let sum = 0;
    for (const v of buf) sum += v * v;
    $("#meter").style.width = `${Math.min(100, Math.sqrt(sum / buf.length) * 600)}%`;
    const s = (performance.now() - rec.start) / 1000;
    $("#rec-time").textContent = `Recording · ${clock(s)}`;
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
  $(".recorder").classList.remove("recording");
  $("#rec").setAttribute("aria-label", "Start recording");
  $("#rec-time").textContent = "Tap to record again";
  $("#meter").style.width = "0";
}

async function finishRecording() {
  const blob = new Blob(rec.chunks, { type: rec.media.mimeType });
  try {
    const wav = await toWav16k(blob);
    const secs = (wav.size - 44) / 32000;
    setInput({ blob: wav, name: "recording.wav", url: URL.createObjectURL(wav), objectUrl: true,
               label: `Recording · ${secs.toFixed(1)} s` });
  } catch {
    // The browser could not decode its own recording: send the original file, the server decodes it.
    const ext = blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm";
    setInput({ blob, name: `recording.${ext}`, url: URL.createObjectURL(blob), objectUrl: true, label: "Recording" });
  }
}

$("#rec").addEventListener("click", () =>
  $(".recorder").classList.contains("recording") ? stopRecording() : startRecording()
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
function setOutput(el, text, cls = "") {
  el.textContent = text;
  el.className = `output ${cls}`;
}

function resetResult() {
  showError($("#error"), "");
  setOutput($("#transcript"), "…", "empty");
  setOutput($("#answer"), "—", "empty");
  $("#replaced").hidden = $("#limit-note").hidden = $("#compare").hidden = true;
  $("#compare").open = false;
  $("#fig-total").textContent = $("#fig-mem").textContent = "—";
  $$("#details [data-m]").forEach((td) => (td.textContent = "—"));
}

function setRunning(on) {
  state.running = on;
  $("#run").hidden = on;
  $("#run").disabled = on || !state.input;
  $("#cancel").hidden = !on;
  $("#cancel").disabled = false;
  $("#rec").disabled = on;
  clearInterval(state.timer);
  if (on) {
    state.t0 = performance.now();
    state.timer = setInterval(() => state.stage && busy(state.stage), 500);
  }
}

function renderDiff(ops) {
  return ops.map(([op, r, h]) =>
    op === "ok" ? esc(r)
    : op === "sub" ? `<span class="sub"><del>${esc(r)}</del><ins>${esc(h)}</ins></span>`
    : op === "del" ? `<del>${esc(r)}</del>`
    : `<ins>${esc(h)}</ins>`
  ).join(" ");
}

function handle(ev) {
  switch (ev.stage) {
    case "queued": busy("Waiting for the previous request"); break;
    case "check": busy("Checking audio"); break;
    case "asr": busy("Transcribing"); break;
    case "transcript":
      setOutput($("#transcript"), ev.asr_text);
      if (ev.replaced_by) {
        $("#replaced").textContent = `Demo: the language model received “${ev.replaced_by}” instead.`;
        $("#replaced").hidden = false;
      }
      if (ev.alignment) {
        $("#diff").innerHTML = renderDiff(ev.alignment);
        $("#compare-summary").textContent =
          `Comparison with the reference · ${ev.clip_errors} errors in ${ev.ref_words} words`;
        $("#compare").hidden = false;
      }
      break;
    case "llm":
      busy("Writing the answer");
      setOutput($("#answer"), "", "streaming");
      break;
    case "token": $("#answer").textContent = ev.answer; break;
    case "done": finish(ev); break;
  }
}

function finish(r) {
  setRunning(false);
  state.stage = null;
  $("#answer").classList.remove("streaming");
  if (r.status === "done") {
    setStatus("Done", "done");
    $("#limit-note").hidden = r.stop_reason !== "limit";
  } else if (r.status === "cancelled") {
    setStatus("Cancelled", "warn");
  } else {
    setStatus("Failed", "error");
    showError($("#error"), r.error);
  }
  if ($("#transcript").textContent === "…") setOutput($("#transcript"), "—", "empty");
  if (!$("#answer").textContent) setOutput($("#answer"), "—", "empty");
  $("#fig-total").textContent = fmtS(r.total_s);
  const mem = (r.peak_rss_app_gb ?? 0) + (r.peak_rss_llm_server_gb ?? 0);
  $("#fig-mem").textContent = mem ? fmtGB(mem) : "—";
  $$("#details [data-m]").forEach((td) => (td.textContent = FORMAT[td.dataset.m](r[td.dataset.m])));
  loadHistory();
}

async function run() {
  if (!state.input || state.running) return;
  resetResult();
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
    if (!gotDone) finish({ status: e.name === "AbortError" ? "cancelled" : "error", error: `The request failed: ${e.message}` });
    return;
  }
  if (!gotDone) finish({ status: "error", error: "The server closed the connection before the end." });
}

async function cancel() {
  $("#cancel").disabled = true;
  state.stage = "Cancelling";
  try { await fetch("/api/cancel", { method: "POST" }); } catch {}
  // The server sends a final "cancelled" event; abort only if it does not arrive.
  setTimeout(() => state.running && state.controller?.abort(), 4000);
}

$("#run").addEventListener("click", run);
$("#cancel").addEventListener("click", cancel);

// ---------- session log ----------
const STATUS = { done: ["Done", "done"], error: ["Failed", "error"], cancelled: ["Cancelled", "warn"] };
async function loadHistory() {
  try {
    const rows = await (await fetch("/api/history?limit=15")).json();
    if (!rows.length) return;
    $("#history").innerHTML = rows.map((r) => {
      const [label, kind] = STATUS[r.status] || [r.status, "idle"];
      const mem = (r.peak_rss_app_gb ?? 0) + (r.peak_rss_llm_server_gb ?? 0);
      return `<tr>
        <td>${esc(r.time.slice(11, 16))}</td>
        <td>${esc(r.source || "")}${r.perturbed_transcript ? " (demo)" : ""}</td>
        <td><span class="pill pill-${kind}" title="${esc(r.error || "")}"><span class="dot"></span>${label}</span></td>
        <td class="num">${fmtS(r.total_s)}</td><td class="num">${fmtS(r.asr_s)}</td><td class="num">${fmtS(r.llm_s)}</td>
        <td class="num">${mem ? fmtGB(mem) : "—"}</td></tr>`;
    }).join("");
  } catch {}
}

loadInfo();
loadClips();
loadHistory();
