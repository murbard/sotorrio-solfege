"""Lightweight Sotorrio Audio Review & 100-Piece Catalog Web App.

Binds to the machine's Tailscale IP, serves:
  - Tab 1: Curated Audio Review Queue (from review_queue.json) with Submit
           buttons that collapse & grey out reviewed items (editable anytime).
  - Tab 2: Proposed 100-Piece Catalog (from collection_100/catalog_100.json)
           with genre/source filters and per-piece Keep/Veto + swap notes.
"""

import json
import mimetypes
import os
import re
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FEEDBACK_FILE = os.path.join(BASE_DIR, "review_feedback.json")
QUEUE_FILE = os.path.join(BASE_DIR, "review_queue.json")
CATALOG_FILE = os.path.join(BASE_DIR, "collection_100", "catalog_100.json")
CATALOG_FB_FILE = os.path.join(BASE_DIR, "collection_100", "catalog_feedback.json")
QA_FILE = os.path.join(BASE_DIR, "collection_100", "qa_report.json")


def load_catalog_with_status():
    items = load_json(CATALOG_FILE, [])
    qa = load_json(QA_FILE, {})
    enriched = []
    for c in items:
        slug = c["slug"]
        rel = f"collection_100/tracks/{slug}.flac"
        full = os.path.join(BASE_DIR, rel)
        entry = dict(c)
        if os.path.isfile(full):
            entry["rendered"] = True
            entry["audio_url"] = "/audio/" + urllib.parse.quote(rel)
            entry["qa"] = qa.get(slug)
        else:
            entry["rendered"] = False
        enriched.append(entry)
    return enriched


def load_json(path, default):
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default


def save_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_queue():
    entries = load_json(QUEUE_FILE, [])
    tracks = []
    for entry in entries:
        rel_path = entry["id"]
        full_path = os.path.abspath(os.path.join(BASE_DIR, rel_path))
        if not full_path.startswith(BASE_DIR + os.sep) or not os.path.isfile(full_path):
            continue
        size_mb = os.path.getsize(full_path) / (1024 * 1024)
        tracks.append({
            "id": rel_path,
            "name": os.path.basename(rel_path),
            "title": entry.get("title") or os.path.basename(rel_path),
            "subtitle": entry.get("subtitle", ""),
            "url": "/audio/" + urllib.parse.quote(rel_path),
            "size_mb": round(size_mb, 1),
        })
    return tracks


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sotorrio Solfège — Review & Catalog</title>
<style>
  :root {
    --bg: #0f1117; --card: #181b24; --border: #2a2f3e;
    --accent: #7c9cff; --accent-strong: #4f74ff;
    --text: #e6e9f2; --muted: #8b93a8; --ok: #4ade80; --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header {
    position: sticky; top: 0; z-index: 10;
    background: rgba(15,17,23,0.94); backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border); padding: 12px 24px;
    display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
  }
  h1 { margin: 0; font-size: 1.12rem; font-weight: 600; }
  .tabs { display: flex; gap: 8px; }
  .tab {
    background: #1a1e2a; border: 1px solid var(--border); color: var(--muted);
    border-radius: 8px; padding: 6px 14px; cursor: pointer; font-size: 0.88rem; font-weight: 500;
  }
  .tab.active { background: #2c3a67; border-color: var(--accent); color: #fff; font-weight: 600; }
  .counts { font-size: 0.82rem; color: var(--muted); }
  .status { font-size: 0.84rem; color: var(--ok); opacity: 0; transition: opacity 0.25s; }
  .status.show { opacity: 1; }
  main { max-width: 980px; margin: 22px auto; padding: 0 20px 64px; }
  .hidden { display: none !important; }
  h2 {
    font-size: 0.92rem; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--accent); margin: 22px 0 12px;
  }
  h2.muted-heading { color: var(--muted); margin-top: 34px; }
  .empty {
    background: var(--card); border: 1px dashed var(--border); border-radius: 12px;
    padding: 24px; text-align: center; color: var(--muted); font-size: 0.94rem;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px; margin-bottom: 16px;
    transition: opacity 0.2s, border-color 0.2s;
  }
  .card.submitted-collapsed { opacity: 0.52; background: #13161e; padding: 12px 16px; cursor: pointer; }
  .card.submitted-collapsed:hover { opacity: 0.84; border-color: #3d455c; }
  .card.submitted-expanded { border-color: #3b4b8a; }
  .collapsed-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  .collapsed-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .check { color: var(--ok); font-weight: 700; flex-shrink: 0; }
  .collapsed-title { font-weight: 500; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .collapsed-summary { font-size: 0.82rem; color: var(--muted); flex-shrink: 0; }
  .card-top { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 4px; flex-wrap: wrap; }
  .track-title { font-weight: 600; font-size: 1.02rem; }
  .track-sub { font-size: 0.86rem; color: var(--muted); margin-bottom: 12px; }
  .meta { font-size: 0.78rem; color: var(--muted); }
  audio { width: 100%; height: 40px; margin-bottom: 14px; }
  .controls { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; margin-bottom: 12px; }
  .stars { display: inline-flex; gap: 4px; margin-right: 8px; }
  .star { cursor: pointer; background: #222736; border: 1px solid var(--border); color: var(--muted); border-radius: 6px; padding: 4px 9px; font-size: 0.85rem; }
  .star.active { background: #3b4b8a; border-color: var(--accent); color: #fff; font-weight: 600; }
  .tag { cursor: pointer; background: #141822; border: 1px solid var(--border); color: var(--muted); border-radius: 999px; padding: 4px 10px; font-size: 0.78rem; }
  .tag.active { background: #283559; border-color: var(--accent); color: #fff; }
  textarea, input[type="text"] {
    width: 100%; background: #10131a; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 11px; font-family: inherit; font-size: 0.9rem;
  }
  .card-footer { display: flex; justify-content: flex-end; align-items: center; gap: 10px; margin-top: 12px; }
  .btn {
    background: #222736; border: 1px solid var(--border); color: var(--text);
    border-radius: 8px; padding: 7px 14px; cursor: pointer; font-size: 0.85rem; font-weight: 500;
  }
  .btn:hover { border-color: var(--accent); }
  .btn-primary { background: var(--accent-strong); border-color: var(--accent); color: #fff; font-weight: 600; }
  .btn-primary:hover { background: #5e80ff; }
  .btn-sm { padding: 4px 10px; font-size: 0.79rem; }
  .global-box { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-top: 28px; }
  .global-box label { display: block; font-size: 0.88rem; font-weight: 600; margin-bottom: 6px; color: var(--muted); }

  /* Catalog table */
  .filters { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; align-items: center; }
  .pill { cursor: pointer; background: #181b24; border: 1px solid var(--border); color: var(--muted); border-radius: 999px; padding: 5px 12px; font-size: 0.82rem; }
  .pill.active { background: #2c3a67; border-color: var(--accent); color: #fff; font-weight: 600; }
  .cat-row {
    display: grid; grid-template-columns: 38px 1fr 125px 86px 76px 175px;
    gap: 10px; align-items: center;
    background: var(--card); border: 1px solid var(--border); border-radius: 9px;
    padding: 9px 12px; margin-bottom: 7px; font-size: 0.87rem;
  }
  .cat-row.vetoed { opacity: 0.45; border-color: #5c2a2a; }
  .cat-row.vetoed .cat-title { text-decoration: line-through; color: var(--muted); }
  .cat-num { color: var(--muted); font-variant-numeric: tabular-nums; font-size: 0.8rem; }
  .cat-title { font-weight: 500; }
  .badge {
    display: inline-block; font-size: 0.72rem; padding: 2px 7px; border-radius: 999px;
    background: #23293a; color: #b8c2dd; margin-left: 6px; vertical-align: middle;
  }
  .badge.maestro { background: #1e3a2f; color: #6ee7b7; }
  .badge.jazz { background: #3b2d1f; color: #fcd34d; }
  .badge.pop { background: #352345; color: #d8b4fe; }
  .badge.folk { background: #1f3344; color: #93c5fd; }
  .veto-btn {
    cursor: pointer; background: #222736; border: 1px solid var(--border); color: var(--muted);
    border-radius: 6px; padding: 4px 8px; font-size: 0.76rem;
  }
  .veto-btn.vetoed { background: #4a1d1d; border-color: var(--bad); color: #fecaca; font-weight: 600; }
  @media (max-width: 760px) {
    .cat-row { grid-template-columns: 30px 1fr auto; }
    .cat-hide-sm { display: none; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Sotorrio Solfège — Review Lab</h1>
    <div id="counts" class="counts"></div>
  </div>
  <div class="tabs">
    <button id="tabAudio" class="tab active" onclick="switchTab('audio')">Audio Review Queue</button>
    <button id="tabCatalog" class="tab" onclick="switchTab('catalog')">Proposed 100-Piece Catalog</button>
  </div>
  <div style="display:flex;align-items:center;gap:12px;">
    <span id="saveStatus" class="status">Saved</span>
    <button class="btn btn-sm" onclick="loadAll()">Refresh</button>
  </div>
</header>
<main>
  <!-- TAB 1: AUDIO REVIEW -->
  <div id="audioView">
    <div id="pendingSection"></div>
    <div id="submittedSection"></div>
    <div class="global-box">
      <label for="globalNotes">General Audio Notes (auto-saved)</label>
      <textarea id="globalNotes" rows="2" placeholder="Any overall notes or direction..."></textarea>
    </div>
  </div>

  <!-- TAB 2: PROPOSED 100-PIECE CATALOG -->
  <div id="catalogView" class="hidden">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
      <h2 style="margin:0;">Proposed 100-Piece Absolute Pitch Collection</h2>
      <span id="catSummary" class="meta"></span>
    </div>
    <div class="track-sub" style="margin-bottom:14px;">
      60 Classical cantabile (36 real human concert-pianist MAESTRO performances + 24 iconic works) · 20 Jazz &amp; Ragtime · 20 Pop, Film &amp; Folk. Click <b>Veto</b> or add a quick swap note on any piece — changes auto-save.
    </div>
    <div id="catFilters" class="filters"></div>
    <div id="catList"></div>
    <div class="global-box">
      <label for="catGlobalNotes">Catalog Additions / Swaps / Requests (auto-saved)</label>
      <textarea id="catGlobalNotes" rows="3" placeholder="e.g., Add specific pieces, prefer YouTube+Demucs for pop songs, swap any composers..."></textarea>
    </div>
  </div>
</main>
<script>
const TAGS = [
  "Great voice", "Great backing", "Great rubato",
  "Timing off", "Off-key / octave", "Robotic autotune",
  "Too fast", "Mix balance"
];

let tracks = [];
let feedback = { global_notes: "", tracks: {} };
let catalog = [];
let catFeedback = { global_notes: "", items: {} };
let expandedSubmitted = new Set();
let activeTab = "audio";
let activeFilter = "all";
let saveTimer = null;
let catSaveTimer = null;

function switchTab(tab) {
  activeTab = tab;
  document.getElementById("audioView").classList.toggle("hidden", tab !== "audio");
  document.getElementById("catalogView").classList.toggle("hidden", tab !== "catalog");
  document.getElementById("tabAudio").classList.toggle("active", tab === "audio");
  document.getElementById("tabCatalog").classList.toggle("active", tab === "catalog");
}

function flashSaved(msg = "Saved") {
  const el = document.getElementById("saveStatus");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 1300);
}

async function saveNow(msg = "Saved") {
  clearTimeout(saveTimer);
  await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(feedback)
  });
  flashSaved(msg);
}

function scheduleSave() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => saveNow("Saved"), 300);
}

async function saveCatNow(msg = "Catalog saved") {
  clearTimeout(catSaveTimer);
  await fetch("/api/catalog_feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(catFeedback)
  });
  flashSaved(msg);
}

function scheduleCatSave() {
  clearTimeout(catSaveTimer);
  catSaveTimer = setTimeout(() => saveCatNow("Catalog saved"), 300);
}

function getTrackFb(id) {
  if (!feedback.tracks[id]) feedback.tracks[id] = { rating: 0, tags: [], notes: "", submitted: false };
  return feedback.tracks[id];
}

function getCatFb(slug) {
  if (!catFeedback.items[slug]) catFeedback.items[slug] = { veto: false, note: "" };
  return catFeedback.items[slug];
}

function buildExpandedCard(t, fb, isSubmitted) {
  const card = document.createElement("div");
  card.className = "card" + (isSubmitted ? " submitted-expanded" : "");

  const top = document.createElement("div");
  top.className = "card-top";
  top.innerHTML = `<span class="track-title">${t.title}</span><span class="meta">${t.name} · ${t.size_mb} MB</span>`;
  card.appendChild(top);

  if (t.subtitle) {
    const sub = document.createElement("div");
    sub.className = "track-sub";
    sub.textContent = t.subtitle;
    card.appendChild(sub);
  }

  const audio = document.createElement("audio");
  audio.controls = true;
  audio.preload = "none";
  audio.src = t.url;
  audio.addEventListener("play", () => {
    document.querySelectorAll("audio").forEach(a => { if (a !== audio) a.pause(); });
  });
  card.appendChild(audio);

  const ctrl = document.createElement("div");
  ctrl.className = "controls";

  const stars = document.createElement("div");
  stars.className = "stars";
  for (let r = 1; r <= 5; r++) {
    const b = document.createElement("button");
    b.className = "star" + (fb.rating === r ? " active" : "");
    b.textContent = r + "★";
    b.onclick = () => {
      fb.rating = (fb.rating === r) ? 0 : r;
      stars.querySelectorAll(".star").forEach((el, idx) => el.classList.toggle("active", fb.rating === idx + 1));
      scheduleSave();
    };
    stars.appendChild(b);
  }
  ctrl.appendChild(stars);

  for (const tag of TAGS) {
    const tb = document.createElement("button");
    tb.className = "tag" + (fb.tags.includes(tag) ? " active" : "");
    tb.textContent = tag;
    tb.onclick = () => {
      const idx = fb.tags.indexOf(tag);
      if (idx >= 0) fb.tags.splice(idx, 1); else fb.tags.push(tag);
      tb.classList.toggle("active");
      scheduleSave();
    };
    ctrl.appendChild(tb);
  }
  card.appendChild(ctrl);

  const ta = document.createElement("textarea");
  ta.rows = 2;
  ta.placeholder = "Notes on this track (timing, pitch, autotune feel, mix)...";
  ta.value = fb.notes || "";
  ta.oninput = () => { fb.notes = ta.value; scheduleSave(); };
  card.appendChild(ta);

  const footer = document.createElement("div");
  footer.className = "card-footer";

  if (isSubmitted) {
    const reopenBtn = document.createElement("button");
    reopenBtn.className = "btn";
    reopenBtn.textContent = "Move back to To Review";
    reopenBtn.onclick = async () => {
      audio.pause(); fb.submitted = false; expandedSubmitted.delete(t.id);
      await saveNow("Moved back"); renderAudio();
    };
    footer.appendChild(reopenBtn);

    const doneBtn = document.createElement("button");
    doneBtn.className = "btn btn-primary";
    doneBtn.textContent = "Save & Hide";
    doneBtn.onclick = async () => {
      audio.pause(); fb.submitted = true; fb.submitted_at = new Date().toISOString();
      expandedSubmitted.delete(t.id); await saveNow("Updated"); renderAudio();
    };
    footer.appendChild(doneBtn);
  } else {
    const submitBtn = document.createElement("button");
    submitBtn.className = "btn btn-primary";
    submitBtn.textContent = "Submit Review";
    submitBtn.onclick = async () => {
      audio.pause(); fb.submitted = true; fb.submitted_at = new Date().toISOString();
      expandedSubmitted.delete(t.id); await saveNow("Submitted!"); renderAudio();
    };
    footer.appendChild(submitBtn);
  }

  card.appendChild(footer);
  return card;
}

function buildCollapsedCard(t, fb) {
  const card = document.createElement("div");
  card.className = "card submitted-collapsed";
  const bits = [];
  if (fb.rating) bits.push(fb.rating + "★");
  if (fb.tags && fb.tags.length) bits.push(fb.tags.join(", "));
  if (fb.notes && fb.notes.trim()) {
    const snippet = fb.notes.trim().slice(0, 48) + (fb.notes.trim().length > 48 ? "…" : "");
    bits.push(`"${snippet}"`);
  }
  const row = document.createElement("div");
  row.className = "collapsed-row";
  row.innerHTML = `
    <div class="collapsed-left">
      <span class="check">✓</span>
      <span class="collapsed-title">${t.title}</span>
    </div>
    <div style="display:flex;align-items:center;gap:12px;flex-shrink:0;">
      <span class="collapsed-summary">${bits.join(" · ") || "Reviewed"}</span>
      <button class="btn btn-sm">Edit</button>
    </div>
  `;
  card.onclick = () => { expandedSubmitted.add(t.id); renderAudio(); };
  card.appendChild(row);
  return card;
}

function renderAudio() {
  const pending = [], submitted = [];
  for (const t of tracks) {
    if (getTrackFb(t.id).submitted) submitted.push(t); else pending.push(t);
  }
  document.getElementById("counts").textContent =
    `${pending.length} audio to review · ${submitted.length} submitted · ${catalog.length} catalog pieces`;

  const pRoot = document.getElementById("pendingSection");
  pRoot.innerHTML = "";
  const pH = document.createElement("h2");
  pH.textContent = `To Review (${pending.length})`;
  pRoot.appendChild(pH);
  if (pending.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "All caught up! Nothing waiting for audio review right now.";
    pRoot.appendChild(empty);
  } else {
    for (const t of pending) pRoot.appendChild(buildExpandedCard(t, getTrackFb(t.id), false));
  }

  const sRoot = document.getElementById("submittedSection");
  sRoot.innerHTML = "";
  if (submitted.length > 0) {
    const sH = document.createElement("h2");
    sH.className = "muted-heading";
    sH.textContent = `Submitted (${submitted.length}) — click any item to edit`;
    sRoot.appendChild(sH);
    for (const t of submitted) {
      const fb = getTrackFb(t.id);
      sRoot.appendChild(expandedSubmitted.has(t.id) ? buildExpandedCard(t, fb, true) : buildCollapsedCard(t, fb));
    }
  }
}

const BACKING_LABELS = {
  salamander_piano: "Salamander Piano",
  concert_harp: "Concert Harp",
  nylon_guitar: "Nylon Guitar",
  jazz_guitar: "Jazz Guitar",
};

function renderCatalog() {
  const filters = [
    ["all", `All (${catalog.length})`],
    ["classical", `Classical (${catalog.filter(c => c.genre === "classical").length})`],
    ["maestro", `MAESTRO Human (${catalog.filter(c => c.source_type === "maestro").length})`],
    ["jazz", `Jazz & Ragtime (${catalog.filter(c => c.genre === "jazz").length})`],
    ["pop_folk", `Pop, Film & Folk (${catalog.filter(c => c.genre === "pop" || c.genre === "folk").length})`],
  ];
  const fRoot = document.getElementById("catFilters");
  fRoot.innerHTML = "";
  for (const [key, label] of filters) {
    const b = document.createElement("button");
    b.className = "pill" + (activeFilter === key ? " active" : "");
    b.textContent = label;
    b.onclick = () => { activeFilter = key; renderCatalog(); };
    fRoot.appendChild(b);
  }

  const vetoCount = catalog.filter(c => getCatFb(c.slug).veto).length;
  const doneCount = catalog.filter(c => c.rendered).length;
  document.getElementById("catSummary").textContent = `${doneCount}/${catalog.length} rendered · ${catalog.length - vetoCount} kept · ${vetoCount} vetoed`;

  const list = document.getElementById("catList");
  list.innerHTML = "";
  catalog.forEach((c, idx) => {
    if (activeFilter === "classical" && c.genre !== "classical") return;
    if (activeFilter === "maestro" && c.source_type !== "maestro") return;
    if (activeFilter === "jazz" && c.genre !== "jazz") return;
    if (activeFilter === "pop_folk" && c.genre !== "pop" && c.genre !== "folk") return;

    const cfb = getCatFb(c.slug);
    const wrap = document.createElement("div");
    wrap.style.marginBottom = "7px";

    const row = document.createElement("div");
    row.className = "cat-row" + (cfb.veto ? " vetoed" : "");
    row.style.marginBottom = "0";

    const badge = c.source_type === "maestro"
      ? `<span class="badge maestro">MAESTRO</span>`
      : `<span class="badge ${c.genre}">${c.genre}</span>`;

    const qaBadge = c.rendered && c.qa
      ? `<span class="badge maestro">✓ ${c.qa.median_cents}c med</span>`
      : (c.rendered ? `<span class="badge maestro">✓ Ready</span>` : "");

    row.innerHTML = `
      <span class="cat-num">#${String(idx + 1).padStart(3, "0")}</span>
      <span class="cat-title">${c.title} ${badge} ${qaBadge}</span>
      <span class="meta cat-hide-sm">${BACKING_LABELS[c.backing] || c.backing}</span>
      <span class="meta cat-hide-sm">${c.voice}</span>
    `;

    const vetoBtn = document.createElement("button");
    vetoBtn.className = "veto-btn" + (cfb.veto ? " vetoed" : "");
    vetoBtn.textContent = cfb.veto ? "Vetoed" : "Keep";
    vetoBtn.onclick = () => {
      cfb.veto = !cfb.veto;
      scheduleCatSave();
      renderCatalog();
    };
    row.appendChild(vetoBtn);

    const noteIn = document.createElement("input");
    noteIn.type = "text";
    noteIn.placeholder = "Swap / note...";
    noteIn.value = cfb.note || "";
    noteIn.className = "cat-hide-sm";
    noteIn.oninput = () => { cfb.note = noteIn.value; scheduleCatSave(); };
    row.appendChild(noteIn);

    wrap.appendChild(row);

    if (c.rendered && c.audio_url) {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = c.audio_url;
      audio.style.marginTop = "4px";
      audio.style.marginBottom = "2px";
      audio.style.height = "34px";
      audio.addEventListener("play", () => {
        document.querySelectorAll("audio").forEach(a => { if (a !== audio) a.pause(); });
      });
      wrap.appendChild(audio);
    }

    list.appendChild(wrap);
  });
}

async function loadAll() {
  const [trRes, fbRes, catRes, cfbRes] = await Promise.all([
    fetch("/api/tracks"),
    fetch("/api/feedback"),
    fetch("/api/catalog"),
    fetch("/api/catalog_feedback"),
  ]);
  tracks = await trRes.json();
  feedback = await fbRes.json();
  catalog = await catRes.json();
  catFeedback = await cfbRes.json();

  const gn = document.getElementById("globalNotes");
  gn.value = feedback.global_notes || "";
  gn.oninput = () => { feedback.global_notes = gn.value; scheduleSave(); };

  const cgn = document.getElementById("catGlobalNotes");
  cgn.value = catFeedback.global_notes || "";
  cgn.oninput = () => { catFeedback.global_notes = cgn.value; scheduleCatSave(); };

  renderAudio();
  renderCatalog();
}

loadAll();
</script>
</body>
</html>
"""


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/tracks":
            self._send_json(load_queue())
            return

        if path == "/api/feedback":
            self._send_json(load_json(FEEDBACK_FILE, {"global_notes": "", "tracks": {}}))
            return

        if path == "/api/catalog":
            self._send_json(load_catalog_with_status())
            return

        if path == "/api/catalog_feedback":
            self._send_json(load_json(CATALOG_FB_FILE, {"global_notes": "", "items": {}}))
            return

        if path.startswith("/audio/"):
            rel = urllib.parse.unquote(path[len("/audio/"):]).lstrip("/")
            base_real = os.path.realpath(BASE_DIR)
            full = os.path.realpath(os.path.join(base_real, rel))
            ext = os.path.splitext(full)[1].lower()
            if (
                not full.startswith(base_real + os.sep)
                or ext not in {".flac", ".wav", ".mp3", ".ogg", ".m4a"}
                or not os.path.isfile(full)
            ):
                self.send_error(404)
                return

            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if ext == ".flac":
                ctype = "audio/flac"
            elif ext == ".wav":
                ctype = "audio/wav"

            file_size = os.path.getsize(full)
            range_hdr = self.headers.get("Range")
            if range_hdr:
                m = re.match(r"bytes=(\d+)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else file_size - 1
                    end = min(end, file_size - 1)
                    if start >= file_size or end < start:
                        self.send_error(416)
                        return
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with open(full, "rb") as f:
                        f.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = f.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                    return

            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            with open(full, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > 2 * 1024 * 1024:
            self.send_error(413)
            return
        raw = self.rfile.read(length)
        if self.path == "/api/feedback":
            try:
                save_json(FEEDBACK_FILE, json.loads(raw.decode("utf-8")))
                self._send_json({"ok": True})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, code=400)
            return
        if self.path == "/api/catalog_feedback":
            try:
                save_json(CATALOG_FB_FILE, json.loads(raw.decode("utf-8")))
                self._send_json({"ok": True})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, code=400)
            return
        self.send_error(404)


def main():
    host = os.environ.get("REVIEW_HOST", "127.0.0.1")
    port = int(os.environ.get("REVIEW_PORT", "8787"))
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((host, port), ReviewHandler)
    print(f"Sotorrio Review & Catalog Lab running at http://{host}:{port}/", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
