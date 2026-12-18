// SimiRad web demo: the page. Mirrors the Python app (src/simirad/app.py): search_view, render_cards,
// view_outputs, the region picker and the "About" text. The search itself is in engine.js.

import * as E from "./engine.js";
import * as K from "./keyword.js";

const $ = (s, r = document) => r.querySelector(s);
const params = new URLSearchParams(location.search);
const ASSETS = new URL(params.get("assets") || E.DEFAULT_ASSETS, location.href).href;
const DISPLAY = 512;                                     // longest side of the shown query (app.DISPLAY_SIZE)
let UI = null;
const S = {
  archive: null, models: null, ready: false, backend: "", passMs: 0, query: null, box: null, view: null,
  heatRun: 0, textCache: new Map(), textLoading: null, regionLoading: null, prompts: null, loadError: null,
  keywords: null, kwLoading: null, modelReady: null, findingsLoading: null,
};
const modelDone = {};                                     // resolves S.modelReady once the image model works

// ------------------------------------------------------------------------------------------------------ language

const lang = () => (document.documentElement.dataset.lang === "fr" ? "fr" : "en");

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Python str.format with the specs the strings use ({x}, {x:.2f}, {x:.3f}, {x:,}); values are HTML-escaped.
function tr(key, vals = {}, l = lang()) {
  const e = UI.strings[key];
  if (!e) return key;
  const tpl = e[l] || e.en;
  return tpl.replace(/\{\{|\}\}|\{(\w+)(?::(?:\.(\d)f|(,)))?\}/g, (m, name, digits, comma) => {
    if (m === "{{") return "{";
    if (m === "}}") return "}";
    let v = vals[name];
    if (v === undefined) return m;
    if (digits !== undefined) v = dec(v, Number(digits), l);
    else if (comma) v = num(v, l);
    return typeof v === "object" && v && v.html !== undefined ? v.html : esc(v);
  });
}

// a number with `digits` decimals; French uses a decimal comma (i18n.dec)
function dec(x, digits, l = lang()) {
  const s = Number(x).toFixed(digits);
  return l === "fr" ? s.replace(".", ",") : s;
}

const raw = (html) => ({ html });                         // a value that is already HTML

// the Markdown the strings use: **bold**, *italic* / _italic_, line breaks
function md(s) {
  return s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(>])\*(?!\s)(.+?)\*(?=$|[\s.,;:!?)<])/g, "$1<em>$2</em>")
    .replace(/(^|[\s(>])_(?!\s)(.+?)_(?=$|[\s.,;:!?)<])/g, "$1<em>$2</em>")
    .replace(/ {2}\n|\n/g, "<br>");
}

const T = (key, vals) => md(tr(key, vals));
// 14,579 in English, 14 579 in French (narrow no-break space, as i18n.count)
const num = (n, l = lang()) => (l === "fr" ? n.toLocaleString("en-US").replace(/,/g, "\u202f") : n.toLocaleString("en-US"));
const mb = (bytes) => (bytes / 1e6).toFixed(0);
const pct = (x, digits = 1) => dec(100 * x, digits) + (lang() === "fr" ? "\u00a0%" : "%");

function datasetName(ds) {
  if (lang() === "fr" && ds in UI.dataset_names_fr) return UI.dataset_names_fr[ds];
  return UI.dataset_names[ds] || ds;
}
const findingName = (f) => (lang() === "fr" ? UI.findings_fr[f] || f : f);
const findingsText = (joined) => (lang() === "fr"
  ? String(joined).split(";").map((f) => f.trim()).filter((f) => f).map(findingName).join("; ") : joined);
const modality = (m) => (lang() === "fr" ? UI.modalities_fr[m] || m : m);

function supportedTypes() {
  const mods = (S.archive && S.archive.manifest.guard.modalities) || { _: "chest X-ray" };
  return [...new Set(Object.values(mods).map(modality))].sort().join(", ") || "?";
}

// a message: list of [key, values]; "continues" and "@period" attach to the previous part (guard.left_out_message)
function message(parts) {
  let out = "";
  for (const [key, vals] of parts) {
    if (key === "@period") { out += "."; continue; }
    const text = tr(key, { ...vals, types: vals.types === "@types" ? supportedTypes() : vals.types,
      s: vals.dsList ? vals.dsList.map(datasetName).join(", ") : vals.s });
    out += key === "continues" || !out ? text : " " + text;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------- static texts

function applyStatic() {
  document.querySelectorAll("[data-t]").forEach((el) => { el.innerHTML = T(el.dataset.t); });
  document.querySelectorAll("[data-t-aria]").forEach((el) => el.setAttribute("aria-label", tr(el.dataset.tAria)));
  document.querySelectorAll("[data-t-title]").forEach((el) => el.setAttribute("title", tr(el.dataset.tTitle)));
  $("#sr-text").placeholder = tr("text_placeholder");
  const dark = document.documentElement.dataset.theme === "dark";
  $("#theme-label").textContent = tr(dark ? "web_light" : "web_dark");
  // the button keeps a name when the phone layout hides its visible label
  $("#theme-toggle").setAttribute("aria-label", tr(dark ? "web_to_light" : "web_to_dark"));
  document.querySelectorAll("[data-set-lang]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.setLang === lang())));
  document.title = lang() === "fr" ? "Démo SimiRad : examens radiologiques thoraciques similaires, dans votre navigateur"
    : "SimiRad demo: similar chest X-ray exams, found in your browser";
  if (S.archive) {
    renderPrivacy(); renderExamples(); renderFilters(true); renderAbout(); renderChips(); renderTextInfo(); renderRankInfo();
    renderHeatInfo(); renderRegionStatus(); renderView();
  }
  if (!S.view) $("#sr-summary").innerHTML = `<div class="empty">${T("empty_state")}</div>`;
  renderStatus();
}

function setLang(l) {
  const r = document.documentElement;
  r.dataset.lang = l === "fr" ? "fr" : "en";
  r.lang = r.dataset.lang;
  try { localStorage.setItem("simirad-lang", r.dataset.lang); } catch { /* ignore */ }
  applyStatic();
}

function setTheme(t) {
  document.documentElement.dataset.theme = t === "light" ? "light" : "dark";
  try { localStorage.setItem("simirad-theme", document.documentElement.dataset.theme); } catch { /* ignore */ }
  applyStatic();
}

// ------------------------------------------------------------------------------------------------------- status

const status = { key: null, vals: {}, progress: null, error: null };

function setStatus(key, vals = {}, progress = null) {
  Object.assign(status, { key, vals, progress });
  renderStatus();
}

function renderStatus() {
  const el = $("#sr-status-text"), bar = $("#sr-progress");
  if (!UI) return;
  if (status.error) {
    el.innerHTML = T("web_load_error", { e: status.error });
  } else if (status.key) {
    const vals = { ...status.vals };
    if (vals.what) vals.what = tr(vals.what);
    if (vals.backend) vals.backend = tr(vals.backend);
    el.innerHTML = T(status.key, vals);
  } else el.textContent = "";
  if (status.progress === null) bar.hidden = true;
  else { bar.hidden = false; bar.value = status.progress; }
}

function progressFor(what, total) {
  return (loaded, cached) => {
    if (cached) return;
    setStatus("web_progress", { what, done: mb(loaded), total: mb(total) }, total ? Math.min(1, loaded / total) : null);
  };
}

// ------------------------------------------------------------------------------------------------------ startup

async function start() {
  UI = await (await fetch(new URL("./ui.json", import.meta.url))).json();
  applyStatic();
  wireControls();
  S.modelReady = new Promise((resolve, reject) => Object.assign(modelDone, { resolve, reject }));
  S.modelReady.catch(() => {});
  try {
    let shown = 0, total = 0;
    const archive = await E.openArchive(ASSETS, (name, loaded, bytes, cached) => {
      if (name === "embeddings.f32.bin" && !cached) {
        total = bytes;
        shown = loaded;
        setStatus("web_progress", { what: "web_what_index", done: mb(shown), total: mb(total) }, total ? loaded / total : null);
      }
    });
    S.archive = archive;
    const m = archive.manifest;
    renderPrivacy();
    renderExamples(); renderFilters(); renderAbout(); renderChips(); renderTextInfo(); renderRankInfo(); renderRegionStatus();
    try {                                                // keyword search needs no model: it works from here on
      await ensureKeywords();
    } catch (err) {
      console.warn("keyword search unavailable:", err);
    }
    $("#sr-search").disabled = false;
    S.models = new E.Models();
    S.models.failGpu = params.get("debug") === "1" && params.get("failgpu") === "1";
    const gpu = await S.models.init(params.get("backend") !== "wasm");
    const url = archive.url(m.image_model);
    const buf = await E.cachedBytes(url, progressFor("web_what_model", m.files[m.image_model].bytes));
    setStatus("web_starting");
    try {
      await S.models.loadImage(buf, gpu ? "webgpu" : "wasm");
      await selfTest(url);
    } catch (err) {
      if (!gpu) throw err;
      console.warn("WebGPU failed:", err, "- falling back to WebAssembly");
      await useWasm(url);
      await selfTest(url);
    }
    S.ready = true;
    S.backend = S.models.backend;
    modelDone.resolve();
    readyStatus();
    renderHeatInfo();
    E.ensureTokenizer(archive).catch(() => {});
    fetch(archive.url("prompts.json")).then((r) => r.json()).then((p) => { S.prompts = p; }).catch(() => {});
  } catch (err) {
    console.error(err);
    status.error = (err && err.message) || String(err);
    modelDone.reject(err);
    renderStatus();
  }
}

// keywords.json: the evidence the keyword search reads (small; kept in Cache Storage under its version)
async function ensureKeywords() {
  if (S.keywords) return S.keywords;
  if (!S.kwLoading) {
    const a = S.archive, m = a.manifest, info = m.keywords;
    if (!info) throw new Error("this archive build has no keywords.json");
    S.kwLoading = (async () => {
      const buf = await E.cachedBytes(a.url(`${info.file}?v=${info.version}`), progressFor("web_what_keywords", m.files[info.file].bytes));
      const data = JSON.parse(new TextDecoder().decode(buf));
      const datasets = Array.from({ length: a.n }, (_, i) => a.get(i, "dataset"));
      const frontal = Uint8Array.from({ length: a.n }, (_, i) => (a.get(i, "view") === "frontal" ? 1 : 0));
      S.keywords = new K.KeywordIndex(data, { datasets, frontal });
      return S.keywords;
    })();
    S.kwLoading.catch(() => { S.kwLoading = null; });
  }
  return S.kwLoading;
}

function renderPrivacy() {
  const m = S.archive.manifest;
  const first = mb(m.files[m.image_model].bytes + m.files["embeddings.f32.bin"].bytes + m.files["meta.json"].bytes
    + (m.keywords ? m.files[m.keywords.file].bytes : 0));
  $("#sr-privacy").innerHTML = T("web_privacy") + " " + T("web_first_visit", { mb: first });
}

// The first example has a reference embedding computed by the Python app: if WebGPU's result is not the same,
// fall back to WebAssembly. The timing of this pass sizes the heatmap estimate.
async function selfTest(modelUrl) {
  const check = S.archive.manifest.check;
  const run = async () => {
    const blob = await (await fetch(S.archive.url("examples/" + check.file))).blob();
    const q = await E.readQuery(blob);
    const t = performance.now();
    const r = await S.models.embedPixels(q.pixels, 1);
    S.passMs = performance.now() - t;
    return E.cosine(r.embedding, check.embedding);
  };
  if (!check) return;
  let cos = await run();
  if (cos < 0.99999 && S.models.backend === "webgpu") {
    console.warn("WebGPU self-test cosine", cos, "- falling back to WebAssembly");
    await useWasm(modelUrl);
    cos = await run();
  }
  if (cos < 0.9999) console.warn("self-test cosine", cos);
  await run();                                           // warm timing
}

// Reload the image model (and the text model, if loaded) on WebAssembly after WebGPU failed or disagreed. The
// model bytes come from Cache Storage (downloaded again only when the browser keeps no cache).
async function useWasm(modelUrl) {
  await S.models.loadImage(await E.cachedBytes(modelUrl), "wasm");
  const m = S.archive.manifest;
  if (S.models.textLoaded) await S.models.loadText(await E.cachedBytes(S.archive.url(m.text_model)));
  if (S.models.findingsLoaded) await S.models.loadFindings(await E.cachedBytes(S.archive.url(m.findings.model)));
  S.gpuFallback = true;
  S.backend = "wasm";
}

function readyStatus() {
  setStatus(S.gpuFallback ? "web_ready_fallback" : "web_ready",
    { backend: S.backend === "webgpu" ? "web_backend_webgpu" : "web_backend_wasm" });
}

// ------------------------------------------------------------------------------------------------------ controls

function wireControls() {
  document.querySelectorAll("[data-set-lang]").forEach((b) => b.addEventListener("click", () => setLang(b.dataset.setLang)));
  $("#theme-toggle").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
  window.addEventListener("storage", (e) => {           // keep in step with the project page that embeds the demo
    if (e.key === "simirad-lang" && e.newValue) setLang(e.newValue);
    if (e.key === "simirad-theme" && e.newValue) setTheme(e.newValue);
  });
  window.addEventListener("message", (e) => {
    if (e.origin !== location.origin) return;
    const d = e.data || {};
    if (d.type === "simirad:theme") setTheme(d.theme);
    if (d.type === "simirad:lang") setLang(d.lang);
  });
  const file = $("#sr-file");
  $("#sr-choose").addEventListener("click", () => file.click());
  file.addEventListener("change", () => { if (file.files[0]) setQuery(file.files[0], null); file.value = ""; });
  const drop = $("#sr-drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragover"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    const f = e.dataTransfer.files[0];
    if (f) setQuery(f, null);
  });
  drop.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && !S.query) { e.preventDefault(); file.click(); } });
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData || {}).items || []].find((i) => i.kind === "file" && i.type.startsWith("image/"));
    if (item) setQuery(item.getAsFile(), null);
  });
  $("#sr-remove").addEventListener("click", clearQuery);
  $("#sr-search").addEventListener("click", () => search());
  $("#sr-text").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); search(); } });
  $("#sr-text").addEventListener("input", renderKwOptions);
  $("#sr-clear-region").addEventListener("click", () => { S.box = null; drawPicker(); renderRegionStatus(); });
  const picker = $("#sr-picker");
  picker.addEventListener("click", (e) => {
    const r = picker.getBoundingClientRect();
    pick(((e.clientX - r.left) / r.width) * picker.width, ((e.clientY - r.top) / r.height) * picker.height);
  });
  picker.addEventListener("keydown", pickerKeys);
  $("#sr-heat").addEventListener("change", () => { if (S.view) renderView(); });
  $("#sr-heat-cancel").addEventListener("click", () => { S.heatRun++; $("#sr-heat-progress").hidden = true; });
}

// ------------------------------------------------------------------------------------------------------ examples

function renderExamples() {
  const box = $("#sr-examples");
  const ex = S.archive.manifest.examples || [];
  $("#sr-examples-block").hidden = !ex.length;
  box.innerHTML = ex.map((e, i) => {
    const cap = esc(e.caption[lang()] || e.caption.en);
    return `<button type="button" class="example" data-i="${i}" aria-pressed="${Boolean(S.query && S.query.example === i)}">`
      + `<img src="${esc(S.archive.url("examples/" + e.file))}" alt="" crossorigin="anonymous" loading="lazy"><span>${cap}</span></button>`;
  }).join("");
  box.querySelectorAll(".example").forEach((b) => b.addEventListener("click", async () => {
    const e = ex[Number(b.dataset.i)];
    const blob = await (await fetch(S.archive.url("examples/" + e.file))).blob();
    setQuery(blob, Number(b.dataset.i));
  }));
}

// --------------------------------------------------------------------------------------------------------- query

async function isDicom(blob, name) {
  if (/\.(dcm|dicom)$/i.test(name || "")) return true;
  const head = new Uint8Array(await blob.slice(128, 132).arrayBuffer());
  return String.fromCharCode(...head) === "DICM";
}

async function setQuery(blob, example) {
  const err = $("#sr-query-error");
  err.hidden = true;
  if (await isDicom(blob, blob.name)) {
    err.innerHTML = T("web_dicom");
    err.hidden = false;
    return;
  }
  try {
    const q = await E.readQuery(blob);
    if (S.query && S.query.url) URL.revokeObjectURL(S.query.url);
    S.query = { ...q, url: URL.createObjectURL(blob), example };
    S.box = null;
    if (window.simirad) window.simirad.queries++;
    const img = $("#sr-preview");
    img.src = S.query.url;
    img.alt = tr("query_alt");
    img.hidden = false;
    $("#sr-drop-empty").hidden = true;
    $("#sr-remove").hidden = false;
    $("#sr-picker").hidden = false;
    drawPicker();
    renderRegionStatus();
    if (S.archive) renderExamples();
    if (S.ready && rankBy() === "findings") ensureFindings().catch((e) => console.warn("findings model:", e));  // start early
  } catch (e) {
    err.innerHTML = T("web_decode_error", { e: (e && e.message) || e });
    err.hidden = false;
  }
}

function clearQuery() {
  if (S.query && S.query.url) URL.revokeObjectURL(S.query.url);
  S.query = null;
  S.box = null;
  $("#sr-preview").hidden = true;
  $("#sr-preview").removeAttribute("src");
  $("#sr-drop-empty").hidden = false;
  $("#sr-remove").hidden = true;
  $("#sr-picker").hidden = true;
  renderRegionStatus();
  if (S.archive) renderExamples();
}

// the query at up to DISPLAY px (Pillow's thumbnail), as a canvas
function displayCanvas(q) {
  const s = Math.min(1, DISPLAY / Math.max(q.width, q.height));
  const w = Math.max(1, Math.round(q.width * s)), h = Math.max(1, Math.round(q.height * s));
  const full = new ImageData(q.width, q.height);
  for (let i = 0, j = 0; i < q.rgb.length; i += 3, j += 4) {
    full.data[j] = q.rgb[i]; full.data[j + 1] = q.rgb[i + 1]; full.data[j + 2] = q.rgb[i + 2]; full.data[j + 3] = 255;
  }
  const a = document.createElement("canvas");
  a.width = q.width; a.height = q.height;
  a.getContext("2d").putImageData(full, 0, 0);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(a, 0, 0, w, h);
  return c;
}

// ------------------------------------------------------------------------------------------------- region picker

function drawPicker() {
  const q = S.query, c = $("#sr-picker");
  if (!q) return;
  const shown = q.display || (q.display = displayCanvas(q));
  c.width = shown.width;
  c.height = shown.height;
  const ctx = c.getContext("2d");
  ctx.drawImage(shown, 0, 0);
  const f = shown.width / q.width;
  const lw = Math.max(2, Math.round(Math.max(c.width, c.height) / 160));
  ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--box").trim() || "#2dd4bf";
  ctx.lineWidth = lw;
  if (S.box && S.box.box) {
    const cells = E.boxToCells(S.box.box, q.width, q.height);
    const [x0, y0, x1, y1] = E.cellsToBox(cells, q.width, q.height);
    ctx.strokeRect(x0 * f + lw / 2, y0 * f + lw / 2, (x1 - x0) * f - lw, (y1 - y0) * f - lw);
  } else if (S.box && S.box.first) {
    const [x, y] = S.box.first, r = Math.max(4, Math.round(c.width / 60));
    ctx.strokeRect(x * f - r, y * f - r, 2 * r, 2 * r);
  }
  if (S.cursor) {
    const [x, y] = S.cursor;
    ctx.beginPath();
    ctx.arc(x * f, y * f, Math.max(5, c.width / 80), 0, 2 * Math.PI);
    ctx.stroke();
  }
  c.setAttribute("aria-label", tr("region_picker_alt"));
}

function pick(px, py) {                                  // canvas pixels -> query pixels; app.on_pick
  const q = S.query;
  if (!q) return;
  const f = q.width / $("#sr-picker").width;
  const x = px * f, y = py * f;
  if (!S.box || S.box.box || !S.box.first) S.box = { first: [x, y] };
  else {
    const [x0, y0] = S.box.first;
    S.box = { box: [Math.min(x0, x), Math.min(y0, y), Math.max(x0, x), Math.max(y0, y)] };
  }
  drawPicker();
  renderRegionStatus();
}

function pickerKeys(e) {                                 // keyboard: arrows move a cursor, Enter/Space sets a corner
  const q = S.query;
  if (!q) return;
  const step = Math.max(q.width, q.height) / 28;
  S.cursor = S.cursor || [q.width / 2, q.height / 2];
  const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
  if (moves[e.key]) {
    e.preventDefault();
    S.cursor = [Math.min(q.width, Math.max(0, S.cursor[0] + moves[e.key][0])), Math.min(q.height, Math.max(0, S.cursor[1] + moves[e.key][1]))];
    drawPicker();
  } else if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    const f = $("#sr-picker").width / q.width;
    pick(S.cursor[0] * f, S.cursor[1] * f);
  }
}

function renderRegionStatus() {
  const el = $("#sr-region-status");
  if (S.box && S.box.box && S.query) {
    const [r0, r1, c0, c1] = E.boxToCells(S.box.box, S.query.width, S.query.height);
    el.innerHTML = T("region_selected", { r0: r0 + 1, r1: r1 + 1, c0: c0 + 1, c1: c1 + 1 });
  } else if (S.box && S.box.first) el.innerHTML = T("region_first");
  else el.innerHTML = T("region_idle");
  if (S.archive && S.archive.manifest.regions) {
    const r = S.archive.manifest.regions, a = r.agreement || {};
    if (a.top1 !== undefined) {
      el.innerHTML += " " + T("web_region_compressed", {
        d: r.dims, storage: r.storage, n: a.searches, top1: pct(a.top1), full: pct(a.list),
      });
    }
  }
}

// ------------------------------------------------------------------------------------------------------- filters

function renderFilters(keep = false) {
  const a = S.archive;
  const selected = new Set(keep ? sources() : []);
  const counts = a.manifest.datasets;
  $("#sr-sources").innerHTML = `<legend>${T("source_label")}</legend>` + a.datasets().map((d) => {
    const inst = counts[d].institution;
    const label = esc(datasetName(d) + (inst ? ` - ${inst}` : ""));
    return `<label><input type="checkbox" value="${esc(d)}"${selected.has(d) ? " checked" : ""}> <span>${label}</span></label>`;
  }).join("");
  $("#sr-sources").querySelectorAll("input").forEach((i) => i.addEventListener("change", () => renderFindings([])));
  renderFindings(keep ? findings() : []);
}

function renderFindings(selected) {                     // app.finding_choices: vocabulary order, counts per source
  const a = S.archive, ds = new Set(sources()), counts = new Map();
  for (let i = 0; i < a.n; i++) {
    if (ds.size && !ds.has(a.get(i, "dataset"))) continue;
    for (const f of E.splitFindings(a.get(i, "finding_labels"))) counts.set(f, (counts.get(f) || 0) + 1);
  }
  const sel = new Set(selected);
  $("#sr-findings").innerHTML = `<legend class="sr-only">${T("finding_label")}</legend>`
    + a.manifest.findings_vocab.filter((f) => counts.has(f)).map((f) =>
      `<label><input type="checkbox" value="${esc(f)}"${sel.has(f) ? " checked" : ""}> <span>${esc(findingName(f))} (${num(counts.get(f))})</span></label>`).join("");
  $("#sr-findings").querySelectorAll("input").forEach((i) => i.addEventListener("change", updateFindingCount));
  updateFindingCount();
}

function updateFindingCount() {
  const n = findings().length;
  $("#sr-findings-count").textContent = n ? `(${n})` : "";
}

const sources = () => [...document.querySelectorAll("#sr-sources input:checked")].map((i) => i.value);
const findings = () => [...document.querySelectorAll("#sr-findings input:checked")].map((i) => i.value);

// -------------------------------------------------------------------------------------------------- text search

function renderChips() {
  const vocab = S.archive.manifest.findings_vocab;
  $("#sr-chips").innerHTML = `<span class="chips-label">${T("web_quick")}</span>` + vocab.map((f) =>
    `<button type="button" class="chip" data-f="${esc(f)}" title="${esc(f)}" lang="${lang() === "fr" && UI.findings_fr[f] ? "fr" : "en"}">${esc(findingName(f))}</button>`).join("");
  $("#sr-chips").querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => {
    $("#sr-text").value = findingName(b.dataset.f);      // a keyword search: instant, no model
    renderKwOptions();
    search();
  }));
}

// the keyword options (all / any, the model-based fallback) show once there is text, as in the Python app
function renderKwOptions() {
  $("#sr-kw-options").hidden = !$("#sr-text").value.trim();
}

// "Rank similar exams by": same findings (projected RAD-DINO, the default) or same appearance (BiomedCLIP)
const rankBy = () => (S.archive && S.archive.manifest.findings
  && (document.querySelector('input[name="sr-rank"]:checked') || {}).value) || "appearance";

function renderRankInfo() {
  const f = S.archive.manifest.findings;
  $("#sr-rank").hidden = !f;
  if (!f) return;
  $("#sr-rank-info").innerHTML = T("rank_info", { old: f.p10[0], new: f.p10[1] }) + " "
    + T("web_findings_model", { mb: mb(S.archive.manifest.files[f.model].bytes) });
}

// the projected archive and RAD-DINO + head: downloaded once, the first time an image is searched by findings
async function ensureFindings() {
  const a = S.archive, f = a.manifest.findings;
  if (a.proj && S.models.findingsLoaded) return;
  if (!S.findingsLoading) {
    S.findingsLoading = (async () => {
      if (!a.proj) {
        const buf = await E.cachedBytes(a.url(`${f.archive}?v=${f.version}`), progressFor("web_what_findings", a.manifest.files[f.archive].bytes));
        a.proj = new Float32Array(buf);
        a.projDim = f.dim;
      }
      if (!S.models.findingsLoaded) {
        const buf = await E.cachedBytes(a.url(f.model), progressFor("web_what_findings", a.manifest.files[f.model].bytes));
        setStatus("web_starting");
        await S.models.loadFindings(buf);
      }
      readyStatus();
    })();
    S.findingsLoading.catch(() => { S.findingsLoading = null; });
  }
  await S.findingsLoading;
}

async function findingsEmbedding() {
  const q = S.query, f = S.archive.manifest.findings;
  if (!q.findings) {
    const run = async () => {
      setStatus(S.findingsMs ? "web_findings_busy_s" : "web_findings_busy", { s: Math.max(1, Math.round(S.findingsMs / 1000)) });
      const t = performance.now();
      const e = await S.models.embedFindings(E.findingsPixels(q.rgb, q.width, q.height, f.size, f.mean, f.std), f.size);
      S.findingsMs = performance.now() - t;
      readyStatus();
      return e;
    };
    try {
      q.findings = await run();
    } catch (err) {                                      // WebGPU can fail on the larger model: WebAssembly instead
      if (S.backend !== "webgpu") throw err;
      console.warn("WebGPU failed:", err, "- falling back to WebAssembly");
      await useWasm(S.archive.url(S.archive.manifest.image_model));
      readyStatus();
      q.findings = await run();
    }
  }
  return q.findings;
}

function renderTextInfo() {
  const m = S.archive.manifest;
  $("#sr-model-info").innerHTML = md(esc(m.text_note[lang()] || m.text_note.en)) + " "
    + T("web_text_model", { mb: mb(m.files[m.text_model].bytes) });
}

async function textEmbedding(text) {
  const key = text;
  if (S.textCache.has(key)) return S.textCache.get(key);
  if (S.prompts && Object.prototype.hasOwnProperty.call(S.prompts, text)) {
    const e = Float32Array.from(S.prompts[text]);
    S.textCache.set(key, e);
    return e;
  }
  if (!S.models.textLoaded) {
    if (!S.textLoading) {
      const m = S.archive.manifest;
      S.textLoading = (async () => {
        await E.ensureTokenizer(S.archive);
        const buf = await E.cachedBytes(S.archive.url(m.text_model), progressFor("web_what_text", m.files[m.text_model].bytes));
        setStatus("web_starting");
        await S.models.loadText(buf);
        readyStatus();
      })();
      S.textLoading.catch(() => { S.textLoading = null; });
    }
    await S.textLoading;
  }
  await E.ensureTokenizer(S.archive);
  const e = await S.models.embedText(E.queryIds(text));
  S.textCache.set(key, e);
  return e;
}

async function ensureRegions() {
  if (S.archive.regionData) return;
  if (!S.regionLoading) {
    const r = S.archive.manifest.regions, total = S.archive.manifest.files[r.file].bytes;
    S.regionLoading = E.loadRegions(S.archive, (_, loaded, cached) => {
      if (!cached) setStatus("web_progress", { what: "web_what_regions", done: mb(loaded), total: mb(total) }, loaded / total);
    }).then(readyStatus);
    S.regionLoading.catch(() => { S.regionLoading = null; });
  }
  await S.regionLoading;
}

// -------------------------------------------------------------------------------------------------------- search

async function queryEmbedding() {
  const q = S.query;
  if (!q.embedding) {
    let r;
    try {
      r = await S.models.embedPixels(new Float32Array(q.pixels), 1, true);
    } catch (err) {                                      // WebGPU can fail later too (e.g. the device was lost)
      if (S.backend !== "webgpu") throw err;
      console.warn("WebGPU failed:", err, "- falling back to WebAssembly");
      await useWasm(S.archive.url(S.archive.manifest.image_model));
      readyStatus();
      r = await S.models.embedPixels(new Float32Array(q.pixels), 1, true);
    }
    q.embedding = r.embedding;
    q.cells = r.cells;
  }
  return q;
}

// app.search_view: region search when a box is drawn; keyword search when a finding is typed (alone or with the
// image), or the model-based text search instead when ticked; else image search
async function search() {
  if (!S.archive) return;
  const text = $("#sr-text").value.trim();
  const btn = $("#sr-search");
  if (!S.query && !text) {
    S.view = { error: "missing_query" };
    renderView();
    return;
  }
  const k = Math.trunc(Math.min(20, Math.max(1, Number($("#sr-k").value) || 5)));
  $("#sr-k").value = k;
  const opts = { k, datasets: sources(), findings: findings(), diversified: $("#sr-diverse").checked };
  const useModel = Boolean(text) && $("#sr-use-model").checked;
  btn.disabled = true;
  btn.innerHTML = T("web_busy");
  S.heatRun++;
  try {
    if ((S.query || useModel) && !S.ready) await S.modelReady;   // keyword search alone needs no model
    const q = S.query ? await queryEmbedding() : null;
    let out, mode = "image", extra = [], kres = null;
    if (q && S.box && S.box.box && S.archive.manifest.regions) {
      await ensureRegions();
      out = E.regionSearch(S.archive, q.embedding, q.cells, S.box.box, { width: q.width, height: q.height }, opts);
      mode = "region";
      if (text) extra = [["text_unused", {}]];
    } else if (useModel) {
      const t = await textEmbedding(text);
      out = E.textSearch(S.archive, t, q ? q.embedding : null, { ...opts, weight: 0.5 });  // textsearch.DEFAULT_WEIGHT
      mode = q ? "combined" : "text";
      extra = [["@text_short", {}]];
    } else if (text) {
      ({ out, kres } = await runKeyword(text, q, opts, kwMode()));
      mode = q ? "keyword_image" : "keyword";
    } else {
      if (rankBy() === "findings") {                     // app.SimiRadService.run with the findings ranking
        const g = E.typeRefusal(S.archive, q.embedding, S.archive.scoresAll(q.embedding));
        if (g.refusal) out = g.refusal;                  // no RAD-DINO download or pass for a refused image
        else {
          await ensureFindings();
          out = E.findingsSearch(S.archive, q.embedding, await findingsEmbedding(), opts);
        }
        mode = "findings";
        extra = [["rank_note", {}]];
      } else {
        out = E.imageSearch(S.archive, q.embedding, opts);
      }
    }
    let results = [], reordered = false;
    if (out.status === "ok") {
      if (!$("#sr-first").checked) results = out.results;
      else ({ results, reordered } = kres ? keywordReportsFirst(out.results) : E.reportsFirst(S.archive, out.results));
      await Promise.all(results.map((r) => S.archive.report(r.id).then((rep) => { r.report = rep; }).catch(() => { r.report = {}; })));
    }
    const filtered = opts.datasets.length > 0 || opts.findings.length > 0;
    S.view = { out, mode, extra, text, results, reordered, query: q, kres, filtered, heat: null, run: ++S.heatRun };
    renderView();
  } catch (e) {
    console.error(e);
    S.view = { failure: (e && e.message) || String(e) };
    renderView();
  } finally {
    btn.disabled = false;
    btn.innerHTML = T("search");
    if (window.simirad) window.simirad.searches++;
  }
}

const kwMode = () => (document.querySelector('input[name="sr-kw-mode"]:checked') || {}).value || "all";

// app.SimiRadService.run_keyword: archived exams whose labels or report name the query's findings. With an image,
// the image-type check runs and the matches are ranked by similarity within each evidence group (no threshold).
async function runKeyword(text, q, opts, mode) {
  const kw = await ensureKeywords();
  const query = K.parseQuery(text, kw.data);
  const none = (out) => ({ out, kres: { query, mode: query.mode || mode, matches: [], counts: {} } });
  if (!query.include.length) return none({ status: "no_concept" });
  let ts = NaN, sim = null;
  if (q) {
    const all = S.archive.scoresAll(q.embedding);
    const g = E.typeRefusal(S.archive, q.embedding, all);
    if (g.refusal) return none(g.refusal);
    ts = g.ts;
    sim = all;
  }
  const kres = kw.search(query, mode, S.archive.filterMask(opts.datasets, opts.findings), sim);
  if (!kres.matches.length) return { out: { status: "no_match", ts }, kres };
  const top = kres.matches.slice(0, Math.min(kres.matches.length, opts.diversified ? Math.max(5 * opts.k, 50) : opts.k));
  const res = top.map((m) => ({ id: m.row, score: sim ? sim[m.row] : NaN, tier: m.tier, matched: m.n, evidence: m.evidence }));
  const plain = res.slice(0, opts.k);
  const kept = opts.diversified ? E.diversify(S.archive, res, opts.k) : plain;
  const keptIds = new Set(kept.map((r) => r.id));
  const leftOut = plain.filter((r) => !keptIds.has(r.id)).length;
  const message = leftOut ? [[leftOut === 1 ? "kw_left_out_one" : "kw_left_out_many", { m: leftOut }]] : [];
  return { out: { status: "ok", ts, results: E.rankRows(kept), message, leftOut }, kres };
}

// app.keyword_reports_first: exams with a report first within each evidence group (tier, matched findings)
function keywordReportsFirst(results) {
  const key = (r) => [r.tier === "definite" ? 0 : 1, -r.matched, S.archive.hasReport(r.id) ? 0 : 1];
  const out = results.map((r, j) => [key(r), j, r])
    .sort((x, y) => x[0][0] - y[0][0] || x[0][1] - y[0][1] || x[0][2] - y[0][2] || x[1] - y[1]).map((e) => e[2]);
  return { results: out, reordered: out.some((r, j) => r !== results[j]) };
}

// ?debug=1: hooks for scripts/agreement tests (src/simirad/webtest.py)
if (params.get("debug") === "1") {
  window.simirad = {
    state: S, searches: 0, queries: 0, ready: () => S.ready, error: () => status.error,
    view: () => {
      const v = S.view;
      if (!v || !v.out) return v ? { status: v.error || "failure" } : null;
      return {
        status: v.out.status, mode: v.mode, ts: v.out.ts, ids: (v.results || []).map((r) => r.id),
        ranks: (v.results || []).map((r) => r.rank), scores: (v.results || []).map((r) => r.score),
        tiers: (v.results || []).map((r) => r.tier || null),
        keyword: v.kres ? { include: v.kres.query.include, exclude: v.kres.query.exclude, mode: v.kres.mode,
          total: v.kres.matches.length, counts: v.kres.counts } : null,
        embedding: v.query && v.query.embedding ? Array.from(v.query.embedding) : null, backend: S.backend,
        summary: $("#sr-summary").innerText, heat: v.heat ? v.heat.map((h) => ({ query: h.query, result: h.result })) : null,
      };
    },
  };
}

// ---------------------------------------------------------------------------------------------- result rendering

function labelsLine(results) {                           // pandas value_counts: by count, then first seen
  const counts = new Map();
  for (const r of results) {
    const l = S.archive.get(r.id, "label");
    counts.set(l, (counts.get(l) || 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([l, n]) => `${esc(l)} x${n}`).join(", ");
}

const isKeyword = (v) => v.mode === "keyword" || v.mode === "keyword_image";
const heatMode = (v) => v.mode === "image" || v.mode === "keyword_image";   // heatmaps need a query image
const scoreKey = (v) => (isKeyword(v) ? "image" : v.mode);

// app.keyword_what: "**pneumonia**", "all of **effusion**, **cardiomegaly** without **pneumothorax**" (as HTML)
function keywordWhat(kres) {
  const q = kres.query, names = (cs) => cs.map((c) => `<strong>${esc(findingName(c))}</strong>`).join(", ");
  let what = q.include.length === 1 ? names(q.include)
    : tr(kres.mode === "any" ? "kw_what_any" : "kw_what_all", { a: raw(names(q.include)) });
  if (q.exclude.length) what += tr("kw_without", { a: raw(names(q.exclude)) });
  return what;
}

// app.keyword_view: the summary of a keyword search that found exams
function keywordSummary(v) {
  const kres = v.kres, q = kres.query, counts = kres.counts, keys = Object.keys(counts);
  const total = (ds) => counts[ds].definite + counts[ds].possible;
  const d = keys.reduce((n, ds) => n + counts[ds].definite, 0), p = keys.reduce((n, ds) => n + counts[ds].possible, 0);
  const parts = [...keys].sort((x, y) => total(y) - total(x)).map((ds) => (counts[ds].possible
    ? tr("kw_source_split", { name: datasetName(ds), n: total(ds), d: counts[ds].definite, p: counts[ds].possible })
    : `${esc(datasetName(ds))} ${num(counts[ds].definite)}`));
  const lines = [
    md(tr("kw_summary", { n: kres.matches.length, what: raw(keywordWhat(kres)), d, p })),
    md(tr("kw_by_source", { s: raw(parts.join(" · ")) })),
    md(tr(v.query ? "kw_order_image" : "kw_order_plain") + (kres.mode === "any" && q.include.length > 1 ? " " + tr("kw_order_any") : "")),
  ];
  const notes = q.unused.length ? [tr("kw_unused", { w: q.unused.join(", ") })] : [];
  const noReport = keys.filter((ds) => !S.keywords.reportDatasets.has(ds)).sort().map(datasetName);
  if (noReport.length) notes.push(tr("kw_no_report", { s: noReport.join(", ") }));
  if (v.reordered) notes.push(tr("kw_reordered"));
  if (v.out.message.length) notes.push(message(v.out.message));
  notes.push(tr("kw_definitions"));
  return lines.join("<br>") + `<br><em>${md(notes.join(" "))}</em>`;
}

// app.keyword_view: no finding named, nothing found, or the image refused
function keywordMessage(v) {
  const kres = v.kres, q = kres.query;
  if (v.out.status === "no_concept") {
    if (q.exclude.length) return md(tr("kw_only_exclude", { q: q.text }));
    const vocab = S.keywords.data.concepts.map(findingName).join(", ");
    return md(tr("kw_no_concept", { q: q.text, vocab }) + " " + tr("kw_try_model", { label: tr("kw_model_label") }));
  }
  let msg = v.out.status === "unsupported" ? message(v.out.message)
    : tr(v.filtered ? "kw_no_match_filters" : "kw_no_match", { what: raw(keywordWhat(kres)) });
  if (q.unused.length) msg += `<br><em>${tr("kw_unused", { w: q.unused.join(", ") })}</em>`;
  return md(msg);
}

function summaryHtml(v) {
  const heat = $("#sr-heat").checked, grid = S.archive.manifest.heatmap;
  let s = isKeyword(v) ? keywordSummary(v) : plainSummary(v);
  if (heat && !heatMode(v)) {
    s += `<br><em>${T({ region: "heat_not_region", findings: "heat_not_findings" }[v.mode] || "heat_not_text")}</em>`;
  }
  else if (heat && grid.cards > 0 && grid.cards < v.results.length) s += `<br><em>${T("heat_limited", { n: grid.cards })}</em>`;
  return s;
}

function plainSummary(v) {
  const res = v.results;
  const label = tr(`score_${v.mode}`);
  const what = v.mode === "text" || v.mode === "combined" ? tr(`what_${v.mode}`, { q: v.text }) : tr(`what_${v.mode}`);
  const scores = res.map((r) => r.score);
  let s = md(tr("summary", { n: res.length, what: raw(what), label, hi: Math.max(...scores), lo: Math.min(...scores) }));
  s += "<br>" + md(tr("labels_line")) + labelsLine(res);
  if (v.reordered) s += "<br>" + T("reordered");
  let msg = message(v.out.message || []);
  for (const [key] of v.extra) {
    const extra = key === "@text_short" ? esc(S.archive.manifest.text_short[lang()] || S.archive.manifest.text_short.en) : tr(key);
    msg = (msg + " " + extra).trim();
  }
  if (msg) s += `<br><em>${md(msg)}</em>`;
  return s;
}

const tierPill = (t) => `<span class="tier tier-${t}">${esc(tr(`kw_${t}`))}</span>`;

// app.evidence_text: the label, the MeSH tag, or the report clause with the mention marked (reports stay in English)
function evidenceText(e, ds, rep) {
  let out;
  if (e.kind === "report") {
    const clause = String(rep[e.field] || "").slice(e.a, e.b);
    const x = `<span lang="en">${esc(clause.slice(0, e.s))}<mark>${esc(clause.slice(e.s, e.e))}</mark>${esc(clause.slice(e.e))}</span>`;
    const sec = e.field === "findings" || e.field === "impression" ? tr(`sec_${e.field}`).toLowerCase() : tr("kw_sec_report");
    out = tr("kw_ev_report", { sec, x: raw(x) });
  } else if (e.kind === "mesh") {
    out = tr("kw_ev_mesh", { x: raw(`<span lang="en">${esc(e.detail)}</span>`) });
  } else {
    out = tr("kw_ev_label", { src: datasetName(ds), x: raw(`<span lang="en">${esc(e.detail)}</span>`) });
  }
  if (e.status !== "positive") out += ` (${esc(tr(e.kind === "mesh" ? "kw_borderline" : `kw_status_${e.status}`))})`;
  return out;
}

// app.evidence_html: "Why it matched", up to two pieces of evidence per matched finding
function evidenceHtml(evidence, ds, rep, perFinding = 2) {
  const items = Object.entries(evidence || {}).flatMap(([c, evs]) => evs.slice(0, perFinding).map((e) =>
    `<li>${tierPill(e.tier)} <b>${esc(findingName(c))}</b>: ${evidenceText(e, ds, rep)}</li>`));
  return items.length ? `<div class="why"><div class="why-title">${T("kw_why")}</div><ul>${items.join("")}</ul></div>` : "";
}

function viewName(i) {
  const v = S.archive.get(i, "view");
  return v === "frontal" || v === "lateral" ? tr(`view_${v}`) : "";
}

function altText(r) {                                     // app._alt
  const v = S.archive.get(r.id, "view");
  const view = v === "frontal" || v === "lateral" ? tr(`alt_view_${v}`) : "";
  let alt = tr("alt_exam", { n: r.rank, view, ds: datasetName(S.archive.get(r.id, "dataset")) });
  const f = S.archive.get(r.id, "finding_labels");
  if (f) alt += tr("alt_findings", { f: findingsText(f) });
  return alt;
}

const REPORT_FIELDS = [["indication", "sec_indication"], ["comparison", "sec_comparison"], ["findings", "sec_findings"], ["impression", "sec_impression"]];

function cardHtml(r, i, v) {                             // app.render_cards
  const a = S.archive, id = r.id, get = (c) => a.get(id, c);
  const bits = [`#${r.rank}`];
  if (r.tier) bits.push(tierPill(r.tier));                 // keyword search: definite / possible
  if (!Number.isNaN(r.score)) bits.push(`${esc(tr(`score_${scoreKey(v)}`))} ${dec(r.score, 3)}`);
  const head = [...bits, esc(datasetName(get("dataset")))].join(" &middot; ");
  const metaBits = [get("institution") + (get("country") ? `, ${get("country")}` : ""), viewName(id),
    `${get("sex")} ${get("age")}`.trim(), get("study_id") ? tr("study", { id: get("study_id") }) : ""].filter((b) => b);
  const rep = r.report || {};
  let sections = REPORT_FIELDS.filter(([key]) => rep[key]).map(([key, title]) => `<p><b>${tr(title)}:</b> ${esc(rep[key])}</p>`);
  if (!sections.length && rep.report) sections = [`<p>${esc(rep.report).replace(/\n/g, "<br>")}</p>`];
  const report = sections.length ? `<div class="note">${T("report_note")}</div><div class="report" lang="en">${sections.join("")}</div>`
    : `<p class="noreport">${T("no_report")}</p>`;
  let labels = get("label") ? `<span class="pill">${esc(get("label"))}</span>` : "";
  if (get("finding_labels")) labels += tr("card_findings", { f: findingsText(get("finding_labels")) });
  if (get("mesh")) labels += ` &middot; MeSH: ${esc(get("mesh"))}`;
  const alt = esc(altText(r));
  const heat = $("#sr-heat").checked && heatMode(v) && v.heat && v.heat[i];
  let media;
  if (heat) {
    media = `<div class="media heat"><div class="pair"><figure><figcaption>${T("this_exam")}</figcaption>`
      + `<div class="shot" data-heat-result="${i}"></div></figure><figure><figcaption>${T("your_query")}</figcaption>`
      + `<div class="shot" data-heat-query="${i}"></div></figure></div><div class="meta">${T("heat_caption")}</div></div>`;
  } else {
    let mark = "";
    if (v.mode === "region" && r.window) mark = `<span class="boxmark" data-window="${r.window.join(",")}"></span>`;
    media = `<div class="media"><div class="shot"><img src="${esc(a.thumbUrl(id))}" alt="${alt}" crossorigin="anonymous" loading="lazy">${mark}</div></div>`;
  }
  return `<article class="card" aria-label="${esc(tr("result_aria", { n: r.rank }))}">${media}`
    + `<div class="body"><div class="head">${head}</div><div class="meta">${esc(metaBits.join(" · "))}</div>`
    + `${r.evidence ? evidenceHtml(r.evidence, get("dataset"), rep) : ""}${report}`
    + `<div class="labels">${labels}</div></div></article>`;
}

function renderView() {
  const v = S.view, sum = $("#sr-summary"), cards = $("#sr-cards");
  $("#sr-viewer").hidden = true;
  $("#sr-table-box").hidden = true;
  cards.innerHTML = "";
  if (!v) { sum.innerHTML = `<div class="empty">${T("empty_state")}</div>`; return; }
  if (v.error) { sum.innerHTML = `<div class="refusal" role="alert">${T(v.error)}</div>`; return; }
  if (v.failure) { sum.innerHTML = `<div class="refusal" role="alert">${esc(v.failure)}</div>`; return; }
  if (v.out.status !== "ok") {
    sum.innerHTML = `<div class="refusal">${v.kres ? keywordMessage(v) : md(message(v.out.message))}</div>`;
    return;
  }
  sum.innerHTML = summaryHtml(v);
  cards.innerHTML = `<div class="results">${v.results.map((r, i) => cardHtml(r, i, v)).join("")}</div>`;
  placeBoxes();
  if (v.heat && $("#sr-heat").checked && heatMode(v)) paintHeat(v);
  renderGallery(v);
  renderTable(v);
  if ($("#sr-heat").checked && heatMode(v) && !v.heat && !v.heatBusy) computeHeat(v);
}

function placeBoxes() {                                   // region search: outline the matched window on each result
  document.querySelectorAll(".boxmark").forEach((el) => {
    const img = el.previousElementSibling;
    const place = () => {
      const [r0, r1, c0, c1] = el.dataset.window.split(",").map(Number);
      const w = img.naturalWidth, h = img.naturalHeight;
      if (!w || !h) return;
      const [x0, y0, x1, y1] = E.cellsToBox([r0, r1, c0, c1], w, h);
      Object.assign(el.style, { left: `${(100 * x0) / w}%`, top: `${(100 * y0) / h}%`, width: `${(100 * (x1 - x0)) / w}%`, height: `${(100 * (y1 - y0)) / h}%` });
    };
    if (img.complete) place(); else img.addEventListener("load", place, { once: true });
  });
}

function renderGallery(v) {
  $("#sr-viewer").hidden = false;
  $("#sr-gallery").innerHTML = v.results.map((r) => `<figure><img src="${esc(S.archive.thumbUrl(r.id))}" alt="${esc(altText(r))}" crossorigin="anonymous" loading="lazy">`
    + `<figcaption>#${r.rank} ${r.tier && Number.isNaN(r.score) ? esc(tr(`kw_${r.tier}`)) : dec(r.score, 3)}`
    + ` · ${esc(S.archive.get(r.id, "label"))}</figcaption></figure>`).join("");
}

function renderTable(v) {
  const cols = UI.table_columns;
  $("#sr-table-box").hidden = false;
  const cell = (r, c) => (c === "rank" ? r.rank : c === "score" ? (Number.isNaN(r.score) ? "" : r.score.toFixed(4))
    : S.archive.get(r.id, c));
  $("#sr-table").innerHTML = `<thead><tr>${cols.map((c) => `<th scope="col">${esc(c)}</th>`).join("")}</tr></thead><tbody>`
    + v.results.map((r) => `<tr>${cols.map((c) => `<td>${esc(cell(r, c))}</td>`).join("")}</tr>`).join("") + "</tbody>";
}

// ------------------------------------------------------------------------------------------------------ heatmaps

function renderHeatInfo() {
  if (!S.archive) return;
  const h = S.archive.manifest.heatmap;
  const passes = 1 + h.cards + h.grid * h.grid * (1 + h.cards);
  const s = S.passMs ? Math.max(5, Math.round((passes * S.passMs) / 1000 / 5) * 5) : "?";
  $("#sr-heat-info").innerHTML = T("heat_note") + T("web_heat_time", { n: h.cards, passes, s });
}

async function computeHeat(v) {
  const h = S.archive.manifest.heatmap, run = v.run;
  const n = Math.min(h.cards, v.results.length);
  if (!n || !v.query) return;
  v.heatBusy = true;
  const bar = $("#sr-heat-bar"), box = $("#sr-heat-progress"), txt = $("#sr-heat-text");
  box.hidden = false;
  const step = (done, total) => { bar.value = done / total; txt.innerHTML = T("web_heat_progress", { done, total }); };
  try {
    const squares = await Promise.all(v.results.slice(0, n).map((r) => E.loadSquare(S.archive, r.id)));
    const batch = S.backend === "webgpu" ? 5 : 1;
    const maps = await E.explain(S.models, v.query.square, squares, h.grid, batch, step, () => S.heatRun !== run || S.view !== v);
    v.heat = maps;
    if (S.view === v) renderView();
  } catch (e) {
    if (e.message !== "cancelled") console.error(e);
  } finally {
    v.heatBusy = false;
    if (S.view === v || S.heatRun !== run) box.hidden = true;
  }
}

// explain.heat_to_image + overlay: grid map -> bilinear to the 224 square -> crop the letterbox -> bilinear to the
// shown image -> turbo colours blended with alpha 0.6 * heat (cold regions stay transparent)
function resizeBilinear(src, sw, sh, dw, dh) {          // torch interpolate(mode="bilinear", align_corners=False)
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    let sy = (y + 0.5) * (sh / dh) - 0.5;
    if (sy < 0) sy = 0;
    const y0 = Math.min(Math.floor(sy), sh - 1), y1 = Math.min(y0 + 1, sh - 1), fy = sy - y0;
    for (let x = 0; x < dw; x++) {
      let sx = (x + 0.5) * (sw / dw) - 0.5;
      if (sx < 0) sx = 0;
      const x0 = Math.min(Math.floor(sx), sw - 1), x1 = Math.min(x0 + 1, sw - 1), fx = sx - x0;
      out[y * dw + x] = (1 - fy) * ((1 - fx) * src[y0 * sw + x0] + fx * src[y0 * sw + x1])
        + fy * ((1 - fx) * src[y1 * sw + x0] + fx * src[y1 * sw + x1]);
    }
  }
  return out;
}

function overlayCanvas(source, map, grid) {
  const w = source.width, h = source.height;
  const ctxIn = source.getContext("2d", { willReadFrequently: true });
  const base = ctxIn.getImageData(0, 0, w, h);
  const up = resizeBilinear(Float32Array.from(map), grid, grid, E.SIZE, E.SIZE);
  const g = E.geometry(w, h, E.SIZE);
  const crop = new Float32Array(g.nw * g.nh);
  for (let y = 0; y < g.nh; y++) for (let x = 0; x < g.nw; x++) crop[y * g.nw + x] = up[(g.oy + y) * E.SIZE + g.ox + x];
  const heat = resizeBilinear(crop, g.nw, g.nh, w, h);
  const out = new ImageData(w, h), lut = UI.turbo;
  for (let i = 0; i < w * h; i++) {
    const v = Math.min(1, Math.max(0, heat[i])), a = 0.6 * v, c = lut[Math.min(255, Math.floor(v * 256))];
    for (let k = 0; k < 3; k++) {
      const b = base.data[4 * i + k] / 255;
      out.data[4 * i + k] = Math.trunc(Math.min(1, Math.max(0, (1 - a) * b + a * c[k])) * 255);
    }
    out.data[4 * i + 3] = 255;
  }
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  c.getContext("2d").putImageData(out, 0, 0);
  return c;
}

function imageToCanvas(img) {
  const c = document.createElement("canvas");
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  c.getContext("2d", { willReadFrequently: true }).drawImage(img, 0, 0);
  return c;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image " + url));
    img.src = url;
  });
}

async function paintHeat(v) {
  const grid = S.archive.manifest.heatmap.grid;
  const q = v.query.display || (v.query.display = displayCanvas(v.query));
  for (let i = 0; i < v.heat.length; i++) {
    const r = v.results[i], alt = altText(r);
    const resEl = document.querySelector(`[data-heat-result="${i}"]`), qEl = document.querySelector(`[data-heat-query="${i}"]`);
    if (!resEl || !qEl) continue;
    try {
      const thumb = imageToCanvas(await loadImage(S.archive.thumbUrl(r.id)));
      const rc = overlayCanvas(thumb, v.heat[i].result, grid);
      rc.setAttribute("role", "img");
      rc.setAttribute("aria-label", alt + tr("alt_heat"));
      resEl.replaceChildren(rc);
    } catch (e) { console.error(e); }
    const qc = overlayCanvas(q, v.heat[i].query, grid);
    qc.setAttribute("role", "img");
    qc.setAttribute("aria-label", tr("alt_query_heat", { n: r.rank }));
    qEl.replaceChildren(qc);
  }
}

// --------------------------------------------------------------------------------------------------------- about

function renderAbout() {                                  // app.SimiRadService.describe, for the browser
  const a = S.archive, m = a.manifest, g = m.guard;
  const ds = a.datasets();
  const rows = ds.sort((x, y) => m.datasets[y].n - m.datasets[x].n)
    .map((d) => `<tr><td>${esc(datasetName(d))}</td><td>${esc(m.datasets[d].institution)}</td><td>${num(m.datasets[d].n)}</td></tr>`).join("");
  const head = tr("about_table").split("|").map((c) => c.trim()).filter((c) => c);
  const sims = Object.entries(g.sim_thresholds).sort(([x], [y]) => (x < y ? -1 : 1))
    .map(([d, t]) => `${datasetName(d)} ${dec(t, 3)}`).join(", ");
  const parts = Object.values(g.agreement || {}).map((x) => String(x).split("/").map(Number));
  const checked = parts.reduce((s, [, n]) => s + (n || 0), 0), same = parts.reduce((s, [k]) => s + (k || 0), 0);
  let html = `<p>${T("about_archive", { n: num(a.n), s: ds.length, r: num(m.n_reports || 0) })}</p>`
    + `<table><thead><tr>${head.map((c) => `<th scope="col">${esc(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`
    + `<p>${T("about_guard", { types: supportedTypes(), thr: g.type_threshold, k: g.k, sims, alpha: g.alpha })}`
    + (checked ? " " + T("web_about_guard", { delta: dec(g.delta, 5), same: num(same), n: num(checked) })
      + (same < checked ? " " + T("web_about_guard_diff") : "") : "") + "</p>"
    + `<p>${T("web_about_model", { v: E.ORT_VERSION, dim: m.dim, n: num(a.n) })}</p>`
    + `<p>${T("about_hosted")}</p>`;
  if (m.agreement_note) html += `<p>${md(esc(m.agreement_note[lang()] || m.agreement_note.en))}</p>`;
  $("#sr-about-body").innerHTML = html;
}

// Embedded in the project page: report the content's height so the frame grows with it (no scrollbar of its own).
if (document.documentElement.dataset.embed === "1" && window.parent !== window) {
  const report = () => window.parent.postMessage(
    { type: "simirad:height", height: Math.ceil(document.body.getBoundingClientRect().height) }, location.origin);
  new ResizeObserver(report).observe(document.body);
}

start();
