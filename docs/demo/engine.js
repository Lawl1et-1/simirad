// SimiRad web demo: data loading, the models, and the search logic of the Python app (src/simirad/guard.py,
// index.py, region.py, textsearch.py, explain.py), ported line by line. Nothing the visitor uploads leaves the
// browser: images are decoded, embedded and searched here; only the public archive is downloaded.

import { decodeImage, decodePng } from "./decode.js";
import { SIZE, pixels, normalize, letterbox, geometry, findingsPixels } from "./preprocess.js";
import { loadTokenizer, queryIds, tokenizerReady } from "./tokenizer.js";

export const ORT_VERSION = "1.31.1";
const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
export const DEFAULT_ASSETS = "https://huggingface.co/datasets/Lawl1et-1/simirad-archive/resolve/main/web/";
const GRID = 7;

// ------------------------------------------------------------------------------------------- downloads and cache

let cacheName = null;

async function openCache() {
  try {
    return cacheName && "caches" in self ? await caches.open(cacheName) : null;
  } catch {
    return null;                                       // private browsing or storage disabled: download each time
  }
}

// Fetch a file once and keep it in Cache Storage under its stable URL (Hugging Face redirects to signed CDN URLs,
// which the HTTP cache cannot reuse). onProgress(loadedBytes) is called while downloading.
export async function cachedBytes(url, onProgress = () => {}) {
  const cache = await openCache();
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onProgress(buf.byteLength, true);
      return buf;
    }
  }
  const res = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} (${url})`);
  let buf;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    const parts = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      loaded += value.byteLength;
      onProgress(loaded, false);
    }
    const all = new Uint8Array(loaded);
    let off = 0;
    for (const p of parts) { all.set(p, off); off += p.byteLength; }
    buf = all.buffer;
  } else {
    buf = await res.arrayBuffer();
    onProgress(buf.byteLength, false);
  }
  if (cache) {
    try { await cache.put(url, new Response(buf.slice(0))); } catch { /* quota: keep going without cache */ }
  }
  return buf;
}

async function dropOldCaches() {
  if (!("caches" in self)) return;
  try {
    for (const name of await caches.keys()) if (name.startsWith("simirad-") && name !== cacheName) await caches.delete(name);
  } catch { /* ignore */ }
}

// ------------------------------------------------------------------------------------------------------- archive

export class Archive {
  constructor(base, manifest, meta, embeddings) {
    this.base = base;
    this.manifest = manifest;
    this.n = meta.n;
    this.dim = manifest.dim;
    this.cols = meta.columns;
    this.emb = embeddings;                               // Float32Array n * dim
    this.reports = new Map();
    this.regionData = null;
  }

  get(i, col) {
    const c = this.cols[col];
    if (c === undefined) return "";
    return Array.isArray(c) ? c[i] : c.values[c.codes[i]];
  }

  hasReport(i) {
    return this.cols.has_report[i] === 1;
  }

  datasets() {
    return Object.keys(this.manifest.datasets).sort();
  }

  url(path) {
    return new URL(path, this.base).href;
  }

  thumbUrl(i) {
    return this.url(`thumbs/${String(Math.floor(i / 1000)).padStart(2, "0")}/${i}.jpg`);
  }

  squareUrl(i) {
    return this.url(`squares/${String(Math.floor(i / 1000)).padStart(2, "0")}/${i}.png`);
  }

  async report(i) {
    const shard = Math.floor(i / 1000);
    if (!this.reports.has(shard)) {
      const p = fetch(this.url(`reports/${String(shard).padStart(2, "0")}.json`)).then((r) => {
        if (!r.ok) throw new Error(r.statusText);
        return r.json();
      });
      this.reports.set(shard, p);
      p.catch(() => this.reports.delete(shard));
    }
    return (await this.reports.get(shard))[String(i)] || {};
  }

  dot(i, q) {
    const e = this.emb, o = i * this.dim;
    let s = 0;
    for (let j = 0; j < this.dim; j++) s += e[o + j] * q[j];
    return s;
  }

  scoresAll(q) {
    const out = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) out[i] = this.dot(i, q);
    return out;
  }

  // index.filter_mask: null when there is no filter
  filterMask(datasets, findings) {
    if (!(datasets && datasets.length) && !(findings && findings.length)) return null;
    const mask = new Uint8Array(this.n).fill(1);
    const ds = new Set(datasets || []);
    for (let i = 0; i < this.n; i++) {
      if (ds.size && !ds.has(this.get(i, "dataset"))) { mask[i] = 0; continue; }
      if (findings && findings.length) {
        const own = splitFindings(this.get(i, "finding_labels"));
        if (!findings.some((f) => own.includes(f))) mask[i] = 0;
      }
    }
    return mask;
  }
}

export function splitFindings(joined) {
  return (joined || "").split("; ").filter((f) => f);
}

// indices sorted by score (descending; ties by index, like a stable argsort of -scores)
function ranked(scores, ids) {
  const a = ids ? Array.from(ids) : Array.from({ length: scores.length }, (_, i) => i);
  a.sort((x, y) => scores[y] - scores[x] || x - y);
  return a;
}

// ---------------------------------------------------------------------------------------------------------- guard

// guard.diversify: best result per patient (else study, else image), no near-duplicates (cosine >= 0.995).
export function diversify(archive, rows, k, dup = 0.995) {
  const kept = [], seen = new Set(), vecs = [];
  for (const r of rows) {
    const i = r.id;
    const g = ["patient_id", "study_id", "item_id"].map((c) => archive.get(i, c)).find((v) => v) || `#${i}`;
    if (seen.has(g)) continue;
    const o = i * archive.dim;
    if (vecs.length && Math.max(...vecs.map((u) => dotRows(archive, o, u))) >= dup) continue;
    kept.push(r);
    seen.add(g);
    vecs.push(o);
    if (kept.length === k) break;
  }
  return kept;
}

function dotRows(archive, a, b) {
  const e = archive.emb;
  let s = 0;
  for (let j = 0; j < archive.dim; j++) s += e[a + j] * e[b + j];
  return s;
}

function typeScore(archive, scoresAll, k) {
  const top = ranked(scoresAll).slice(0, k);
  return top.reduce((s, i) => s + scoresAll[i], 0) / top.length;
}

function simThreshold(guard, ds) {
  const t = guard.sim_thresholds;
  return ds in t ? t[ds] : Math.max(...Object.values(t));
}

export function typeRefusal(archive, q, scoresAll) {
  const g = archive.manifest.guard;
  const ts = typeScore(archive, scoresAll, g.k);
  if (ts >= g.type_threshold) return { ts, refusal: null };
  return { ts, refusal: { status: "unsupported", ts, message: [["unsupported", { k: g.k, ts, thr: g.type_threshold, types: "@types" }]] } };
}

// guard.guarded_search (+ index.search)
export function imageSearch(archive, q, { k = 5, datasets = [], findings = [], diversified = true } = {}) {
  const g = archive.manifest.guard;
  const all = archive.scoresAll(q);
  const { ts, refusal } = typeRefusal(archive, q, all);
  if (refusal) return refusal;
  const nCand = diversified ? Math.min(archive.n, Math.max(5 * k, 50)) : k;
  const mask = archive.filterMask(datasets, findings);
  const ids = mask ? Array.from({ length: archive.n }, (_, i) => i).filter((i) => mask[i]) : null;
  const res = ranked(all, ids).slice(0, nCand).map((id) => ({ id, score: all[id] }));
  if (!res.length) return { status: "no_match", ts, message: [["no_match_filters", {}]] };
  const above = res.map((r) => r.score >= simThreshold(g, archive.get(r.id, "dataset")));
  const keepAll = res.filter((_, j) => above[j]);
  if (!keepAll.length) {
    const top = res[0], ds = archive.get(top.id, "dataset");
    return { status: "no_match", ts, best: top.score, message: [["no_match_threshold", { s: top.score, thr: simThreshold(g, ds), ds }]] };
  }
  const plain = res.slice(0, k);
  const plainAbove = new Set(plain.filter((_, j) => above[j]).map((r) => r.id));
  const hidden = plain.length - plainAbove.size;
  const keep = diversified ? diversify(archive, keepAll, k) : keepAll.slice(0, k);
  const keepIds = new Set(keep.map((r) => r.id));
  const leftOut = [...plainAbove].filter((i) => !keepIds.has(i)).length;
  const plainIds = new Set(plain.map((r) => r.id));
  const continued = keep.filter((r) => !plainIds.has(r.id)).length;
  const n = plain.length, message = [];
  if (hidden) message.push([hidden === 1 ? "hidden_one" : "hidden_many", { h: hidden, n }]);
  if (leftOut) message.push(...leftOutMessage(leftOut, n, continued));
  return { status: "ok", ts, best: res[0].score, results: rankRows(keep), message, leftOut };
}

// projected.projected_search: the "same findings" ranking. q: BiomedCLIP embedding (image-type check and the
// similarity threshold, applied per archive on the best visual match, as calibrated); qf: unit vector in the
// projection space (RAD-DINO + head); archive.proj: the projected archive [n * pdim]. Scores: projected cosine.
export function findingsSearch(archive, q, qf, { k = 5, datasets = [], findings = [], diversified = true } = {}) {
  const g = archive.manifest.guard;
  const all = archive.scoresAll(q);
  const { ts, refusal } = typeRefusal(archive, q, all);
  if (refusal) return refusal;
  const mask = archive.filterMask(datasets, findings);
  let cand = Array.from({ length: archive.n }, (_, i) => i);
  if (mask) cand = cand.filter((i) => mask[i]);
  if (!cand.length) return { status: "no_match", ts, message: [["no_match_filters", {}]] };
  const best = new Map();                                // dataset -> best visual similarity among the candidates
  for (const i of cand) {
    const ds = archive.get(i, "dataset");
    if (!best.has(ds) || all[i] > best.get(ds)) best.set(ds, all[i]);
  }
  const dsSorted = [...best.keys()].sort();
  const passed = new Set(dsSorted.filter((ds) => best.get(ds) >= simThreshold(g, ds)));
  let gated = dsSorted.filter((ds) => !passed.has(ds));
  if (!passed.size) {
    const top = dsSorted.reduce((a, b) => (best.get(b) > best.get(a) ? b : a));
    return { status: "no_match", ts, best: best.get(top), message: [["no_match_threshold", { s: best.get(top), thr: simThreshold(g, top), ds: top }]] };
  }
  const proj = projScores(archive, qf, cand);
  if (gated.length) {                                    // mentioned only when one of their exams would rank in the top k
    const topDs = new Set(ranked(proj, cand).slice(0, k).map((i) => archive.get(i, "dataset")));
    gated = gated.filter((ds) => topDs.has(ds));
  }
  const kept = cand.filter((i) => passed.has(archive.get(i, "dataset")));
  const nCand = diversified ? Math.min(kept.length, Math.max(5 * k, 50)) : k;
  const res = ranked(proj, kept).slice(0, nCand).map((id) => ({ id, score: proj[id] }));
  const plain = res.slice(0, k);
  const keep = diversified ? diversify(archive, res, k) : plain;
  const keepIds = new Set(keep.map((r) => r.id)), plainIds = new Set(plain.map((r) => r.id));
  const leftOut = plain.filter((r) => !keepIds.has(r.id)).length;
  const continued = keep.filter((r) => !plainIds.has(r.id)).length;
  const message = [];
  if (gated.length) message.push([gated.length === 1 ? "gated_one" : "gated_many", { dsList: gated }]);
  if (leftOut) message.push(...leftOutMessage(leftOut, plain.length, continued));
  return { status: "ok", ts, best: res[0].score, results: rankRows(keep), message, leftOut };
}

// projected cosine of the candidates (a sparse Float64Array indexed by archive row)
function projScores(archive, qf, cand) {
  const p = archive.proj, d = archive.projDim, out = new Float64Array(archive.n);
  for (const i of cand) {
    let s = 0;
    const o = i * d;
    for (let j = 0; j < d; j++) s += p[o + j] * qf[j];
    out[i] = s;
  }
  return out;
}

function leftOutMessage(m, n, continued) {
  return [[m === 1 ? "left_out_one" : "left_out_many", { m, n }], [continued ? "continues" : "@period", {}]];
}

export function rankRows(rows) {
  return rows.map((r, j) => ({ ...r, rank: j + 1 }));
}

// --------------------------------------------------------------------------------------------------- region search

// region.box_to_cells: box (x0, y0, x1, y1) in the query's pixels -> inclusive cell ranges (r0, r1, c0, c1)
export function boxToCells(box, width, height, size = SIZE, grid = GRID) {
  const [x0, x1] = [Number(box[0]), Number(box[2])].sort((a, b) => a - b);
  const [y0, y1] = [Number(box[1]), Number(box[3])].sort((a, b) => a - b);
  const g = geometry(width, height, size);
  const s = g.nw / width, cell = size / grid;
  const span = (lo, hi) => {
    const inside = [];
    for (let i = 0; i < grid; i++) if (lo <= (i + 0.5) * cell && (i + 0.5) * cell <= hi) inside.push(i);
    if (!inside.length) {
      const c = Math.trunc(Math.min(grid - 1, Math.max(0, Math.floor(((lo + hi) / 2) / cell))));
      return [c, c];
    }
    return [inside[0], inside[inside.length - 1]];
  };
  const [r0, r1] = span(g.oy + y0 * s, g.oy + y1 * s);
  const [c0, c1] = span(g.ox + x0 * s, g.ox + x1 * s);
  return [r0, r1, c0, c1];
}

// region.cells_to_box
export function cellsToBox(cells, width, height, size = SIZE, grid = GRID) {
  const [r0, r1, c0, c1] = cells;
  const g = geometry(width, height, size);
  const s = g.nw / width, cell = size / grid;
  const x0 = (c0 * cell - g.ox) / s, x1 = ((c1 + 1) * cell - g.ox) / s;
  const y0 = (r0 * cell - g.oy) / s, y1 = ((r1 + 1) * cell - g.oy) / s;
  return [Math.max(0, x0), Math.max(0, y0), Math.min(width, x1), Math.min(height, y1)];
}

export async function loadRegions(archive, onProgress) {
  if (archive.regionData) return archive.regionData;
  const r = archive.manifest.regions;
  const [data, basis] = await Promise.all([
    cachedBytes(archive.url(r.file), (b, c) => onProgress && onProgress("regions", b, c)),
    cachedBytes(archive.url(r.basis)),
  ]);
  archive.regionData = {
    storage: r.storage,
    z: r.storage === "int8" ? new Int8Array(data) : r.storage === "int4" ? new Uint8Array(data) : new Uint16Array(data),
    basis: new Float32Array(basis),                   // [512, D] row-major
    scale: Float32Array.from(r.scale), dims: r.dims, grid: r.grid,
  };
  return archive.regionData;
}

let F16 = null;                                          // float16 bit pattern -> value
function f16Table() {
  if (!F16) {
    F16 = new Float32Array(65536);
    for (let x = 0; x < 65536; x++) {
      const s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, f = x & 0x3ff;
      F16[x] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024);
    }
  }
  return F16;
}

// add cell `cell` of image `img` (values in storage units) to win[0..D)
function addCell(rd, img, cell, win) {
  const D = rd.dims, z = rd.z, g = rd.grid;
  if (rd.storage === "int4") {                          // two values per byte: low nibble first, stored as v + 8
    const o = ((img * g * g + cell) * D) >> 1;
    for (let d = 0, b = o; d < D; d += 2, b++) {
      const v = z[b];
      win[d] += (v & 15) - 8;
      win[d + 1] += (v >> 4) - 8;
    }
  } else if (rd.storage === "int8") {
    const o = (img * g * g + cell) * D;
    for (let d = 0; d < D; d++) win[d] += z[o + d];
  } else {
    const t = f16Table(), o = (img * g * g + cell) * D;
    for (let d = 0; d < D; d++) win[d] += t[z[o + d]];
  }
}

// region.RegionIndex.scores on the compressed features (see web.region_check): best cosine between the query's
// region and each candidate's region shifted by up to one cell. Returns { scores, moves }.
function regionScores(rd, qCells, cells, candidates, n) {
  const { basis, scale, dims: D, grid: g } = rd;
  const [r0, r1, c0, c1] = cells;
  const full = qCells.length / (g * g);
  const q = new Float64Array(full);
  let cnt = 0;
  for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++, cnt++) {
    const o = (r * g + c) * full;
    for (let j = 0; j < full; j++) q[j] += qCells[o + j];
  }
  let nq = 0;
  for (let j = 0; j < full; j++) { q[j] = Math.fround(q[j] / cnt); nq += q[j] * q[j]; }
  nq = Math.max(Math.sqrt(nq), 1e-12);
  const qd = new Float64Array(D);                      // (U_D^T q) * scale
  for (let j = 0; j < full; j++) {
    const v = q[j] / nq;
    for (let d = 0; d < D; d++) qd[d] += v * basis[j * D + d];
  }
  for (let d = 0; d < D; d++) qd[d] *= scale[d];
  const moves = [];
  for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
    if (r0 + dr >= 0 && r1 + dr < g && c0 + dc >= 0 && c1 + dc < g) moves.push([dr, dc]);
  }
  const ids = candidates || Array.from({ length: n }, (_, i) => i);
  const scores = new Float64Array(ids.length), arg = new Int32Array(ids.length);
  const win = new Float64Array(D);
  for (let t = 0; t < ids.length; t++) {
    const img = ids[t];
    let best = -Infinity, bj = 0;
    for (let m = 0; m < moves.length; m++) {
      const [dr, dc] = moves[m];
      win.fill(0);
      for (let r = r0 + dr; r <= r1 + dr; r++) for (let c = c0 + dc; c <= c1 + dc; c++) addCell(rd, img, r * g + c, win);
      let dot = 0, nn = 0;
      for (let d = 0; d < D; d++) { dot += win[d] * qd[d]; const w = win[d] * scale[d]; nn += w * w; }
      const sc = dot / Math.max(Math.sqrt(nn), 1e-12);
      if (sc > best) { best = sc; bj = m; }
    }
    scores[t] = best;
    arg[t] = bj;
  }
  return { scores, moves: Array.from(arg, (j) => moves[j]), ids };
}

// app.SimiRadService.run_region
export function regionSearch(archive, q, qCells, box, size, { k = 5, datasets = [], findings = [], diversified = true } = {}) {
  const all = archive.scoresAll(q);
  const { ts, refusal } = typeRefusal(archive, q, all);
  if (refusal) return refusal;
  const rd = archive.regionData;
  const cells = boxToCells(box, size.width, size.height, SIZE, rd.grid);
  const mask = archive.filterMask(datasets, findings);
  const cand = mask ? Array.from({ length: archive.n }, (_, i) => i).filter((i) => mask[i]) : null;
  if (cand && !cand.length) return { status: "no_match", ts, message: [["no_match_filters", {}]] };
  const { scores, moves, ids } = regionScores(rd, qCells, cells, cand, archive.n);
  const nShow = Math.min(scores.length, diversified ? Math.max(5 * k, 50) : k);
  const order = ranked(scores).slice(0, nShow);
  const res = order.map((t) => ({ id: ids[t], score: scores[t], move: moves[t] }));
  const plain = res.slice(0, k);
  const keep = diversified ? diversify(archive, res, k) : plain;
  const keepIds = new Set(keep.map((r) => r.id)), plainIds = new Set(plain.map((r) => r.id));
  const leftOut = plain.filter((r) => !keepIds.has(r.id)).length;
  const [r0, r1, c0, c1] = cells;
  const out = rankRows(keep).map((r) => ({ ...r, window: [r0 + r.move[0], r1 + r.move[0], c0 + r.move[1], c1 + r.move[1]] }));
  const message = [["region_note", {}]];
  if (leftOut) message.push(...leftOutMessage(leftOut, plain.length, keep.some((r) => !plainIds.has(r.id))));
  return { status: "ok", ts, best: Math.max(...keep.map((r) => r.score)), results: out, message, leftOut, cells };
}

// ----------------------------------------------------------------------------------------------------- text search

function zscore(s) {
  const n = s.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += s[i];
  mean = Math.fround(mean / n);
  let v = 0;
  for (let i = 0; i < n; i++) v += (s[i] - mean) ** 2;
  const sd = Math.max(Math.fround(Math.sqrt(v / n)), 1e-6);
  return Float64Array.from(s, (x) => Math.fround(Math.fround(x - mean) / sd));
}

// app.SimiRadService.run_text: text only, or image + text (z-scored sum). Scores are not calibrated.
export function textSearch(archive, t, q, { weight = 0.5, k = 5, datasets = [], findings = [], diversified = true } = {}) {
  let ts = NaN;
  const mask = archive.filterMask(datasets, findings);
  const cand = mask ? Array.from({ length: archive.n }, (_, i) => i).filter((i) => mask[i])
    : Array.from({ length: archive.n }, (_, i) => i);
  if (!cand.length) return { status: "no_match", ts, message: [["no_match_filters", {}]] };
  const textScores = Float64Array.from(cand, (i) => Math.fround(archive.dot(i, t)));
  let scores = textScores;
  if (q) {
    const all = archive.scoresAll(q);
    const r = typeRefusal(archive, q, all);
    if (r.refusal) return r.refusal;
    ts = r.ts;
    const zi = zscore(Float64Array.from(cand, (i) => Math.fround(all[i]))), zt = zscore(textScores);
    scores = Float64Array.from(zi, (v, j) => Math.fround(Math.fround((1 - weight) * v) + Math.fround(weight * zt[j])));
  }
  const nShow = Math.min(cand.length, diversified ? Math.max(5 * k, 50) : k);
  const order = ranked(scores).slice(0, nShow);
  const res = order.map((j) => ({ id: cand[j], score: scores[j] }));
  const plain = res.slice(0, k);
  const keep = diversified ? diversify(archive, res, k) : plain;
  const keepIds = new Set(keep.map((r) => r.id)), plainIds = new Set(plain.map((r) => r.id));
  const leftOut = plain.filter((r) => !keepIds.has(r.id)).length;
  const message = [["text_note", {}]];
  if (leftOut) message.push(...leftOutMessage(leftOut, plain.length, keep.some((r) => !plainIds.has(r.id))));
  return { status: "ok", ts, best: Math.max(...keep.map((r) => r.score)), results: rankRows(keep), message, leftOut };
}

// app.reports_first_order: exams with a report first, similarity order kept within each group
export function reportsFirst(archive, results) {
  const withR = results.filter((r) => archive.hasReport(r.id)), without = results.filter((r) => !archive.hasReport(r.id));
  const out = [...withR, ...without];
  return { results: out, reordered: out.some((r, j) => r !== results[j]) };
}

// --------------------------------------------------------------------------------------------------------- models

// The models live in a worker (worker.js); calls are queued there one at a time.
export class Models {
  constructor() {
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.pending = new Map();
    this.next = 1;
    this.worker.onmessage = (e) => {
      const p = this.pending.get(e.data.id);
      if (!p) return;
      this.pending.delete(e.data.id);
      if (e.data.error) p.reject(new Error(e.data.error));
      else p.resolve(e.data);
    };
    this.worker.onerror = (e) => {
      for (const p of this.pending.values()) p.reject(new Error(e.message || "worker error"));
      this.pending.clear();
    };
    this.backend = null;
    this.gpu = false;
    this.textLoaded = false;
  }

  call(msg, transfer = []) {
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id }, transfer);
    });
  }

  async init(preferGpu = true) {
    const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const r = await this.call({ op: "init", cdn: ORT_CDN, preferGpu, threads });
    this.gpu = r.gpu;
    this.threads = threads;
    return r.gpu;
  }

  async loadImage(buf, backend) {
    // failGpu: set by ?debug=1&failgpu=1 to test the fallback to WebAssembly (webtest.py)
    await this.call({ op: "load", name: "image", buf, backend, fail: Boolean(this.failGpu && backend === "webgpu") }, [buf]);
    this.backend = backend;
  }

  async loadFindings(buf) {
    await this.call({ op: "load", name: "findings", buf, backend: this.backend }, [buf]);
    this.findingsLoaded = true;
  }

  // RAD-DINO pixels (b * 3 * size * size) -> Float32Array b * 256 (unit vectors in the projection space)
  async embedFindings(px, size, b = 1) {
    return (await this.call({ op: "findings", px, size, b }, [px.buffer])).embedding;
  }

  async loadText(buf) {
    await this.call({ op: "load", name: "text", buf, backend: this.backend }, [buf]);
    this.textLoaded = true;
  }

  // pixels: Float32Array of b * 3 * 224 * 224 -> { embedding: Float32Array b*512, cells: Float32Array b*49*512 }
  embedPixels(px, b = 1, cells = false) {
    return this.call({ op: "image", px, b, cells }, [px.buffer]);
  }

  async embedText(ids) {
    return (await this.call({ op: "text", ids: Array.from(ids) })).embedding;
  }
}

export function cosine(a, b) {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
  return ab / Math.sqrt(aa * bb);
}

// ------------------------------------------------------------------------------------------------------- heatmaps

// explain.mask_cells: cells (flat indices of a grid x grid split) of a 224 px square -> its mean colour
function maskCells(square, cells, grid) {
  const n = SIZE * SIZE, out = square.slice();
  const sum = [0, 0, 0];
  for (let i = 0; i < n; i++) { sum[0] += square[3 * i]; sum[1] += square[3 * i + 1]; sum[2] += square[3 * i + 2]; }
  const fill = sum.map((s) => Math.trunc(s / n));
  const edges = Array.from({ length: grid + 1 }, (_, i) => roundHalfEven((i * SIZE) / grid));
  for (const c of cells) {
    const r = Math.floor(c / grid), q = c % grid;
    for (let y = edges[r]; y < edges[r + 1]; y++) for (let x = edges[q]; x < edges[q + 1]; x++) {
      const o = (y * SIZE + x) * 3;
      out[o] = fill[0]; out[o + 1] = fill[1]; out[o + 2] = fill[2];
    }
  }
  return out;
}

function roundHalfEven(x) {
  const f = Math.floor(x), d = x - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
}

async function occlusionEmbeddings(models, square, grid, batch, onStep) {
  const n = grid * grid, out = [];
  for (let s = 0; s < n; s += batch) {
    const m = Math.min(batch, n - s), px = new Float32Array(m * 3 * SIZE * SIZE);
    for (let j = 0; j < m; j++) px.set(normalize(maskCells(square, [s + j], grid)), j * 3 * SIZE * SIZE);
    const { embedding } = await models.embedPixels(px, m);
    for (let j = 0; j < m; j++) out.push(embedding.slice(j * 512, (j + 1) * 512));
    onStep(m);
  }
  return out;
}

function peakNormalize(map) {
  const peak = Math.max(...map);
  return map.map((v) => (peak > 0 ? v / Math.max(peak, 1e-12) : 0));
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// explain.SimilarityExplainer.explain: occlusion maps on the query and on each result (letterboxed squares).
// Returns [{ query: grid*grid map, result: grid*grid map }] scaled to max 1. onStep(done, total) for progress.
export async function explain(models, querySquare, resultSquares, grid, batch, onStep, isCancelled) {
  const total = 1 + resultSquares.length + grid * grid * (1 + resultSquares.length);
  let done = 0;
  const step = (m) => { done += m; onStep(done, total); if (isCancelled()) throw new Error("cancelled"); };
  const eq = (await models.embedPixels(normalize(querySquare))).embedding.slice(0, 512);
  step(1);
  const er = [];
  for (const sq of resultSquares) { er.push((await models.embedPixels(normalize(sq))).embedding.slice(0, 512)); step(1); }
  const scores = er.map((e) => dot(e, eq));
  const occQ = await occlusionEmbeddings(models, querySquare, grid, batch, step);
  const out = [];
  for (let r = 0; r < resultSquares.length; r++) {
    const qMap = peakNormalize(occQ.map((o) => Math.max(scores[r] - dot(er[r], o), 0)));
    const occR = await occlusionEmbeddings(models, resultSquares[r], grid, batch, step);
    const rMap = peakNormalize(occR.map((o) => Math.max(scores[r] - dot(o, eq), 0)));
    out.push({ query: qMap, result: rMap, score: scores[r] });
  }
  return out;
}

// --------------------------------------------------------------------------------------------------- query input

export async function readQuery(blob) {
  const d = await decodeImage(blob);
  const square = letterbox(d.rgb, d.width, d.height);
  return { ...d, square, pixels: normalize(square) };
}

export async function loadSquare(archive, i) {
  const res = await fetch(archive.squareUrl(i), { mode: "cors", credentials: "omit" });
  if (!res.ok) throw new Error(res.statusText);
  const d = await decodePng(new Uint8Array(await res.arrayBuffer()));
  return d.rgb;                                          // 224 x 224 x 3, exactly what the archive vector embedded
}

// ------------------------------------------------------------------------------------------------------- startup

export async function openArchive(base, onProgress) {
  const manifest = await (await fetch(new URL("manifest.json", base), { cache: "no-store" })).json();
  cacheName = `simirad-${manifest.version}`;
  dropOldCaches();
  const files = manifest.files;
  const progress = (name) => (b, cached) => onProgress(name, b, files[name] ? files[name].bytes : 0, cached);
  const [metaBuf, embBuf] = await Promise.all([
    cachedBytes(new URL("meta.json", base).href, progress("meta.json")),
    cachedBytes(new URL("embeddings.f32.bin", base).href, progress("embeddings.f32.bin")),
  ]);
  const meta = JSON.parse(new TextDecoder().decode(metaBuf));
  return new Archive(base, manifest, meta, new Float32Array(embBuf));
}

export async function ensureTokenizer(archive) {
  if (!tokenizerReady()) await loadTokenizer(archive.url(archive.manifest.vocab), new URL("./text_tables.json", import.meta.url).href);
}

export { queryIds, pixels, letterbox, normalize, geometry, findingsPixels, SIZE };
