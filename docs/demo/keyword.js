// SimiRad web demo: keyword search (src/simirad/keyword.py), ported line by line. No model: the evidence that an
// archived exam has a finding (its labels, MeSH tags and report sentences, negation and uncertainty resolved) is
// computed by the Python app's own code and shipped as keywords.json (simirad.web.keyword_data); this module parses
// the query and ranks the matches. scripts/keyword_parity.mjs checks it against keyword.py.

const KINDS = ["label", "mesh", "report"];
const STATUSES = ["positive", "uncertain", "historical"];
const TIERS = ["definite", "possible"];

// keyword.fold: lower case without accents (œ -> oe)
export function fold(text) {
  return String(text).toLowerCase().replace(/œ/g, "oe").replace(/æ/g, "ae").normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
}

// keyword.tokens: hyphens and apostrophes inside words split them ("x-ray", "l'épanchement")
export function tokens(text) {
  return fold(text).replace(/([a-z0-9])[-'\u2019](?=[a-z0-9])/g, "$1 ").match(/[a-z0-9]+|[,;+/&-]/g) || [];
}

// keyword.parse_query: concepts named in the text (longest form first); a negation word excludes the concepts after
// it, up to a scope end; a leading "-" excludes the next concept only. `vocab` is keywords.json.
export function parseQuery(text, vocab) {
  const forms = vocab._forms || (vocab._forms = vocab.forms.map(([f, c]) => [f.split(" "), c]));
  const sets = vocab._sets || (vocab._sets = Object.fromEntries(["neg", "end", "any", "all", "stop"].map((k) => [k, new Set(vocab[k])])));
  const toks = tokens(text);
  const q = { text, include: [], exclude: [], mode: null, unused: [] };
  let neg = false, anyWord = false, allWord = false, i = 0;
  while (i < toks.length) {
    const hit = forms.find(([f]) => f.length <= toks.length - i && f.every((t, j) => toks[i + j] === t));
    if (hit) {
      const [f, c] = hit;
      const target = neg ? q.exclude : q.include;
      if (!target.includes(c)) target.push(c);
      if (neg === "-") neg = false;
      i += f.length;
      continue;
    }
    const t = toks[i];
    if (sets.neg.has(t)) neg = t === "-" ? "-" : true;
    else if (sets.end.has(t)) neg = false;
    else if (sets.any.has(t)) anyWord = true;
    else if (sets.all.has(t)) allWord = true;
    else if (!sets.stop.has(t) && !q.unused.includes(t)) q.unused.push(t);
    i += 1;
  }
  q.include = q.include.filter((c) => !q.exclude.includes(c));
  q.mode = anyWord && !allWord ? "any" : allWord && !anyWord ? "all" : null;
  return q;
}

function decode(item, fields) {
  const [kind, status] = item;
  const e = { kind: KINDS[kind], status: STATUSES[status] };
  if (kind === 2) Object.assign(e, { field: fields[item[2]], a: item[3], b: item[4], s: item[5], e: item[6] });
  else e.detail = item[2];
  e.tier = e.status === "positive" ? "definite" : "possible";
  return e;
}

const tierOf = (evs) => (evs.some((e) => e.tier === "definite") ? "definite" : "possible");

// keyword.KeywordIndex over keywords.json; `datasets[i]` is image i's source, `frontal[i]` 1 for a frontal view.
export class KeywordIndex {
  constructor(data, { datasets, frontal }) {
    this.data = data;
    this.datasets = datasets;
    this.frontal = frontal;
    this.cache = new Map();
    this.reportDatasets = new Set(data.report_datasets);
  }

  // row -> evidence for `concept` (definite first)
  evidence(concept) {
    if (!this.cache.has(concept)) {
      const m = new Map();
      for (const [row, items] of this.data.evidence[concept] || []) m.set(row, items.map((it) => decode(it, this.data.fields)));
      this.cache.set(concept, m);
    }
    return this.cache.get(concept);
  }

  // keyword.KeywordIndex.search: `mode` "all" or "any" (the query's own and/or wins); `mask` (1 = allowed) and
  // `similarity` (per archive image) are optional
  search(query, mode = "all", mask = null, similarity = null) {
    mode = query.mode || mode || "all";
    if (!query.include.length) return { query, mode, matches: [], counts: {} };
    const per = query.include.map((c) => this.evidence(c));
    let rows = new Set(per[0].keys());
    for (const p of per.slice(1)) {
      rows = mode === "any" ? new Set([...rows, ...p.keys()]) : new Set([...rows].filter((r) => p.has(r)));
    }
    for (const c of query.exclude) for (const r of this.evidence(c).keys()) rows.delete(r);
    if (mask) rows = new Set([...rows].filter((r) => mask[r]));
    const matches = [];
    for (const r of [...rows].sort((a, b) => a - b)) {
      const got = {};
      query.include.forEach((c, j) => { if (per[j].has(r)) got[c] = per[j].get(r); });
      const tiers = Object.values(got).map(tierOf);
      const tier = mode === "any" ? (tiers.includes("definite") ? "definite" : "possible")
        : (tiers.includes("possible") ? "possible" : "definite");
      matches.push({ row: r, tier, n: tiers.length, evidence: got });
    }
    const counts = {};
    for (const m of matches) {
      const ds = String(this.datasets[m.row]);
      counts[ds] = counts[ds] || { definite: 0, possible: 0 };
      counts[ds][m.tier] += 1;
    }
    return { query, mode, matches: rank(matches, this.datasets, similarity, this.frontal), counts };
  }
}

function cmp(a, b) {                                      // Python tuple order
  for (let i = 0; i < a.length; i++) {
    if (a[i] < b[i]) return -1;
    if (a[i] > b[i]) return 1;
  }
  return 0;
}

// keyword.rank: definite before possible, more matched findings first; then by similarity (descending) when given,
// else alternating between sources (alphabetical; within a source frontal views first, then row order)
export function rank(matches, datasets, similarity = null, frontal = null) {
  const group = (m) => [TIERS.indexOf(m.tier), -m.n];
  if (similarity) {
    return [...matches].sort((x, y) => cmp([...group(x), -similarity[x.row], x.row], [...group(y), -similarity[y.row], y.row]));
  }
  const seen = new Map(), keyed = [];
  const order = [...matches].sort((x, y) => cmp([frontal && frontal[x.row] ? 0 : 1, x.row], [frontal && frontal[y.row] ? 0 : 1, y.row]));
  for (const m of order) {
    const ds = String(datasets[m.row]);
    const g = JSON.stringify([...group(m), ds]);
    const pos = seen.get(g) || 0;
    seen.set(g, pos + 1);
    keyed.push([[...group(m), pos, ds, m.row], m]);
  }
  return keyed.sort((x, y) => cmp(x[0], y[0])).map(([, m]) => m);
}
