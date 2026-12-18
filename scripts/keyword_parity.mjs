// Runs the browser demo's keyword search (docs/demo/keyword.js) on the cases in a JSON file and prints its results,
// which simirad.web.keyword_parity compares with keyword.py. Usage: node scripts/keyword_parity.mjs cases.json
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const K = await import(pathToFileURL(resolve(here, "../docs/demo/keyword.js")).href);
const input = JSON.parse(readFileSync(process.argv[2], "utf8"));
const kw = new K.KeywordIndex(input.data, { datasets: input.datasets, frontal: input.frontal });
const out = input.cases.map((c) => {
  const q = K.parseQuery(c.text, input.data);
  const r = kw.search(q, c.mode || "all", c.mask ? Uint8Array.from(c.mask) : null,
    c.similarity ? Float64Array.from(c.similarity) : null);
  return {
    query: { text: q.text, include: q.include, exclude: q.exclude, mode: q.mode, unused: q.unused },
    mode: r.mode, rows: r.matches.map((m) => m.row), tiers: r.matches.map((m) => m.tier), n: r.matches.map((m) => m.n),
    counts: r.counts,
    evidence: r.matches.slice(0, 20).map((m) => Object.fromEntries(
      Object.entries(m.evidence).map(([c, evs]) => [c, evs.map((e) => [e.kind, e.status])]))),
  };
});
process.stdout.write(JSON.stringify(out));
