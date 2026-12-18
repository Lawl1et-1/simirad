// SimiRad web demo: BiomedCLIP's text tokenizer, exactly as the Python app runs it.
//
// Python: textsearch.prompt_for(text) -> open_clip HFTokenizer: ftfy.fix_text -> html.unescape twice -> strip ->
// whitespace clean -> BertTokenizer (BiomedBERT, uncased: clean text, space around CJK ideographs, strip accents,
// lowercase, split on whitespace and punctuation, WordPiece with [UNK]) -> [CLS] ... [SEP], truncated and padded
// to 256 ids. The character tables (Python's whitespace, ftfy's tables, HTML entities) are generated from Python
// (web.text_tables) into text_tables.json. Not ported: ftfy's mojibake repair (fix_encoding), which only changes
// text that was decoded with the wrong character set somewhere before it was typed in.

export const CONTEXT = 256;
const PAD = 0, UNK = 1, CLS = 2, SEP = 3;
const MAX_WORD = 100;

let VOCAB = null;
let T = null;

export function tokenizerReady() {
  return VOCAB !== null;
}

export async function loadTokenizer(vocabUrl, tablesUrl, fetcher = fetch) {
  const [vocabText, tables] = await Promise.all([
    fetcher(vocabUrl).then((r) => r.text()),
    fetcher(tablesUrl).then((r) => r.json()),
  ]);
  const vocab = new Map();
  vocabText.split(/\r?\n/).forEach((tok, i) => { if (tok.length) vocab.set(tok, i); });
  const num = (o) => new Map(Object.entries(o).map(([k, v]) => [Number(k), v]));
  T = {
    space: new Set(tables.space),
    ligatures: num(tables.ligatures),
    width: num(tables.width),
    control: new Set(tables.control),
    c1: num(tables.c1),
    ftfyEntities: new Map(Object.entries(tables.ftfy_entities)),
    html5: new Map(Object.entries(tables.html5)),
    invalidCharrefs: num(tables.invalid_charrefs),
    invalidCodepoints: new Set(tables.invalid_codepoints),
  };
  VOCAB = vocab;
}

// ------------------------------------------------------------------------------------------------- Python helpers

function pySplit(s) {                                   // str.split(): runs of Python whitespace
  const out = [];
  let cur = "";
  for (const ch of s) {
    if (T.space.has(ch.codePointAt(0))) {
      if (cur) out.push(cur);
      cur = "";
    } else cur += ch;
  }
  if (cur) out.push(cur);
  return out;
}

function pyStrip(s) {
  const a = Array.from(s);
  let i = 0, j = a.length;
  while (i < j && T.space.has(a[i].codePointAt(0))) i++;
  while (j > i && T.space.has(a[j - 1].codePointAt(0))) j--;
  return a.slice(i, j).join("");
}

const W = "[\\p{L}\\p{N}_]";                             // Python's \w on str patterns
const XRAY = new RegExp(`x-?ray|radiograph|(?<!${W})cxr(?!${W})|(?<!${W})film(?!${W})`, "u");

// textsearch.prompt_for: short findings become a sentence, "normal" becomes the normal prompt.
export function promptFor(text) {
  const t = pySplit(String(text)).join(" ");
  const low = t.toLowerCase();
  if (low === "no finding" || low === "normal" || low === "no findings") return "a normal chest X-ray";
  if (pySplit(t).length <= 4 && !XRAY.test(low)) return `a chest X-ray showing ${t}`;
  return t;
}

// html.unescape
const CHARREF = /&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)/gu;

function htmlUnescape(s) {
  if (!s.includes("&")) return s;
  return s.replace(CHARREF, (_, g) => {
    if (g[0] === "#") {
      const hex = g[1] === "x" || g[1] === "X";
      const num = parseInt(g.slice(hex ? 2 : 1).replace(/;$/, ""), hex ? 16 : 10);
      if (T.invalidCharrefs.has(num)) return T.invalidCharrefs.get(num);
      if ((num >= 0xd800 && num <= 0xdfff) || num > 0x10ffff) return "\ufffd";
      if (T.invalidCodepoints.has(num)) return "";
      return String.fromCodePoint(num);
    }
    if (T.html5.has(g)) return T.html5.get(g);
    const cps = Array.from(g);
    for (let x = cps.length - 1; x > 1; x--) {
      const name = cps.slice(0, x).join("");
      if (T.html5.has(name)) return T.html5.get(name) + cps.slice(x).join("");
    }
    return "&" + g;
  });
}

// ---------------------------------------------------------------------------------------------------- ftfy.fix_text

function ftfyEntity(m) {
  if (T.ftfyEntities.has(m)) return T.ftfyEntities.get(m);
  if (m.startsWith("&#")) {
    const u = htmlUnescape(m);
    return u.includes(";") ? m : u;
  }
  return m;
}

function mapChars(s, table) {
  let out = "";
  for (const ch of s) {
    const v = table.get(ch.codePointAt(0));
    out += v === undefined ? ch : v;
  }
  return out;
}

function fixSurrogates(s) {                              // lone surrogates -> U+FFFD (pairs are already characters)
  return typeof s.toWellFormed === "function" ? s.toWellFormed()
    : s.replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, "\ufffd");
}

function fixSegment(text, unescape) {
  for (;;) {
    const orig = text;
    if (unescape) text = text.replace(/&#?[0-9A-Za-z]{1,24};/g, ftfyEntity);
    text = text.replace(/[\x80-\x9f]/g, (c) => T.c1.get(c.charCodeAt(0)));
    text = mapChars(text, T.ligatures);
    text = mapChars(text, T.width);
    text = text.replace(/[\u201c-\u201f]/g, '"').replace(/[\u02bc\u2018-\u201b]/g, "'");
    text = text.replace(/\r\n/g, "\n").replace(/[\r\u2028\u2029\u0085]/g, "\n");
    text = fixSurrogates(text);
    text = text.replace(/\x1b\[((?:\d|;)*)([a-zA-Z])/g, "");
    let kept = "";
    for (const ch of text) if (!T.control.has(ch.codePointAt(0))) kept += ch;
    text = kept.normalize("NFC");
    if (text === orig) return text;
  }
}

function ftfyFixText(text) {
  let out = "", pos = 0, unescape = true;
  while (pos < text.length) {
    let br = text.indexOf("\n", pos) + 1;
    if (br === 0) br = text.length;
    const seg = text.slice(pos, br);
    if (unescape && seg.includes("<")) unescape = false;
    out += fixSegment(seg, unescape);
    pos = br;
  }
  return out;
}

// open_clip's clean function: whitespace_clean(basic_clean(text))
export function cleanText(text) {
  const basic = pyStrip(htmlUnescape(htmlUnescape(ftfyFixText(text))));
  return pyStrip(pySplit(basic).join(" "));
}

// ------------------------------------------------------------------------------------------------- BertTokenizer

const isControl = (ch) => ch !== "\t" && ch !== "\n" && ch !== "\r" && /\p{C}/u.test(ch);
const isSpace = (ch) => /\p{White_Space}/u.test(ch);
const isPunct = (ch) => /[!-\/:-@\[-`{-~]/.test(ch) || /\p{P}/u.test(ch);

function isCJK(cp) {
  return (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x20000 && cp <= 0x2a6df)
    || (cp >= 0x2a700 && cp <= 0x2b73f) || (cp >= 0x2b740 && cp <= 0x2b81f) || (cp >= 0x2b820 && cp <= 0x2ceaf)
    || (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f);
}

function bertNormalize(text) {
  let a = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp === 0 || cp === 0xfffd || isControl(ch)) continue;
    a += isSpace(ch) ? " " : ch;
  }
  let b = "";
  for (const ch of a) b += isCJK(ch.codePointAt(0)) ? ` ${ch} ` : ch;
  let c = "";
  for (const ch of b.normalize("NFD")) if (!/\p{Mn}/u.test(ch)) c += ch;
  let d = "";
  for (const ch of c) d += ch.toLowerCase();                // per character, like Rust's char::to_lowercase
  return d;
}

function preTokenize(text) {
  const words = [];
  let cur = "";
  for (const ch of text) {
    if (isSpace(ch)) {
      if (cur) words.push(cur);
      cur = "";
    } else if (isPunct(ch)) {
      if (cur) words.push(cur);
      words.push(ch);
      cur = "";
    } else cur += ch;
  }
  if (cur) words.push(cur);
  return words;
}

function wordPiece(word) {
  const chars = Array.from(word);
  if (chars.length > MAX_WORD) return [UNK];
  const ids = [];
  let start = 0;
  while (start < chars.length) {
    let end = chars.length, id;
    while (start < end) {
      const sub = (start > 0 ? "##" : "") + chars.slice(start, end).join("");
      if (VOCAB.has(sub)) {
        id = VOCAB.get(sub);
        break;
      }
      end--;
    }
    if (id === undefined) return [UNK];
    ids.push(id);
    start = end;
  }
  return ids;
}

// cleaned text -> ids [CLS] ... [SEP] + padding (Int32Array of CONTEXT)
export function encodeIds(text) {
  const ids = [];
  for (const w of preTokenize(bertNormalize(cleanText(text)))) ids.push(...wordPiece(w));
  const out = new Int32Array(CONTEXT).fill(PAD);
  out[0] = CLS;
  const n = Math.min(ids.length, CONTEXT - 2);
  for (let i = 0; i < n; i++) out[i + 1] = ids[i];
  out[n + 1] = SEP;
  return out;
}

// What the Python app feeds the text model for a text query.
export function queryIds(text) {
  return encodeIds(promptFor(text));
}
