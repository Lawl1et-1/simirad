"""Keyword search: the archived exams that have a finding, found from their labels and reports (no model).

A query names findings in English or French, with synonyms and plurals ("pneumonia", "pleural effusions",
"enlarged heart", "TB", "épanchement pleural"). With several findings, every one must match (default) or any one;
typing "or" / "ou" asks for any, "and" / "et" for all. A negated finding is excluded ("effusion without
pneumothorax", "épanchement sans pneumothorax"). Words that name no finding ("small", "left") are reported as not
used, never silently dropped.

Evidence that an archived exam has a finding:
  label    NIH ChestX-ray14 labels; Kermany folders (bacterial / viral pneumonia, normal); Montgomery / Shenzhen
           tuberculosis labels -> definite
  MeSH     IU X-Ray MeSH major tags, coded by hand from the report with negation resolved -> definite ("borderline"
           tags -> possible)
  report   sentences of the report (IU findings and impression; Montgomery / Shenzhen clinical readings) read with
           vocab.mentions(): a positive mention -> definite; uncertain ("may represent pneumonia") or historical
           ("history of tuberculosis") -> possible; negated ("no pneumonia", "without evidence of pneumonia") -> none
Sources without reports (NIH, Kermany) are matched on their labels only; the indication ("rule out pneumonia") is
never read, since it is the reason for the exam, not a finding.

Ranking: definite matches first, then possible ones (with "any", exams matching more of the findings first);
within that, by similarity to the query image when there is one, else alternating between sources so that the
first page shows every source with matches. `main()` evaluates the search (results/keyword_search.md).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import vocab
from .vocab import FINDINGS, NO_FINDING

# ------------------------------------------------------------------------------------------------- vocabulary

SUBTYPES = {"bacterial pneumonia": "pneumonia", "viral pneumonia": "pneumonia"}
CONCEPTS = [NO_FINDING] + [c for f in FINDINGS for c in ([f, *[s for s, p in SUBTYPES.items() if p == f]])]

# What a user may type for each concept, English then French (accents and case are ignored). Plurals ending in -s
# are added automatically; irregular ones are listed.
FORMS = {
    NO_FINDING: ["no finding", "no findings", "normal", "aucune anomalie", "sans anomalie", "normale"],
    "atelectasis": ["atelectasis", "atelectases", "atelectatic", "atélectasie"],
    "cardiomegaly": ["cardiomegaly", "enlarged heart", "heart enlargement", "cardiac enlargement",
                     "enlarged cardiac silhouette", "cardiomégalie", "gros cœur"],
    "consolidation": ["consolidation", "consolidated", "condensation", "condensation alvéolaire"],
    "edema": ["edema", "oedema", "pulmonary edema", "pulmonary oedema", "œdème", "œdème pulmonaire"],
    "effusion": ["effusion", "pleural effusion", "pleural fluid", "épanchement", "épanchement pleural",
                 "épanchements pleuraux", "pleurésie"],
    "emphysema": ["emphysema", "emphysematous", "emphysème"],
    "fibrosis": ["fibrosis", "fibroses", "fibrotic", "pulmonary fibrosis", "fibrose", "fibrose pulmonaire"],
    "hernia": ["hernia", "hiatal hernia", "hiatus hernia", "hernie", "hernie hiatale"],
    "infiltration": ["infiltration", "infiltrate", "infiltrat"],
    "mass": ["mass", "masses", "masse"],
    "nodule": ["nodule", "nodular", "nodulaire"],
    "pleural thickening": ["pleural thickening", "thickened pleura", "épaississement pleural",
                           "épaississements pleuraux"],
    "pneumonia": ["pneumonia", "pneumonitis", "bronchopneumonia", "pneumonie", "pneumopathie"],
    "bacterial pneumonia": ["bacterial pneumonia", "pneumonie bactérienne", "pneumopathie bactérienne"],
    "viral pneumonia": ["viral pneumonia", "pneumonie virale", "pneumopathie virale"],
    "pneumothorax": ["pneumothorax", "pneumothoraces"],
    "tuberculosis": ["tuberculosis", "tb", "ptb", "tubercular", "tuberculous", "tuberculose"],
    "opacity": ["opacity", "opacities", "airspace disease", "air space disease", "airspace opacity", "opacité"],
    "granuloma": ["granuloma", "granulomata", "calcified granuloma", "granulomatous", "granulome"],
}
# report patterns for the subtypes (the vocabulary findings use vocab.PATTERNS)
SUBTYPE_PATTERNS = {"bacterial pneumonia": r"bacterial pneumonia\w*", "viral pneumonia": r"viral pneumonia\w*"}

NEG_WORDS = ["no", "not", "without", "excluding", "except", "minus", "non", "sans", "pas", "aucun", "aucune", "hors",
             "-"]
SCOPE_END_WORDS = ["but", "with", "mais", "avec", "+", ";"]
ANY_WORDS = ["or", "ou", "/"]
ALL_WORDS = ["and", "et", "&"]
STOP_WORDS = [
    ",", "a", "an", "the", "of", "in", "on", "at", "to", "for", "any", "some", "evidence", "sign", "signs", "finding",
    "findings", "chest", "x", "ray", "rays", "xray", "xrays", "radiograph", "radiographs", "cxr", "film", "films",
    "exam", "exams", "examination", "image", "images", "showing", "show", "shows", "seen", "case", "cases",
    "patient", "patients", "find", "search", "de", "du", "des", "d", "la", "le", "les", "l", "un", "une", "en",
    "dans", "sur", "au", "aux", "signe", "signes", "radiographie", "radiographies", "radio", "radios", "thoracique",
    "thoraciques", "thorax", "cliche", "cliches", "examen", "examens", "montrant",
]


def fold(text: str) -> str:
    """Lower case without accents (œ -> oe); the browser demo's keyword.js does the same."""
    t = unicodedata.normalize("NFKD", str(text).lower().replace("œ", "oe").replace("æ", "ae"))
    return re.sub("[\u0300-\u036f]", "", t)


def tokens(text: str) -> list[str]:
    """Words of a query: hyphens and apostrophes inside words split them ("x-ray", "l'épanchement")."""
    t = re.sub(r"([a-z0-9])[-'\u2019](?=[a-z0-9])", r"\1 ", fold(text))
    return re.findall(r"[a-z0-9]+|[,;+/&-]", t)


def _plural(form: str) -> str | None:
    last = form.split(" ")[-1]
    if last.endswith(("s", "x", "z")):
        return None
    return form[: len(form) - len(last)] + (last[:-1] + "ies" if last.endswith("y") and last[-2:-1] not in "aeiou"
                                            else last + "s")


def form_table() -> list[tuple[list[str], str]]:
    """(tokens, concept) for every form and its regular plural, longest first (then alphabetical)."""
    rows = {}
    for concept, forms in FORMS.items():
        for f in forms:
            for v in (f, _plural(fold(f))):
                if v:
                    rows.setdefault(" ".join(tokens(v)), concept)
    return sorted(((k.split(" "), c) for k, c in rows.items()), key=lambda r: (-len(r[0]), " ".join(r[0])))


_FORMS = form_table()
_NEG, _END, _ANY, _ALL, _STOP = map(set, (NEG_WORDS, SCOPE_END_WORDS, ANY_WORDS, ALL_WORDS, STOP_WORDS))


@dataclass
class Query:
    text: str
    include: list[str] = field(default_factory=list)   # concepts to find
    exclude: list[str] = field(default_factory=list)   # concepts that must not be there
    mode: str | None = None                             # "any" / "all" when the query says so, else None
    unused: list[str] = field(default_factory=list)     # words that name no finding


def parse_query(text: str) -> Query:
    """Concepts named in `text` (longest form first); a negation word excludes the concepts after it, up to a
    scope end ("but", "with", "mais", "avec", ";", "+"); a leading "-" excludes the next concept only."""
    toks, q = tokens(text), Query(text)
    neg: bool | str = False
    any_word = all_word = False
    i = 0
    while i < len(toks):
        hit = next(((f, c) for f, c in _FORMS if toks[i:i + len(f)] == f), None)
        if hit:
            f, c = hit
            target = q.exclude if neg else q.include
            if c not in target:
                target.append(c)
            neg = False if neg == "-" else neg
            i += len(f)
            continue
        t = toks[i]
        if t in _NEG:
            neg = "-" if t == "-" else True
        elif t in _END:
            neg = False
        elif t in _ANY:
            any_word = True
        elif t in _ALL:
            all_word = True
        elif t not in _STOP and t not in q.unused:
            q.unused.append(t)
        i += 1
    q.include = [c for c in q.include if c not in q.exclude]
    q.mode = "any" if any_word and not all_word else "all" if all_word and not any_word else None
    return q


# --------------------------------------------------------------------------------------------------- evidence

_PATTERNS = {**vocab._MENTION, **{c: vocab._rx(rf"\b(?:{p})\b") for c, p in SUBTYPE_PATTERNS.items()}}
SECTIONS = ("findings", "impression")
TIERS = ("definite", "possible")


@dataclass(frozen=True)
class Evidence:
    kind: str                           # "label", "mesh" or "report"
    status: str                         # "positive", "uncertain" or "historical"
    detail: str                         # the label or MeSH tag; for a report, the clause as written
    field: str = ""                     # report section ("findings", "impression") or "report"
    span: tuple[int, int] = (0, 0)      # the mention within `detail` (reports)
    offsets: tuple[int, int] = (0, 0)   # `detail` within the field's text (reports)

    @property
    def tier(self) -> str:
        return "definite" if self.status == "positive" else "possible"


def _text(row, key: str) -> str:
    v = row.get(key, "") if hasattr(row, "get") else ""
    return "" if v is None or (np.ndim(v) == 0 and pd.isna(v)) else str(v).strip()


def structured_evidence(row) -> list[tuple[str, Evidence]]:
    """(concept, evidence) from an exam's labels: IU MeSH tags when present, else the source's label column
    ("Effusion|Infiltration", "bacterial pneumonia", "tuberculosis", "normal")."""
    out = []
    mesh = _text(row, "mesh")
    if mesh:
        for term in (t.strip() for t in mesh.split(";")):
            c = vocab.mesh_finding(term) if term else None
            if c:
                status = "uncertain" if "/borderline" in term.lower() else "positive"
                out.append((c, Evidence("mesh", status, term)))
        return out
    for part in (p.strip() for p in re.split(r"[|;]", _text(row, "label"))):
        if not part:
            continue
        key = part.lower().replace("_", " ")
        if key in SUBTYPES:
            out.append((key, Evidence("label", "positive", part)))
        c = vocab.map_label(part)
        if c:
            out.append((c, Evidence("label", "positive", part)))
    return out


def report_fields(row) -> list[tuple[str, str]]:
    """(section, text) to read: IU's findings and impression (never the indication), else a free-text report."""
    sections = [(s, _text(row, s)) for s in SECTIONS if _text(row, s)]
    if sections or _text(row, "indication") or _text(row, "comparison"):
        return sections
    return [("report", _text(row, "report"))] if _text(row, "report") else []


def text_mentions(text: str) -> list[tuple[str, str, int, int, int, int]]:
    """vocab.mentions() with the subtype patterns too: (concept, status, clause start/end, mention start/end)."""
    return list(vocab.mentions(text, _PATTERNS))


def report_evidence(row, cache: dict | None = None) -> list[tuple[str, Evidence]]:
    """(concept, evidence) for every non-negated mention in the exam's report."""
    out = []
    for section, text in report_fields(row):
        found = cache.get(text) if cache is not None else None
        if found is None:
            found = text_mentions(text)
            if cache is not None:
                cache[text] = found
        for c, status, a, b, s, e in found:
            if status != "negative":
                out.append((c, Evidence("report", status, text[a:b], section, (s - a, e - a), (a, b))))
    return out


# ----------------------------------------------------------------------------------------------------- search

@dataclass
class Match:
    row: int
    tier: str                                     # "definite" or "possible"
    n: int                                        # how many of the query's findings match
    evidence: dict[str, list[Evidence]]           # per matched concept, definite evidence first


@dataclass
class KeywordResult:
    query: Query
    mode: str                                     # "all" or "any"
    matches: list[Match]                          # ranked
    counts: dict[str, dict[str, int]]             # dataset -> {"definite": n, "possible": n}

    @property
    def total(self) -> int:
        return len(self.matches)


def _tier(evs: list[Evidence]) -> str:
    return "definite" if any(e.tier == "definite" for e in evs) else "possible"


class KeywordIndex:
    """Evidence for every concept in an archive's metadata (built on first use, then kept)."""

    def __init__(self, meta: pd.DataFrame):
        self.meta = meta.reset_index(drop=True)
        self.datasets = self.meta["dataset"].astype(str).to_numpy() if "dataset" in self.meta else \
            np.array([""] * len(self.meta))
        self.frontal = (self.meta["view"].astype(str) == "frontal").to_numpy() if "view" in self.meta else \
            np.zeros(len(self.meta), bool)
        self._ev: dict[str, dict[int, list[Evidence]]] | None = None
        self._lock = threading.Lock()

    def evidence(self, concept: str) -> dict[int, list[Evidence]]:
        """row -> evidence for `concept` (definite first)."""
        if self._ev is None:
            with self._lock:
                if self._ev is None:
                    self._ev = self._build()
        return self._ev.get(concept, {})

    def _build(self) -> dict[str, dict[int, list[Evidence]]]:
        ev: dict[str, dict[int, list[Evidence]]] = {c: {} for c in CONCEPTS}
        cache: dict = {}
        for i, row in enumerate(self.meta.to_dict("records")):
            for c, e in structured_evidence(row) + report_evidence(row, cache):
                ev.setdefault(c, {}).setdefault(i, []).append(e)
        for per_row in ev.values():
            for evs in per_row.values():
                evs.sort(key=lambda e: (e.tier != "definite", e.kind == "report"))
        return ev

    @property
    def report_datasets(self) -> set[str]:
        """Sources in which at least one exam has a report to read."""
        if not hasattr(self, "_report_ds"):
            self._report_ds = {str(d) for d, row in zip(self.datasets, self.meta.to_dict("records"))
                               if report_fields(row)}
        return self._report_ds

    def search(self, query: Query, mode: str = "all", mask: np.ndarray | None = None,
               similarity: np.ndarray | None = None) -> KeywordResult:
        """Exams matching the query's findings (`mode` "all" or "any"; the query's own "and"/"or" wins), without
        the excluded ones, restricted to `mask`; ranked (see the module docstring)."""
        mode = query.mode or mode or "all"
        if not query.include:
            return KeywordResult(query, mode, [], {})
        per = [self.evidence(c) for c in query.include]
        rows = set(per[0])
        for p in per[1:]:
            rows = rows | set(p) if mode == "any" else rows & set(p)
        for c in query.exclude:
            rows -= set(self.evidence(c))
        if mask is not None:
            rows = {r for r in rows if mask[r]}
        matches = []
        for r in sorted(rows):
            got = {c: p[r] for c, p in zip(query.include, per) if r in p}
            tiers = [_tier(e) for e in got.values()]
            if mode == "any":
                tier = "definite" if "definite" in tiers else "possible"
            else:
                tier = "possible" if "possible" in tiers else "definite"
            matches.append(Match(r, tier, len(got), got))
        counts: dict[str, dict[str, int]] = {}
        for m in matches:
            d = counts.setdefault(str(self.datasets[m.row]), {"definite": 0, "possible": 0})
            d[m.tier] += 1
        return KeywordResult(query, mode, rank(matches, self.datasets, similarity, self.frontal), counts)


def rank(matches: list[Match], datasets: np.ndarray, similarity: np.ndarray | None = None,
         frontal: np.ndarray | None = None) -> list[Match]:
    """Definite before possible, more matched findings first; then by similarity (descending) when given, else
    alternating between sources (sources in alphabetical order; within a source frontal views first, so that one
    image per patient keeps the frontal one, then row order)."""
    def group(m: Match):
        return (TIERS.index(m.tier), -m.n)

    if similarity is not None:
        return sorted(matches, key=lambda m: (*group(m), -float(similarity[m.row]), m.row))
    seen: dict = {}
    keyed = []
    for m in sorted(matches, key=lambda m: (frontal is not None and not frontal[m.row], m.row)):
        g = (*group(m), str(datasets[m.row]))
        pos = seen.get(g, 0)
        seen[g] = pos + 1
        keyed.append(((*group(m), pos, str(datasets[m.row]), m.row), m))
    return [m for _, m in sorted(keyed, key=lambda km: km[0])]


# ------------------------------------------------------------------------------------------------- evaluation
#
# The rules of vocab.py were written while reading the reports of one half of the IU studies (the development
# half); the checks only use the other half. Each round draws a stratified random sample of report mentions from
# that half (definite, possible, negated by the rules), shuffled. The clauses are judged by hand without the rules'
# verdict (results/keyword/check_rN.csv), which is kept apart (sample_rN.csv) and compared afterwards. Round 1
# checked the rules as first written; its errors led to pattern fixes, checked on the development half; round 2
# checks the fixed rules on mentions not drawn before.

SPLIT_SALT = "kw-split-"
JUDGMENTS = ("present", "uncertain", "past", "absent")   # what the clause says about the finding
STRATA = {"definite": ("positive",), "possible": ("uncertain", "historical"), "negated": ("negative",)}
RIGHT = {"definite": ("present",), "possible": ("uncertain", "past"), "negated": ("absent",)}
ROUNDS = {1: {"definite": 60, "possible": 40, "negated": 50}, 2: {"definite": 40, "possible": 40, "negated": 40}}
_KEY = ["study_id", "section", "finding", "clause", "start"]

# what changed between the rounds (measured on the development half when the fixes were made)
FIXES = """After round 1, five error patterns were fixed, by rule and not by sentence, and checked on the development
half, where they changed 117 of its 5,352 mention verdicts (93 uncertain to negated, 17 definite to possible, 7
possible to definite; the TB labels built with the same rules did not change):

* "suspicious" hedges only what it is suspicious *for*: "no focal consolidation, suspicious pulmonary opacity,
  pneumothorax or pleural effusion" is a list of negated findings (all 9 false matches of round 1);
* "borderline" inside a mention ("heart size borderline enlarged") makes it possible;
* "difficult to completely exclude", "cannot entirely exclude": an adverb no longer breaks the phrase;
* "scarring and/or atelectasis" is uncertain;
* a cue after a comma hedges what follows, not the mention: "large effusion, possibly from pleuritis" is an effusion.
"""


def development_half(study_id: str) -> bool:
    """True for the IU studies used to write the rules; the others are held out for the checks."""
    return int(hashlib.sha256((SPLIT_SALT + str(study_id)).encode()).hexdigest(), 16) % 2 == 0


def held_out_mentions(meta: pd.DataFrame) -> pd.DataFrame:
    """Every report mention of the held-out IU studies (one row per mention, one report per study)."""
    iu = meta[meta["dataset"] == "iu_xray"].drop_duplicates("study_id")
    rows = []
    for r in iu[~iu["study_id"].map(development_half)].to_dict("records"):
        for section, text in report_fields(r):
            for c, status, a, b, s0, e0 in text_mentions(text):
                rows.append({"study_id": r["study_id"], "section": section, "finding": c, "rule": status,
                             "clause": text[a:b], "start": s0 - a, "end": e0 - a})
    return pd.DataFrame(rows)


def mention_sample(mentions: pd.DataFrame, sizes: dict[str, int], seed: int = 0,
                   exclude: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stratified random sample of the rules' verdicts, without the mentions in `exclude`, shuffled so that the
    order says nothing."""
    if exclude is not None and len(exclude):
        seen = set(map(tuple, exclude[_KEY].astype(str).to_numpy()))
        mentions = mentions[[tuple(x) not in seen for x in mentions[_KEY].astype(str).to_numpy()]]
    rng = np.random.default_rng(seed)
    parts = []
    for stratum, statuses in STRATA.items():
        g = mentions[mentions["rule"].isin(statuses)]
        pick = np.sort(rng.choice(len(g), min(sizes[stratum], len(g)), replace=False))
        parts.append(g.iloc[pick].assign(stratum=stratum))
    sample = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample.insert(0, "id", np.arange(1, len(sample) + 1))
    return sample


def current_rule(row) -> str:
    """The present rules' verdict on a sampled mention."""
    from .vocab import matchable, mention_status
    return mention_status(matchable(str(row["clause"])), int(row["start"]), int(row["end"]), row["finding"])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def stratum_of(rule: str) -> str:
    return next(k for k, v in STRATA.items() if rule in v)


def check_table(judged: pd.DataFrame, rule: str = "rule") -> pd.DataFrame:
    """Per verdict of the rules (column `rule`): how the clauses were judged, and the share the rules got right."""
    judged = judged.assign(stratum=judged[rule].map(stratum_of))
    rows = []
    for stratum in STRATA:
        g = judged[judged["stratum"] == stratum]
        n, k = len(g), int(g["judgment"].isin(RIGHT[stratum]).sum())
        lo, hi = wilson(k, n)
        rows.append({"stratum": stratum, "n": n, **{j: int((g["judgment"] == j).sum()) for j in JUDGMENTS},
                     "correct": k, "share correct": k / n if n else float("nan"), "ci low": lo, "ci high": hi})
    return pd.DataFrame(rows)


def check_lines(judged: pd.DataFrame, rule: str = "rule") -> list[str]:
    t = check_table(judged, rule).set_index("stratum")
    lines = ["| rules said | n | judged present | uncertain | past | absent | rules right | 95% CI |",
             "|---|---|---|---|---|---|---|---|"]
    for stratum, r in t.iterrows():
        lines.append(f"| {stratum} | {int(r['n'])} | {int(r['present'])} | {int(r['uncertain'])} | {int(r['past'])} | "
                     f"{int(r['absent'])} | {r['share correct']:.0%} | {r['ci low']:.0%} to {r['ci high']:.0%} |")
    d, p, ng = t.loc["definite"], t.loc["possible"], t.loc["negated"]
    matches, false = int(d["n"] + p["n"]), int(d["absent"] + p["absent"])
    lo, hi = wilson(false, matches)
    lines += ["",
              f"* Precision of report matches (the clause names the finding as present, uncertain or past): definite "
              f"{int(d['n'] - d['absent'])} of {int(d['n'])}, possible {int(p['n'] - p['absent'])} of {int(p['n'])}. "
              f"Definite matches the clause only hedges: {int(d['uncertain'])}; possible matches it states plainly: "
              f"{int(p['present'])} (these rank lower than they should).",
              f"* Negation: {false} of {matches} matches were negated in the clause (false matches; 95% CI "
              f"{lo:.0%} to {hi:.0%}); {int(ng['n'] - ng['absent'])} of {int(ng['n'])} mentions the rules negated "
              "were not negated (missed matches)."]
    wrong = judged[[j not in RIGHT[stratum_of(v)] for j, v in zip(judged["judgment"], judged[rule])]]
    if len(wrong):
        lines += ["", "| finding | rules said | judged | clause | note |", "|---|---|---|---|---|"]
        for _, r in wrong.iterrows():
            note = r["note"] if isinstance(r["note"], str) else ""
            lines.append(f"| {r['finding']} | {r[rule]} | {r['judgment']} | {str(r['clause']).replace('|', '/')} | "
                         f"{note} |")
    return lines


def mesh_agreement(meta: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Held-out IU studies: per finding, the report rules against the hand-coded MeSH tags (an imperfect reference:
    coders leave out minor findings and judge borderline ones)."""
    iu = meta[meta["dataset"] == "iu_xray"].drop_duplicates("study_id")
    iu = iu[~iu["study_id"].map(development_half)]
    per_study = []
    for r in iu.to_dict("records"):
        mesh = {c for c, e in structured_evidence(r) if e.kind == "mesh" and e.status == "positive"}
        definite, possible = set(), set()
        for c, e in report_evidence(r):
            (definite if e.status == "positive" else possible).add(c)
        per_study.append((mesh, definite, possible))
    rows = []
    for c in FINDINGS:
        m = np.array([c in x[0] for x in per_study])
        d = np.array([c in x[1] for x in per_study])
        a = d | np.array([c in x[2] for x in per_study])
        if m.sum() + d.sum() < 5:
            continue
        rows.append({"finding": c, "MeSH": int(m.sum()), "report definite": int(d.sum()), "both": int((m & d).sum()),
                     "precision vs MeSH": (m & d).sum() / d.sum() if d.sum() else np.nan,
                     "recall vs MeSH": (m & d).sum() / m.sum() if m.sum() else np.nan,
                     "recall incl. possible": (m & a).sum() / m.sum() if m.sum() else np.nan})
    return pd.DataFrame(rows), len(per_study)


def match_counts(kw: KeywordIndex, mask: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for c in CONCEPTS:
        r = kw.search(Query(c, [c]), mask=mask)
        rows.append({"finding": c, "images": f"{r.total:,}",
                     **{ds: f"{v['definite']:,}" + (f" + {v['possible']:,}" if v["possible"] else "")
                        for ds, v in sorted(r.counts.items())}})
    return pd.DataFrame(rows).fillna("")


def load_round(folder, n: int) -> pd.DataFrame | None:
    sample, check = folder / f"sample_r{n}.csv", folder / f"check_r{n}.csv"
    if not (sample.exists() and check.exists()):
        return None
    judged = pd.read_csv(sample).merge(pd.read_csv(check)[["id", "judgment", "note"]], on="id", how="left")
    return judged if judged["judgment"].isin(JUDGMENTS).all() else None


def main(argv: list[str] | None = None) -> None:
    from .config import load_config
    from .index import SimiIndex, index_dir

    ap = argparse.ArgumentParser(description="Check the keyword search's report rules and write "
                                             "results/keyword_search.md.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--sample", type=int, choices=sorted(ROUNDS), default=None,
                    help="draw the mentions of this round (sample_rN.csv) and the form to judge them (check_rN.csv)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    idx = SimiIndex.load(index_dir(cfg, cfg["app"]["model"], cfg["app"].get("index_type", cfg["index"]["type"])))
    folder = cfg.path("results_dir") / "keyword"
    folder.mkdir(parents=True, exist_ok=True)
    mentions = held_out_mentions(idx.meta)
    if args.sample:
        n = args.sample
        check = folder / f"check_r{n}.csv"
        if check.exists() and pd.read_csv(check)["judgment"].notna().any():
            raise SystemExit(f"{check} already holds judgments")
        earlier = [pd.read_csv(folder / f"sample_r{i}.csv") for i in ROUNDS if i < n]
        sample = mention_sample(mentions, ROUNDS[n], seed=n, exclude=pd.concat(earlier) if earlier else None)
        sample.to_csv(folder / f"sample_r{n}.csv", index=False)
        sample[["id", "finding", "clause", "start", "end"]].assign(judgment="", note="").to_csv(check, index=False)
        print(f"{len(sample)} mentions; judge each clause ({', '.join(JUDGMENTS)}) in {check}")
        return
    rounds = {n: load_round(folder, n) for n in ROUNDS}
    kw = KeywordIndex(idx.meta)
    t0 = time.perf_counter()
    kw.evidence(NO_FINDING)
    build = time.perf_counter() - t0
    t0 = time.perf_counter()
    for c in CONCEPTS:
        kw.search(Query(c, [c]))
    per_query = (time.perf_counter() - t0) / len(CONCEPTS)
    mesh, n_studies = mesh_agreement(idx.meta)
    sizes = mentions["rule"].map(stratum_of).value_counts()
    lines = [
        "## Keyword search (labels and reports, no model)", "",
        f"Archive: {len(idx.meta):,} images. Building the evidence for every finding takes {build:.1f} s once; a "
        f"search then takes {per_query * 1000:.0f} ms on average.", "",
        "### Report mentions checked by reading the clause (held-out half of the IU studies)", "",
        f"The rules (vocab.py) were written on one half of the IU studies. The other half ({n_studies:,} studies, "
        f"{len(mentions):,} mentions: {sizes.get('definite', 0):,} definite, {sizes.get('possible', 0):,} possible, "
        f"{sizes.get('negated', 0):,} negated by the present rules) is only used here: each round draws mentions at "
        "random, stratified by the rules' verdict and shuffled, and each clause is judged without seeing the verdict "
        "(results/keyword/check_rN.csv; the verdicts are in sample_rN.csv). One annotator, the developer, who is not "
        "a radiologist and who wrote the rules, so the check is not independent. Judged: present (stated, including "
        "'consistent with'; a finding whose cause alone is hedged counts as present), uncertain (hedged: may, "
        "possible, suggesting, versus, a differential, borderline), past (only a previous finding), absent. A "
        "masked word (IU's de-identification left 'XXXX') was read as no word, except 'most XXXX', which both the "
        "rules and the judge read as 'most likely'; hedges hidden by the masking are missed by both. 95% Wilson "
        "intervals.", ""]
    if rounds[1] is not None:
        r1 = rounds[1]
        r1 = r1.assign(now=[current_rule(r) for _, r in r1.iterrows()])
        lines += [f"#### Round 1: the rules as first written ({len(r1)} mentions)", "", *check_lines(r1), "",
                  "#### Fixes after round 1", "", FIXES, ""]
        agree = sum(j in RIGHT[stratum_of(v)] for j, v in zip(r1["judgment"], r1["now"]))
        lines += [f"With the fixed rules, {agree} of the {len(r1)} round-1 mentions get the judged verdict (not an "
                  "independent estimate: these mentions showed the errors).", ""]
    if rounds[2] is not None:
        r2 = rounds[2]
        changed = sum(current_rule(r) != r["rule"] for _, r in r2.iterrows())
        assert changed == 0, "the rules changed after round 2 was drawn"
        lines += [f"#### Round 2: the fixed rules, on new mentions ({len(r2)} mentions)", "", *check_lines(r2), ""]
    lines += ["### Report rules against IU's MeSH tags (held-out half)", "",
              f"{n_studies:,} studies. MeSH tags were coded by hand from the same reports, with negation resolved, but "
              "coders leave out minor findings and decide borderline ones, so this is agreement, not accuracy. "
              "Keyword search uses both: an IU exam matches when either names the finding.", "",
              "| finding | MeSH | report definite | both | precision vs MeSH | recall vs MeSH | recall incl. possible |",
              "|---|---|---|---|---|---|---|"]
    for _, r in mesh.iterrows():
        lines.append(f"| {r['finding']} | {r['MeSH']} | {r['report definite']} | {r['both']} | "
                     f"{r['precision vs MeSH']:.2f} | {r['recall vs MeSH']:.2f} | {r['recall incl. possible']:.2f} |")
    public = cfg["deploy"]["public_sources"]
    counts = match_counts(kw, idx.meta["dataset"].isin(public).to_numpy())
    lines += ["", "### Labels", "",
              "NIH ChestX-ray14 and Kermany exams (and, in the local app, the tuberculosis sets) match on their "
              "datasets' own labels, which cannot be checked without reading the images: NIH's were mined from "
              "reports by NLP (its authors reported over 90% precision on a hand-checked subset; later studies found "
              "more noise), Kermany's were graded by physicians, the tuberculosis sets' come with clinical readings. "
              "Keyword search is exact with respect to these labels; their errors are its errors.", "",
              "### Matches per finding (public archive, as in the browser demo; definite + possible)", "",
              "The local app also searches the two tuberculosis sets, whose data are not published.", "",
              "| " + " | ".join(counts.columns) + " |", "|" + "---|" * len(counts.columns)]
    for _, r in counts.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    out = cfg.path("results_dir") / "keyword_search.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
