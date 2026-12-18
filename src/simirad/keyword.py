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

import re
import threading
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
