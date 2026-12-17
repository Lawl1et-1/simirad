"""One finding vocabulary for every chest X-ray source, and a negation-aware text labeler.

Vocabulary: the 14 NIH ChestX-ray14 findings, plus tuberculosis (Montgomery, Shenzhen), opacity (IU's
"Opacity" / "Airspace Disease") and granuloma (IU's very common "Calcified Granuloma"), plus "no finding".
Every source is mapped onto it:

* structured labels (NIH labels, Kermany folders, Montgomery/Shenzhen file names) -> `map_label()`
* IU X-Ray MeSH tags (manually coded from the reports, negation already resolved) -> `map_mesh()`
* free text (Montgomery/Shenzhen clinical notes; IU reports as a cross-check) -> `label_text()`

`label_text()` is a small NegEx-style labeler (Chapman et al., J Biomed Inform 2001): a mention is negated when a
negation cue ("no", "without", "negative for", "free of", ...) precedes it in the same clause, or a
post-negation cue ("is not seen", "has resolved", ...) follows it. Uncertain mentions ("possible", "cannot
exclude", "may represent", ...) are not counted as positive, mirroring how NIH treated uncertainty.
"no finding" means none of the vocabulary findings is positive; like NIH's label it is not the same as "normal".
"""

from __future__ import annotations

import re

NO_FINDING = "no finding"
FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema", "effusion", "emphysema", "fibrosis", "hernia",
    "infiltration", "mass", "nodule", "pleural thickening", "pneumonia", "pneumothorax",  # NIH ChestX-ray14
    "tuberculosis", "opacity", "granuloma",
]
VOCAB = [NO_FINDING] + FINDINGS

# mention patterns (word-boundary regexes, lower-case text)
PATTERNS = {
    "atelectasis": r"atelecta\w*",
    "cardiomegaly": r"cardiomegaly|enlarged (?:cardiac|heart)\w*|(?:cardiac|heart) (?:silhouette |size )?(?:is |appears )?enlarged|cardiac enlargement",
    "consolidation": r"consolidat\w*",
    "edema": r"edema\w*|oedema\w*",
    "effusion": r"effusion\w*",
    "emphysema": r"emphysem\w*",
    "fibrosis": r"fibros\w*|fibrotic",
    "hernia": r"hernia\w*",
    "infiltration": r"infiltrat\w*",
    "mass": r"mass(?:es)?",
    "nodule": r"nodul\w*",
    "pleural thickening": r"pleural thickening|pleural(?:-| )based thickening|thickening of the pleura|thickened pleura",
    "pneumonia": r"pneumonia\w*|pneumonitis",
    "pneumothorax": r"pneumothora\w*",
    "tuberculosis": r"tubercul\w*|ptb|tb|koch\w*",
    "opacity": r"opacit\w*|air ?space (?:disease|opacit\w*)",
    "granuloma": r"granulom\w*",
}
_MENTION = {f: re.compile(rf"\b(?:{p})\b") for f, p in PATTERNS.items()}

PRE_NEG = (r"\bno\b|\bnot\b|\bwithout\b|\bnegative for\b|\bfree of\b|\bclear of\b|\babsence of\b|\babsent\b|"
           r"\bdenies\b|\bnor\b|\brule[sd]? out\b|\bruled out\b|\bno evidence of\b|\bno signs? of\b")
POST_NEG = (r"^\W*(?:\w+\W+){0,3}?(?:is|are|was|were|has|have)?\s*(?:not (?:seen|identified|present|demonstrated|"
            r"visualized|appreciated)|absent|resolved|has resolved|cleared|removed)\b")
UNCERTAIN = (r"\bpossib\w*|\bprobabl\w*|\bmay\b|\bmight\b|\bcould\b|\bcannot (?:be )?(?:exclude|excluded|ruled out)|"
             r"\bcan not (?:be )?(?:exclude|excluded)|\bquestionabl\w*|\bsuspicious\b|\bsuggest\w*|\bversus\b|\bvs\b|"
             r"\bdifferential\b|\bconcern\w* for\b|\bnot (?:be )?excluded\b")
SCOPE_END = r"\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\baside from\b|\bapart from\b|\bwhich\b|\bwith\b"
# pseudo-negations: contain a cue but do not negate the finding ("no change in the opacity" = opacity present)
PSEUDO_NEG = (r"\bno (?:significant |interval |significant interval )?(?:change|increase|decrease|progression)\b|"
              r"\bnot only\b|\bnot (?:significantly )?changed\b|\bno further\b")
_PRE_NEG, _POST_NEG = re.compile(PRE_NEG), re.compile(POST_NEG)
_UNCERTAIN, _SCOPE_END, _PSEUDO = re.compile(UNCERTAIN), re.compile(SCOPE_END), re.compile(PSEUDO_NEG)


def _clauses(text: str) -> list[str]:
    text = re.sub(r"xxxx", " ", text.lower())            # IU de-identification placeholders
    return [c.strip() for c in re.split(r"[.;:\n]|\b\d+\.\s", text) if c.strip()]


def mention_status(clause: str, start: int, end: int) -> str:
    """'positive', 'negative' or 'uncertain' for one mention clause[start:end]."""
    before, after = _PSEUDO.sub(" ", clause[:start]), clause[end:]
    pieces = _SCOPE_END.split(before)
    scope = pieces[-1] if pieces else before              # only the part of the clause after the last scope end
    if _PRE_NEG.search(scope):
        return "negative"
    if _POST_NEG.search(after):
        return "negative"
    if _UNCERTAIN.search(scope) or _UNCERTAIN.search(after[:40]):
        return "uncertain"
    return "positive"


def label_text(text: str) -> set[str]:
    """Positive vocabulary findings in free text (negated and uncertain mentions excluded)."""
    found: set[str] = set()
    for clause in _clauses(text or ""):
        for finding, rx in _MENTION.items():
            for m in rx.finditer(clause):
                if mention_status(clause, m.start(), m.end()) == "positive":
                    found.add(finding)
                    break
    return found


# ---------------------------------------------------------------- structured sources

_LABEL_MAP = {
    "no finding": NO_FINDING, "normal": NO_FINDING, "pleural_thickening": "pleural thickening",
    "infiltrate": "infiltration", "tb": "tuberculosis", "ptb": "tuberculosis", "bacteria": "pneumonia",
    "virus": "pneumonia", "bacterial pneumonia": "pneumonia", "viral pneumonia": "pneumonia",
}
# IU MeSH main headings -> vocabulary (anatomy-only headings such as "Lung/hypoinflation" map to nothing)
_MESH_MAP = {
    "normal": NO_FINDING, "cardiomegaly": "cardiomegaly", "pulmonary atelectasis": "atelectasis",
    "atelectasis": "atelectasis", "consolidation": "consolidation", "pulmonary edema": "edema", "edema": "edema",
    "pleural effusion": "effusion", "effusion": "effusion", "pulmonary emphysema": "emphysema",
    "emphysema": "emphysema", "pulmonary fibrosis": "fibrosis", "fibrosis": "fibrosis", "hernia, hiatal": "hernia",
    "hernia": "hernia", "infiltrate": "infiltration", "mass": "mass", "nodule": "nodule",
    "pneumonia": "pneumonia", "pneumothorax": "pneumothorax", "tuberculosis": "tuberculosis",
    "opacity": "opacity", "airspace disease": "opacity", "calcified granuloma": "granuloma",
    "granuloma": "granuloma", "granulomatous disease": "granuloma",
}


def map_label(label: str) -> str | None:
    key = label.strip().lower().replace("_", " ") if label else ""
    key = _LABEL_MAP.get(key, _LABEL_MAP.get(key.replace(" ", "_"), key))
    return key if key in VOCAB else None


def map_mesh(mesh_terms: list[str]) -> set[str]:
    """IU MeSH major tags ('Opacity/lung/base/left/mild') -> vocabulary findings (positive only)."""
    out = set()
    for term in mesh_terms:
        head = term.split("/")[0].strip().lower()
        if head in _MESH_MAP:
            out.add(_MESH_MAP[head])
        elif head == "thickening" and "pleura" in term.lower():
            out.add("pleural thickening")
    return out


def finalize(findings: set[str]) -> list[str]:
    """Sorted findings; 'no finding' only when nothing else is positive."""
    pos = sorted(f for f in findings if f in FINDINGS)
    return pos if pos else [NO_FINDING]


def join(findings) -> str:
    return "; ".join(finalize(set(findings)))


def split(joined: str) -> list[str]:
    return [f for f in (joined or "").split("; ") if f]
