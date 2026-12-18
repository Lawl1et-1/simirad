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
exclude", "may represent", ...) and historical ones ("history of tuberculosis") are not counted as positive,
mirroring how NIH treated uncertainty. `mentions()` gives every mention with its status and offsets (keyword.py).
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

# mention patterns (word-boundary regexes on lower-case text; a space matches any run of white space)
_DEGREE = r"(?:(?:mildly|moderately|markedly|slightly|severely|minimally|massively|borderline) )?"
PATTERNS = {
    "atelectasis": r"atelecta\w*",
    "cardiomegaly": (r"cardiomegaly|enlarged (?:cardiac|heart)\w*|cardiac enlargement|"
                     r"enlargement of the (?:cardiac silhouette|heart)|"
                     rf"(?:cardiac|heart) (?:silhouette |size |shadow )?(?:is |appears |remains |was )?{_DEGREE}enlarged"),
    "consolidation": r"consolidat\w*",
    "edema": r"edema\w*|oedema\w*",
    "effusion": r"(?<!pericardial\s)effusion\w*",                # pleural, not pericardial
    "emphysema": r"emphysem\w*",
    "fibrosis": r"fibros\w*|fibrotic",
    "hernia": r"hernia\w*",
    "infiltration": r"infiltrat\w*",
    "mass": r"mass(?:es)?",
    "nodule": r"nodul\w*",
    "pleural thickening": r"pleural thickening|pleural(?:-| )based thickening|thickening of the pleura|thickened pleura",
    "pneumonia": r"pneumonia\w*|pneumonitis|bronchopneumonia\w*",
    "pneumothorax": r"pneumothora\w*",
    "tuberculosis": r"tubercul\w*|ptb|tb|koch\w*",
    "opacity": r"opacit\w*|air ?space (?:disease|opacit\w*)",
    "granuloma": r"granulom\w*",
}
# a past illness is not a current finding: "history of tuberculosis", "prior pneumonia" (chronic findings such as a
# granuloma or emphysema stay positive: "old granulomatous disease" is still there)
ACUTE = {"pneumonia", "tuberculosis", "effusion", "pneumothorax", "edema", "consolidation", "infiltration",
         "atelectasis"}

# cues (applied to the part of the clause before the mention, after the last scope end)
PRE_NEG = (r"\bno\b|\bnot\b|\bwithout\b|\bnegative for\b|\bfree of\b|\bclear of\b|\babsence of\b|\babsent\b|"
           r"\bdenies\b|\bnor\b|\brule[sd]? out\b|\bruled out\b|\bresolution of\b|\bresolved\b")
# uncertainty phrases that contain a negation word: "cannot exclude pneumonia" is possible pneumonia
UNCERTAIN_NEG = (r"\bcan ?not (?:be )?(?:\w+ly )?(?:exclude\w*|ruled? out)|\bcould not (?:be )?(?:\w+ly )?(?:exclude\w*|"
                 r"ruled? out)|\bnot (?:be )?(?:\w+ly )?(?:excluded|ruled out)\b|\bdifficult to (?:\w+ly )?(?:exclude|rule out)\b")
# uncertainty that outweighs an earlier negation in the clause ("no pneumothorax, possible small effusion"); weaker
# words such as "suggest" do not ("no opacity to suggest pneumonia" is a negation). "suspicious" hedges only what it
# is suspicious for: "no suspicious nodule" is a negation, "opacity suspicious for pneumonia" a possible pneumonia
UNCERTAIN_STRONG = (r"\bpossib\w*|\bprobabl\w*|\bmay\b|\bmight\b|\bcould\b|\blikely\b|\blkly\b|\bquestion\w*|\bequivocal\b|"
                    r"\bborderline\b|\bversus\b|\bvs\b|\bdifferential\b|\bsuspect\w*|\bsuspicious (?:for|of)\b|"
                    r"\bconcern\w* for\b|\bworrisome for\b|\bindeterminate\b|\bpresum\w*")
UNCERTAIN = UNCERTAIN_STRONG + r"|\bsuggest\w*|\bfavor\w*|\bconsider\w*"
HISTORICAL = r"\bhistory of\b|\bh/o\b|\bsequelae? of\b"
HISTORICAL_NEAR = r"\b(?:prior|previous|previously|old|remote|healed|treated)\b(?:\W+\w+){0,2}\W*$"
# "scarring and/or atelectasis": the reader cannot tell which (only close to the mention)
ANDOR_NEAR = r"\band/or\b(?:\W+\w+){0,3}\W*$"
# post-mention cues (on the part of the clause after the mention, up to the next scope end)
POST_NEG = (r"^\W*(?:\w+\W+){0,3}?(?:is|are|was|were|has|have)?\s*(?:not (?:seen|identified|present|demonstrated|"
            r"visualized|appreciated)|absent|resolved|has resolved|cleared|removed|unlikely|ruled out)\b")
# ("pneumonia is likely", "effusion or pneumothorax is possible", "pneumonia likely", "A versus B", "A and/or B"; a
# gap of words only through a linking verb, so "effusion, some infiltrate likely" keeps the effusion positive; not
# after a comma, where the cue hedges what follows: "large effusion, possibly from pleuritis" is an effusion)
POST_UNCERTAIN = (r"^\s*(?:(?:\w+\W+){0,2}?(?:is|are|was|were|appears?|seems?) (?:also )?)?(?:possible|possibly|"
                  r"suspected|questioned|questionable|likely|probable|favou?red|considered|versus|vs|and/or)(?!\w)|"
                  r"^\W*(?:versus|vs)\b")
SCOPE_END = r"\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\baside from\b|\bapart from\b|\bwhich\b|\bwith\b"
# pseudo-negations: contain a cue but do not negate the finding ("no change in the opacity" = opacity present)
PSEUDO_NEG = (r"\bno (?:significant |interval |significant interval )?(?:change|increase|decrease|progression)\b|"
              r"\bwithout (?:significant |interval |significant interval )?(?:change|increase|progression)\b|"
              r"\bnot only\b|\bnot (?:significantly )?changed\b|\bno further\b")
# comparisons with an earlier exam are not a history of the finding ("compared to prior, new effusion")
PSEUDO_HIST = (r"\b(?:compared (?:to|with)|comparison (?:to|with)|since|from|than|on|to|versus|vs)(?: the| a)? "
               r"(?:prior|previous)\b|\b(?:prior|previous) (?:exam\w*|stud\w*|film\w*|radiograph\w*|image\w*|"
               r"chest|x-?ray\w*|ct|views?|comparison)\b")


def _rx(pattern: str) -> re.Pattern:
    """Compile with flexible white space: " ?" is an optional space, " " one or more white-space characters."""
    return re.compile(pattern.replace(" ?", r"\s?").replace(" ", r"\s+"))


_MENTION = {f: _rx(rf"\b(?:{p})\b") for f, p in PATTERNS.items()}
_PRE_NEG, _UNC_NEG, _UNC_STRONG, _UNC = _rx(PRE_NEG), _rx(UNCERTAIN_NEG), _rx(UNCERTAIN_STRONG), _rx(UNCERTAIN)
_HIST, _HIST_NEAR, _POST_NEG, _POST_UNC = _rx(HISTORICAL), _rx(HISTORICAL_NEAR), _rx(POST_NEG), _rx(POST_UNCERTAIN)
_ANDOR = _rx(ANDOR_NEAR)
_SCOPE_END, _PSEUDO, _PSEUDO_HIST = _rx(SCOPE_END), _rx(PSEUDO_NEG), _rx(PSEUDO_HIST)
_SPLIT = re.compile(r"[.;:\n]|\b\d+\.\s")


def _blank(rx: re.Pattern, text: str) -> str:
    """Replace the matches of `rx` with spaces (offsets are kept)."""
    return rx.sub(lambda m: " " * len(m.group()), text)


def matchable(text: str) -> str:
    """Lower-case copy of `text` with the same length; IU's de-identification placeholders ("XXXX") blanked. IU's
    de-identification also masked ordinary words: "most XXXX representing pneumonia" is "most likely", so a masked
    word after "most" becomes the uncertainty cue "lkly"."""
    low = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    low = re.sub(r"\bmost(\s+)xxxx", lambda m: "most" + m.group(1) + "lkly", low)
    return re.sub("xxxx", "    ", low)


def clause_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each clause of `text`: split at . ; : line breaks and numbered items, white space trimmed."""
    spans, pos = [], 0
    for m in _SPLIT.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    out = []
    for a, b in spans:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            out.append((a, b))
    return out


def _last(rx: re.Pattern, text: str) -> int:
    """End of the last match of `rx` in `text`, or -1."""
    ends = [m.end() for m in rx.finditer(text)]
    return ends[-1] if ends else -1


def mention_status(clause: str, start: int, end: int, finding: str | None = None) -> str:
    """'positive', 'negative', 'uncertain' or 'historical' for the mention clause[start:end] of a lower-case clause.

    NegEx-style (Chapman et al., J Biomed Inform 2001): cues before the mention count from the last scope end
    ("but", "which", "with", ...); a negation outweighs weak uncertainty ("no opacity to suggest pneumonia"), an
    uncertainty phrase after the last negation outweighs it ("no pneumothorax, possible small effusion"), and
    "cannot exclude" is uncertain, not negative. Historical cues only apply to acute findings (ACUTE)."""
    before = _blank(_PSEUDO, clause[:start])
    after = clause[end:]
    cut = _SCOPE_END.search(after)
    after = after[:cut.start()] if cut else after
    pieces = list(_SCOPE_END.finditer(before))
    scope = before[pieces[-1].end():] if pieces else before
    unc_neg = _last(_UNC_NEG, scope)
    neg = _last(_PRE_NEG, _blank(_UNC_NEG, scope))
    if unc_neg > neg:
        return "uncertain"
    if neg >= 0:
        return "uncertain" if _last(_UNC_STRONG, scope) > neg else "negative"
    if _UNC_NEG.match(after.lstrip(" ,")) or _UNC_NEG.search(after[:40]):
        return "uncertain"
    if _POST_NEG.search(after):
        return "negative"
    if _UNC.search(scope) or _ANDOR.search(scope) or _POST_UNC.search(after) or \
            _UNC_STRONG.search(clause[start:end]):            # "heart size borderline enlarged"
        return "uncertain"
    if finding in ACUTE:
        hist_scope = _blank(_PSEUDO_HIST, scope)
        if _HIST.search(hist_scope) or _HIST_NEAR.search(hist_scope):
            return "historical"
    return "positive"


def mentions(text: str, patterns: dict[str, re.Pattern] | None = None):
    """Every vocabulary mention in `text`: (finding, status, clause_start, clause_end, start, end), offsets into
    `text`. `patterns` (finding -> compiled regex) replaces the vocabulary's own."""
    low = matchable(text or "")
    for a, b in clause_spans(low):
        clause = low[a:b]
        for finding, rx in (patterns or _MENTION).items():
            for m in rx.finditer(clause):
                yield finding, mention_status(clause, m.start(), m.end(), finding), a, b, a + m.start(), a + m.end()


def label_text(text: str) -> set[str]:
    """Positive vocabulary findings in free text (negated, uncertain and historical mentions excluded)."""
    return {f for f, status, *_ in mentions(text) if status == "positive"}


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


def mesh_finding(term: str) -> str | None:
    """One IU MeSH major tag ('Opacity/lung/base/left/mild') -> its vocabulary finding, or None."""
    head = term.split("/")[0].strip().lower()
    if head in _MESH_MAP:
        return _MESH_MAP[head]
    if head == "thickening" and "pleura" in term.lower():
        return "pleural thickening"
    return None


def map_mesh(mesh_terms: list[str]) -> set[str]:
    """IU MeSH major tags -> vocabulary findings (positive only)."""
    return {f for f in map(mesh_finding, mesh_terms) if f}


def finalize(findings: set[str]) -> list[str]:
    """Sorted findings; 'no finding' only when nothing else is positive."""
    pos = sorted(f for f in findings if f in FINDINGS)
    return pos if pos else [NO_FINDING]


def join(findings) -> str:
    return "; ".join(finalize(set(findings)))


def split(joined: str) -> list[str]:
    return [f for f in (joined or "").split("; ") if f]
