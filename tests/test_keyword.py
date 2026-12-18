import numpy as np
import pandas as pd
import pytest

from simirad.keyword import KeywordIndex, fold, parse_query, rank, report_evidence, structured_evidence, tokens


@pytest.mark.parametrize("text,include,exclude,mode,unused", [
    ("pneumonia", ["pneumonia"], [], None, []),
    ("Pleural effusions", ["effusion"], [], None, []),                       # plural, multi-word synonym
    ("enlarged heart", ["cardiomegaly"], [], None, []),
    ("TB", ["tuberculosis"], [], None, []),
    ("pneumonitis", ["pneumonia"], [], None, []),
    ("effusion and cardiomegaly", ["effusion", "cardiomegaly"], [], "all", []),
    ("effusion or nodules", ["effusion", "nodule"], [], "any", []),
    ("effusion without pneumothorax", ["effusion"], ["pneumothorax"], None, []),
    ("no pneumothorax but effusion", ["effusion"], ["pneumothorax"], None, []),    # 'but' ends the negation
    ("-pneumonia effusion", ["effusion"], ["pneumonia"], None, []),               # '-' excludes one finding
    ("épanchement pleural sans pneumothorax", ["effusion"], ["pneumothorax"], None, []),
    ("pas de pneumonie", [], ["pneumonia"], None, []),
    ("cardiomégalie et œdème pulmonaire", ["cardiomegaly", "edema"], [], "all", []),
    ("l'épanchement", ["effusion"], [], None, []),
    ("pneumonie virale", ["viral pneumonia"], [], None, []),
    ("no finding", ["no finding"], [], None, []),                           # a form, not a negation
    ("normal chest x-ray", ["no finding"], [], None, []),
    ("small left lower lobe pneumonia", ["pneumonia"], [], None, ["small", "left", "lower", "lobe"]),
    ("pacemaker", [], [], None, ["pacemaker"]),
])
def test_parse_query(text, include, exclude, mode, unused):
    q = parse_query(text)
    assert (q.include, q.exclude, q.mode, q.unused) == (include, exclude, mode, unused)


def test_fold_and_tokens():
    assert fold("Œdème Épanchement") == "oedeme epanchement"
    assert tokens("X-ray: left-sided effusion; no PTX") == ["x", "ray", "left", "sided", "effusion", ";", "no", "ptx"]


@pytest.mark.parametrize("impression,expected", [
    ("No pneumonia.", []),
    ("Without evidence of pneumonia.", []),
    ("There is no focal airspace opacity to suggest pneumonia.", []),
    ("Interval resolution of the right lower lobe pneumonia.", []),
    ("Pneumonia is unlikely.", []),
    ("This may represent pneumonia.", ["uncertain"]),                      # possible, ranked below definite
    ("Pneumonia cannot be excluded.", ["uncertain"]),
    ("Sequela of prior pneumonia.", ["historical"]),
    ("Right lower lobe pneumonia.", ["positive"]),
    ("No change in the right lower lobe pneumonia.", ["positive"]),        # pseudo-negation
])
def test_report_negation_and_uncertainty(impression, expected):
    row = {"dataset": "iu_xray", "indication": "Rule out pneumonia.", "findings": "", "impression": impression}
    assert [e.status for c, e in report_evidence(row) if c == "pneumonia"] == expected


def test_report_evidence_points_at_the_sentence():
    row = {"findings": "Heart size normal. Small right pleural effusion.", "impression": ""}
    [(c, e)] = report_evidence(row)
    assert c == "effusion" and e.field == "findings" and e.detail == "Small right pleural effusion"
    assert e.detail[e.span[0]:e.span[1]] == "effusion"
    assert row["findings"][e.offsets[0]:e.offsets[1]] == e.detail
    tb = {"report": "PTB in the left upper field; old healed tuberculosis on the right"}   # no sections: the note
    assert [(c, e.status) for c, e in report_evidence(tb)] == [("tuberculosis", "positive"),
                                                              ("tuberculosis", "historical")]


def test_structured_evidence():
    nih = structured_evidence({"label": "Effusion|Pleural_Thickening"})
    assert [(c, e.kind, e.detail) for c, e in nih] == [("effusion", "label", "Effusion"),
                                                       ("pleural thickening", "label", "Pleural_Thickening")]
    kermany = {c for c, _ in structured_evidence({"label": "bacterial pneumonia"})}
    assert kermany == {"pneumonia", "bacterial pneumonia"}
    iu = structured_evidence({"label": "cardiomegaly", "mesh": "Cardiomegaly/borderline; Opacity/lung/base"})
    assert [(c, e.kind, e.status) for c, e in iu] == [("cardiomegaly", "mesh", "uncertain"),
                                                     ("opacity", "mesh", "positive")]
    assert structured_evidence({"label": "normal", "mesh": "No Indexing"}) == []


def _meta():
    rows = [  # dataset, label, mesh, findings, impression
        ("iu_xray", "x", "Pleural Effusion/right", "Small right pleural effusion.", "Mild cardiomegaly."),
        ("iu_xray", "x", "normal", "No effusion.", "Normal chest."),
        ("iu_xray", "x", "Opacity/lung", "Blunting which could represent a small effusion.", ""),
        ("nih_cxr14", "Effusion|Cardiomegaly", "", "", ""),
        ("nih_cxr14", "Effusion|Pneumothorax", "", "", ""),
        ("nih_cxr14", "No Finding", "", "", ""),
    ]
    return pd.DataFrame([{"dataset": d, "label": lab, "mesh": m, "findings": f, "impression": i, "indication": "",
                          "report": ""} for d, lab, m, f, i in rows])


def test_search_modes_counts_and_ranking():
    kw = KeywordIndex(_meta())
    r = kw.search(parse_query("effusion"))
    assert [m.row for m in r.matches] == [0, 3, 4, 2]               # definite (sources alternate), then possible
    assert r.counts == {"iu_xray": {"definite": 1, "possible": 1}, "nih_cxr14": {"definite": 2, "possible": 0}}
    assert [m.row for m in kw.search(parse_query("effusion and cardiomegaly")).matches] == [0, 3]
    anym = kw.search(parse_query("pneumothorax or cardiomegaly")).matches
    assert [m.row for m in anym] == [0, 3, 4] and all(m.n == 1 for m in anym)
    assert [m.row for m in kw.search(parse_query("effusion without pneumothorax")).matches] == [0, 3, 2]
    assert [m.row for m in kw.search(parse_query("effusion"), mode="any",
                                     mask=np.array([0, 0, 1, 1, 0, 0], bool)).matches] == [3, 2]
    sim = np.array([0.1, 0.0, 0.9, 0.2, 0.8, 0.0])
    assert [m.row for m in kw.search(parse_query("effusion"), similarity=sim).matches] == [4, 3, 0, 2]
    normal = kw.search(parse_query("normal")).matches
    assert sorted(m.row for m in normal) == [1, 5]
    assert kw.report_datasets == {"iu_xray"}
    assert kw.search(parse_query("pas de pneumonie")).matches == []   # nothing to look for


def test_rank_with_any_puts_more_findings_first():
    from simirad.keyword import Match
    ms = [Match(0, "definite", 1, {}), Match(1, "definite", 2, {}), Match(2, "possible", 2, {})]
    assert [m.row for m in rank(ms, np.array(["a", "a", "a"]))] == [1, 0, 2]


@pytest.mark.parametrize("text,finding,status", [      # the error patterns found by the first check
    ("No focal consolidation, suspicious pulmonary opacity, pneumothorax or pleural effusion.", "effusion", "negative"),
    ("There are no suspicious pulmonary nodules.", "nodule", "negative"),
    ("There is a suspicious nodule in the right upper lobe.", "nodule", "positive"),
    ("Left lower lobe airspace disease suspicious for pneumonia.", "pneumonia", "uncertain"),
    ("Heart size XXXX borderline enlarged.", "cardiomegaly", "uncertain"),
    ("It would be difficult to completely exclude a superimposed pneumonia.", "pneumonia", "uncertain"),
    ("Mild scarring and/or atelectasis in the lung bases.", "atelectasis", "uncertain"),
    ("Atelectasis and/or scarring.", "atelectasis", "uncertain"),
    ("No pneumothorax and/or effusion.", "effusion", "negative"),
    ("Bilateral large pleural effusion, possibly from pleuritis.", "effusion", "positive"),
    ("Opacity, possibly atelectasis.", "opacity", "positive"),
    ("Pneumonia is likely.", "pneumonia", "uncertain"),
    ("Lungs demonstrate left upper lobe airspace disease most XXXX pneumonia.", "pneumonia", "uncertain"),
])
def test_rules_fixed_after_the_first_check(text, finding, status):
    from simirad.vocab import mentions
    assert [s for f, s, *_ in mentions(text) if f == finding] == [status]


def test_check_helpers():
    from simirad.keyword import check_table, mention_sample, wilson
    lo, hi = wilson(50, 50)
    assert hi == pytest.approx(1.0) and 0.92 < lo < 0.94
    mentions = pd.DataFrame({"study_id": [f"s{i}" for i in range(30)], "section": "findings", "finding": "effusion",
                             "rule": ["positive"] * 10 + ["uncertain"] * 10 + ["negative"] * 10,
                             "clause": "x", "start": 0, "end": 1})
    first = mention_sample(mentions, {"definite": 4, "possible": 4, "negated": 4}, seed=1)
    second = mention_sample(mentions, {"definite": 6, "possible": 6, "negated": 6}, seed=2, exclude=first)
    assert len(first) == 12 and len(second) == 18 and not set(first["study_id"]) & set(second["study_id"])
    judged = first.assign(judgment=first["rule"].map({"positive": "present", "uncertain": "absent",
                                                      "negative": "absent"}))
    t = check_table(judged).set_index("stratum")
    assert list(t["correct"]) == [4, 0, 4] and list(t["n"]) == [4, 4, 4]
