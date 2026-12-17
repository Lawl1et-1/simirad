import numpy as np
import pandas as pd
from PIL import Image

from simirad.app import render_cards


def _rows():
    return pd.DataFrame([
        {"rank": 1, "score": 0.91234, "dataset": "iu_xray", "label": "abnormal", "study_id": "CXR12",
         "indication": "Cough", "comparison": "None.", "findings": "Mild cardiomegaly <script>alert(1)</script>",
         "impression": "Cardiomegaly & small effusion.", "mesh": "Cardiomegaly/mild", "report": "x"},
        {"rank": 2, "score": 0.8, "dataset": "pneumoniamnist", "label": "pneumonia", "study_id": "",
         "indication": "", "comparison": "", "findings": "", "impression": "", "mesh": "", "report": ""},
        {"rank": 3, "score": 0.7, "dataset": "local", "label": "nodule", "study_id": "", "indication": "",
         "comparison": "", "findings": "", "impression": "", "mesh": "", "report": "Line one\nLine <two>"},
    ])


def test_cards_show_report_next_to_image_and_escape_text():
    imgs = [Image.fromarray(np.zeros((40, 30), np.uint8))] * 3
    html = render_cards(_rows(), imgs)
    assert html.count("<img src='data:image/jpeg;base64,") == 3
    assert "<script>" not in html and "&lt;script&gt;" in html          # report text is escaped
    assert "Cardiomegaly &amp; small effusion." in html
    assert "<b>Findings:</b>" in html and "<b>Impression:</b>" in html and "<b>Indication:</b>" in html
    assert "a different patient" in html                                  # never confused with the query
    assert "study CXR12" in html and "0.912" in html and "IU X-Ray" in html
    assert "No report in this archive" in html                            # MedMNIST row: label only
    assert "Line one<br>Line &lt;two&gt;" in html                         # generic free-text report
    assert "<b>MeSH:</b> Cardiomegaly/mild" in html

