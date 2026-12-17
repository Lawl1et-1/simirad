import pytest

from simirad.vocab import NO_FINDING, finalize, join, label_text, map_label, map_mesh, split


@pytest.mark.parametrize("text,expected", [
    ("Mild cardiomegaly. Small left pleural effusion.", {"cardiomegaly", "effusion"}),
    ("No pneumothorax, pleural effusion, or focal consolidation.", set()),            # negated list
    ("Heart size is normal. No acute cardiopulmonary disease.", set()),
    ("Lungs are clear without focal consolidation.", set()),
    ("Pneumothorax is not seen. The effusion has resolved.", set()),                  # post-negation
    ("Possible right lower lobe pneumonia.", set()),                                   # uncertain
    ("Cannot exclude a small effusion.", set()),
    ("No effusion, with mild cardiomegaly.", {"cardiomegaly"}),                        # scope ends at 'with'
    ("No pneumothorax but there is a left basilar atelectasis.", {"atelectasis"}),     # scope ends at 'but'
    ("No change in the left lower lobe opacity.", {"opacity"}),                        # pseudo-negation
    ("Calcified granuloma in the right upper lobe.", {"granuloma"}),
    ("The cardiac silhouette is enlarged.", {"cardiomegaly"}),
    ("male 35yrs\nPTB in the left upper field", {"tuberculosis"}),                   # Shenzhen-style note
    ("XXXX-year-old with XXXX. No focal airspace disease.", set()),                  # IU placeholders
    ("1. Right upper lobe nodule. 2. No effusion.", {"nodule"}),                       # numbered impression
])
def test_label_text(text, expected):
    assert label_text(text) == expected


def test_structured_mappings():
    assert map_label("Pleural_Thickening") == "pleural thickening"
    assert map_label("No Finding") == NO_FINDING and map_label("NORMAL") == NO_FINDING
    assert map_label("bacteria") == "pneumonia" and map_label("Infiltration") == "infiltration"
    assert map_label("Support Devices") is None
    assert map_mesh(["Opacity/lung/base/left/mild", "Calcified Granuloma/lung/upper lobe/right",
                     "Lung/hypoinflation/mild", "Thoracic Vertebrae/degenerative"]) == {"opacity", "granuloma"}
    assert map_mesh(["normal"]) == {NO_FINDING}
    assert map_mesh(["Thickening/pleura/apex"]) == {"pleural thickening"}


def test_finalize_and_join():
    assert finalize(set()) == [NO_FINDING]
    assert finalize({NO_FINDING, "effusion"}) == ["effusion"]        # a finding overrides 'no finding'
    assert join({"nodule", "effusion"}) == "effusion; nodule"
    assert split("effusion; nodule") == ["effusion", "nodule"] and split("") == []
