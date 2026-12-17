# Optional extra benchmark: NON-RADIOLOGY

> These datasets are **not radiology** (DermaMNIST = dermoscopy photographs of skin lesions). They are not in SimiRad's archive and not part of its main results; they only show how the same retrieval method behaves on another image type.

Relevant = same label as the query. Exact cosine search over the archive split; queries are the held-out test split.

| dataset | model | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| dermamnist | chance | 0.484 | 0.484 | 0.484 | 0.484 |
| dermamnist | biomedclip | 0.789 | 0.724 | 0.706 | 0.575 |
| dermamnist | resnet50 | 0.756 | 0.686 | 0.670 | 0.533 |

### Split sizes

| dataset | n_archive | n_queries | n_labels |
|---|---|---|---|
| dermamnist | 7007 | 1000 | 7 |

### biomedclip minus resnet50 (paired bootstrap, 95% CI over queries)

Positive = the first model is better. An interval that excludes 0 means the difference is unlikely to be resampling noise.

| dataset | P@10 diff | mAP diff |
|---|---|---|
| dermamnist | +0.036 [+0.024, +0.048] | +0.042 [+0.038, +0.046] |
