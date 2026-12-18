## Keyword search in Chrome vs the Python app

The web page (docs/demo, local copy of the public archive's assets, wasm) and the Python app on the same public archive: the exams shown (k = 5 and 10, one per patient, reports first), their tiers (definite / possible) and the summary text. 54 finding queries (each with 'all' and 'any'), and 20 queries combining a finding with a held-out image (ranked by similarity, which the browser computes with its own model).

| queries | same list (k = 5) | same list (k = 10) | same tiers (k = 5) | same summary |
|---|---|---|---|---|
| finding only | 100% | 100% | 100% | 100% |
| with an image | 100% | 100% | 100% | 100% |
