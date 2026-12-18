## Image search in Chrome vs the Python app: rank by findings

50 random held-out queries of the public sources, the real page (docs/demo, local copy of the public archive's assets, wasm, one thread) and the Python app's hosted mode, same archive and guard, k = 5 and 10, one result per patient.

| queries | same decision | embedding cosine mean | embedding cosine min | same top-1 | same top-5 list | top-5 overlap | top-10 overlap | mean |score diff| | backend | ranking |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | wasm | findings |
