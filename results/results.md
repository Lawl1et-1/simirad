## Retrieval results

Relevant = same label as the query. Exact cosine search over the archive split; queries are the held-out test split.

| dataset | model | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| chestmnist | chance | 0.303 | 0.303 | 0.303 | 0.303 |
| chestmnist | biomedclip | 0.365 | 0.353 | 0.355 | 0.352 |
| chestmnist | resnet50 | 0.365 | 0.356 | 0.354 | 0.327 |
| pneumoniamnist | chance | 0.561 | 0.561 | 0.561 | 0.561 |
| pneumoniamnist | biomedclip | 0.897 | 0.896 | 0.891 | 0.743 |
| pneumoniamnist | resnet50 | 0.840 | 0.842 | 0.834 | 0.698 |
| dermamnist | chance | 0.484 | 0.484 | 0.484 | 0.484 |
| dermamnist | biomedclip | 0.789 | 0.724 | 0.706 | 0.575 |
| dermamnist | resnet50 | 0.756 | 0.686 | 0.670 | 0.533 |
| MEAN (macro) | chance | 0.449 | 0.449 | 0.449 | 0.449 |
| MEAN (macro) | biomedclip | 0.684 | 0.657 | 0.651 | 0.557 |
| MEAN (macro) | resnet50 | 0.654 | 0.628 | 0.619 | 0.519 |

### Split sizes

| dataset | n_archive | n_queries | n_labels |
|---|---|---|---|
| chestmnist | 20000 | 1000 | 415 |
| pneumoniamnist | 4708 | 624 | 2 |
| dermamnist | 7007 | 1000 | 7 |

### biomedclip minus resnet50 (paired bootstrap, 95% CI over queries)

Positive = the first model is better. An interval that excludes 0 means the difference is unlikely to be resampling noise.

| dataset | P@10 diff | mAP diff |
|---|---|---|
| chestmnist | +0.001 [-0.010, +0.012] | +0.025 [+0.022, +0.028] |
| pneumoniamnist | +0.057 [+0.041, +0.073] | +0.046 [+0.032, +0.058] |
| dermamnist | +0.036 [+0.024, +0.048] | +0.042 [+0.038, +0.046] |

### Multi-label datasets, relaxed relevance

A retrieved exam counts as relevant if it shares at least one finding with the query (two 'no finding' exams also match).

| dataset | model | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| chestmnist | chance | 0.353 | 0.353 | 0.353 | 0.353 |
| chestmnist | biomedclip | 0.450 | 0.437 | 0.440 | 0.411 |
| chestmnist | resnet50 | 0.444 | 0.426 | 0.422 | 0.379 |

## Combined archive (one index over all datasets, as in the app)

31,715 archive exams, 2,624 queries. P@10 counts a hit only if dataset AND label match; same-archive@10 is the share of the top-10 drawn from the query's own dataset. Latency = single-query search on CPU (FAISS), excluding the image encoder.

| model | P@10 (combined) | same-archive@10 | flat ms/query | HNSW ms/query | HNSW recall@10 | HNSW build s |
|---|---|---|---|---|---|---|
| biomedclip | 0.607 | 0.990 | 5.997 | 0.441 | 0.999 | 5.336 |
| resnet50 | 0.581 | 0.988 | 24.447 | 1.067 | 0.999 | 24.110 |
