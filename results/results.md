## Retrieval results (radiology benchmark)

Relevant = same label as the query. Exact cosine search over the archive split; queries are the held-out test split.

| dataset | model | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| chestmnist | chance | 0.303 | 0.303 | 0.303 | 0.303 |
| chestmnist | biomedclip | 0.365 | 0.353 | 0.355 | 0.352 |
| chestmnist | resnet50 | 0.365 | 0.356 | 0.354 | 0.327 |
| pneumoniamnist | chance | 0.561 | 0.561 | 0.561 | 0.561 |
| pneumoniamnist | biomedclip | 0.897 | 0.896 | 0.891 | 0.743 |
| pneumoniamnist | resnet50 | 0.840 | 0.842 | 0.834 | 0.698 |
| MEAN (macro) | chance | 0.432 | 0.432 | 0.432 | 0.432 |
| MEAN (macro) | biomedclip | 0.631 | 0.624 | 0.623 | 0.548 |
| MEAN (macro) | resnet50 | 0.602 | 0.599 | 0.594 | 0.513 |

### Split sizes

| dataset | n_archive | n_queries | n_labels |
|---|---|---|---|
| chestmnist | 20000 | 1000 | 415 |
| pneumoniamnist | 4708 | 624 | 2 |

### biomedclip minus resnet50 (paired bootstrap, 95% CI over queries)

Positive = the first model is better. An interval that excludes 0 means the difference is unlikely to be resampling noise.

| dataset | P@10 diff | mAP diff |
|---|---|---|
| chestmnist | +0.001 [-0.010, +0.012] | +0.025 [+0.022, +0.028] |
| pneumoniamnist | +0.057 [+0.041, +0.073] | +0.046 [+0.032, +0.058] |

### Multi-label datasets, relaxed relevance

A retrieved exam counts as relevant if it shares at least one finding with the query (two 'no finding' exams also match).

| dataset | model | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| chestmnist | chance | 0.353 | 0.353 | 0.353 | 0.353 |
| chestmnist | biomedclip | 0.450 | 0.437 | 0.440 | 0.411 |
| chestmnist | resnet50 | 0.444 | 0.426 | 0.422 | 0.379 |

## Combined archive (one index over the benchmark datasets)

24,708 archive exams, 1,624 queries. P@10 counts a hit only if dataset AND label match; same-archive@10 is the share of the top-10 drawn from the query's own dataset. Latency = single-query search on CPU (FAISS), excluding the image encoder.

| model | P@10 (combined) | same-archive@10 | flat ms/query | HNSW ms/query | HNSW recall@10 | HNSW build s |
|---|---|---|---|---|---|---|
| biomedclip | 0.546 | 0.983 | 6.825 | 0.547 | 0.999 | 5.440 |
| resnet50 | 0.526 | 0.981 | 27.239 | 1.493 | 0.999 | 24.378 |
