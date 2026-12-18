## Region features for the browser

300 region searches (random boxes of 1-4 x 1-4 cells on 150 validation queries of the public sources), compressed archive features vs the full float16 features the Python app uses. Compression: uncentred PCA to `dims`, then `bits` per value with one scale per component. "Shown": the list the app displays (k = 5, one result per patient).

| dims | bits | variance kept | MB | same raw top-1 | same shown top-1 | same shown list (k=5) |
|---|---|---|---|---|---|---|
| 64 | 8 | 0.97819 | 45.700 | 0.723 | 0.723 | 0.047 |
| 96 | 8 | 0.99514 | 68.600 | 0.893 | 0.893 | 0.310 |
| 128 | 8 | 0.99992 | 91.400 | 0.977 | 0.977 | 0.763 |
| 160 | 8 | 0.99996 | 114.300 | 0.977 | 0.977 | 0.760 |
| 192 | 8 | 0.99997 | 137.200 | 0.977 | 0.977 | 0.760 |
| 256 | 8 | 0.99999 | 182.900 | 0.977 | 0.977 | 0.760 |
| 128 | 4 | 0.99992 | 45.700 | 0.663 | 0.663 | 0.017 |

### Precision of the stored values (128 dimensions)

With int8 (one scale per component, set by its largest value) the agreement stops at 97.7% whatever the number of
dimensions: the 7 differing top results of 300 are int8 rounding of near-ties (full-feature score gaps 2e-5 to 7e-4),
not missing dimensions. Stored as float16, the same 128 dimensions reproduce the Python app
(`scripts/web_regions_precision.py`):

| dims | storage | MB | same shown top-1 | same shown list (k=5) |
|---|---|---|---|---|
| 128 | float16 | 182.9 | 300/300 | 297/300 |
| 128 | int8, scale = 99.9th percentile | 91.4 | 297/300 | 229/300 |
| 128 | int8, scale = 99.99th percentile | 91.4 | 294/300 | 235/300 |
| 128 | int8, scale = max | 91.4 | 293/300 | 229/300 |

**The browser demo uses 128 dimensions in float16 (183 MB, downloaded on the first region search only).**
