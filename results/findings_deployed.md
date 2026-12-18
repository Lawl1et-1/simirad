## The app's image search as deployed

The app's image search as deployed, on the test queries: the image-type check (refused queries count as no
    hit), then the similarity threshold per archive on the query's best visual match (an archive below it shows
    nothing), then the ranking: visual BiomedCLIP (same appearance) or projected RAD-DINO (same findings). P@10 for the
    query's findings, micro over (query, finding) pairs, with 95% patient-clustered intervals.

### Local app (all five sources, head trained on all five)

Test queries: 2079; refused by the image-type check: 3; with at least one archive gated by its similarity threshold: 1703. The archive gate is the same for both rankings.

| ranking | P@10 (guard applied) | difference |
|---|---|---|
| same appearance (visual BiomedCLIP) | 0.439 [0.393, 0.501] |  |
| same findings (projected raddino) | 0.500 [0.450, 0.566] | 0.062 [0.049, 0.075] |

### Public demo (IU X-Ray, NIH, Kermany; head trained on them only; the public guard)

Test queries: 1919; refused by the image-type check: 3; with at least one archive gated by its similarity threshold: 1187. The archive gate is the same for both rankings.

| ranking | P@10 (guard applied) | difference |
|---|---|---|
| same appearance (visual BiomedCLIP) | 0.426 [0.377, 0.488] |  |
| same findings (projected raddino) | 0.473 [0.423, 0.537] | 0.047 [0.036, 0.060] |
