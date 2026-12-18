## Heatmap sanity check (deletion test, validation queries, 5 x 5 occlusion grid)

Each validation query is paired with its most similar archive image. Hiding the 20 hottest of 196 query cells (by the pair's heatmap) should lower the similarity more than hiding as many random cells.

| source | pairs | similarity drop, heatmap cells | similarity drop, random cells | heatmap drop larger |
|---|---|---|---|---|
| iu_xray | 40 | 0.129 | 0.061 | 92% |
| kermany | 40 | 0.134 | 0.043 | 98% |
| nih_cxr14 | 40 | 0.194 | 0.116 | 85% |
| shenzhen | 40 | 0.192 | 0.077 | 88% |
| ALL | 160 | 0.163 | 0.080 | 91% |

Method chosen beforehand on other validation images (96 pairs; share of pairs where the heatmap's drop is larger): Grad-CAM (last ViT block) 46%, gradient x activation 78%, occlusion 7x7 94%. Sources whose validation images were all in that selection sample are not in this table.
