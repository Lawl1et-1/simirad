# SimiRad: find similar past exams

SimiRad is a research demo of **content-based retrieval for chest X-rays**. Give it a chest X-ray and it returns
the most visually similar exams from a multi-institution archive, each shown **next to its radiology report or
clinical note** when the source has one, with its institution, view, normalized findings and a similarity score.

It is meant to **assist** a radiologist ("show me past cases that look like this one, and what was reported for
them"). **It never diagnoses**, and the retrieved reports belong to other, archived patients.

**Live demo, running in your browser:** https://lawl1et-1.github.io/simirad/demo/ (also embedded on the project page
**https://lawl1et-1.github.io/simirad/**; English or French, dark or light). Your images never leave your device.

> [!WARNING]
> **Research prototype, not a medical device.** No regulatory clearance (CE/FDA); not validated for clinical use; must
> not be used for diagnosis, treatment or triage. Retrieved reports and labels describe other patients. Indexing a
> real hospital archive requires **ethics / IRB approval**, a data-protection basis (e.g. GDPR) and **anonymization**.

![SimiRad: a chest X-ray query on the left; on the right, the most similar archived exams, each with its report, institution, view and findings](docs/assets/results.jpg)

<sub>The browser demo at a desktop width (dark theme): a held-out IU X-Ray query and its most similar archived exams;
exams with a report are listed first and keep their similarity rank. IU X-Ray: Indiana University Chest X-ray Collection, Open-i /
U.S. National Library of Medicine, [CC BY-NC-ND 4.0](http://creativecommons.org/licenses/by-nc-nd/4.0/). NIH
ChestX-ray14: NIH Clinical Center, https://nihcc.app.box.com/v/ChestXray-NIHCC (Wang et al., CVPR 2017). Kermany et
al. (CC BY 4.0) and DermaMNIST (MedMNIST v2, from HAM10000; CC BY-NC 4.0) in the example strip. Shown downscaled.</sub>

## The archive: five chest X-ray sources, five institutions

| Source | Institution | In the archive | Labels | Text | Licence / terms |
|---|---|---|---|---|---|
| IU X-Ray | Indiana University hospital network, USA | 6,732 images, frontal + lateral | MeSH-coded findings | full report | CC BY-NC-ND 4.0 |
| NIH ChestX-ray14 (subset) | NIH Clinical Center, Bethesda, USA | 3,691 images, frontal | 14 NLP-mined findings | none | unrestricted, cite + acknowledge |
| Kermany | Guangzhou Women and Children's Medical Center, China | 4,156 images, pediatric, frontal | normal / bacterial / viral pneumonia | none | CC BY 4.0 |
| Montgomery | Montgomery County TB program, Maryland, USA | 101 images, frontal | normal / tuberculosis | clinical note | NLM: research use, no redistribution |
| Shenzhen | Shenzhen No.3 People's Hospital, China | 441 images, frontal | normal / tuberculosis | clinical note | NLM: research use, no redistribution |

**15,121 archive images** in one FAISS index. Every source is converted to one schema (institution, view,
patient, normalized findings with negation handled, report, split) and every download is checked against the
publisher's checksum, or, for the NLM TB sets fetched from a mirror, byte-for-byte against NLM's official
archive. Sizes, licences, citations, verification, splits and known biases are in **[DATA.md](DATA.md)**.

- **What is not in the archive.** MedMNIST (ChestMNIST, PneumoniaMNIST) remains the quantitative benchmark;
  these are downsampled copies of the NIH and Kermany images, so they are not indexed. DermaMNIST is not
  radiology: it is only an optional extra benchmark.
- **Licence terms.** IU X-Ray is non-commercial. The NLM TB sets ask not to share the data outside your research
  group: their images are never in this repo (disable them with `enabled: false` if your audience is external).
- **Scope.** This is about 15k images. It shows that retrieval works across hospitals; it is **not a large-scale or
  clinical validation**.

## How it works

```
image -> BiomedCLIP image encoder (512-d) -> [guard: is it a chest X-ray?] -> [per-archive similarity threshold]
      -> rank: same findings (RAD-DINO 518 px -> projection head, 256-d cosine; default)
             | same appearance (BiomedCLIP cosine, FAISS)
      -> [one result per patient] -> cards: image + report + metadata
optional: finding keywords (labels, MeSH tags and report sentences, negation-aware; alone or with the image)
          | region of the query (patch features)
          | similarity heatmaps on the query and each result (occlusion)
          | the model's estimate of the query's findings; "match the predicted findings" (keyword search)
```

| Part | Choice |
|---|---|
| Embeddings | [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) image tower (zero-shot, default) |
| Ranking | "Same findings" (default): [RAD-DINO](https://huggingface.co/microsoft/rad-dino) + a projection head trained for findings on the archive splits (`src/simirad/projected.py`); "Same appearance": BiomedCLIP cosine |
| Baselines | ImageNet ResNet50; BiomedCLIP with its last 2 blocks fine-tuned on NIH (`simirad-finetune`) |
| Index | FAISS `IndexFlatIP` (exact) or `IndexHNSWFlat`; parquet metadata (institution, view, patient, findings, report) |
| Guard | "Unsupported image type" (k-NN out-of-distribution check) and "No similar exam found" (per-archive similarity threshold), calibrated on validation splits |
| Diversification | at most one image per patient (or study) and no near-duplicates in the top-k |
| Explanations | occlusion heatmaps on the query and each result, checked with a deletion test on validation images |
| Region search | 7 x 7 grid of projected patch features per archive image (`simirad-region-index`), aligned comparison with a one-cell shift |
| Keyword search | the archive's own labels, MeSH tags and report sentences: negation and uncertainty handled, synonyms in English and French, several findings (all / any), the matching label or sentence shown on each card; with an image, matching exams ranked by similarity. The BiomedCLIP text tower stays as an opt-in fallback (weak) |
| Finding estimate | a small classifier on the BiomedCLIP embedding (18 findings), trained on the archive splits, thresholds on validation: shown as a model estimate, not a diagnosis; "Match the predicted findings" (opt-in) passes its confident findings to keyword search ([Same finding as my X-ray](#same-finding-as-my-x-ray-finding-based-retrieval)) |
| UI | Gradio in English or French (`?lang=fr`), light or dark (`?__theme=dark`): examples strip, PNG/JPG/DICOM upload, filters by source and by finding (optional, empty by default), result cards with the report first |
| Browser demo | the same app in plain HTML/JavaScript on GitHub Pages: ONNX models run by onnxruntime-web (WebGPU or WebAssembly), public archive from a Hugging Face dataset repo ([Online demo](#online-demo-runs-in-your-browser)) |

## Key results

6 unsupported image types, 4,556 images: **0 accepted** (AUROC 1.000 for every type). Genuine held-out chest X-rays: 99.7% to
100.0% pass the image-type check.

* **Retrieval holds up across hospitals for the same population, not across age groups.**
  - Shenzhen queries searched in Montgomery's archive lose 0.037 mAP
    ([+0.019, +0.056]): same TB/normal labels, another
    country.
  - NIH queries searched in IU X-Ray lose 0.036
    ([+0.029, +0.044]): adult findings, another US hospital.
  - Adult queries in the pediatric archive lose 0.21.
  - BiomedCLIP beats ResNet50 within every institution (mean same-institution mAP 0.548 vs
    0.518).
* **Under image changes, the exact neighbours shift but the kind of neighbours holds.**
  - Mild changes (5 degree rotation, +-30% contrast, gamma, JPEG q50) keep only
    30% to 66% of the identical top-10
    images: the archive holds many near-equally similar X-rays.
  - Label precision barely moves under those changes (P@10 change -0.022
    to +0.003).
  - Heavy degradation (JPEG q10, 64 px, 15 degrees) costs 0.09 to 0.15.
  - BiomedCLIP tolerates compression far better than ResNet50 (JPEG q50: 44% vs
    11% of the top-10 kept).
  - Showing one result per patient removes the 1.7 repeat images
    of an already shown NIH patient per top-10.
* **Fine-tuning on one hospital helps adults a little and hurts children.**
  - Fine-tuned on NIH, own-archive mAP goes up +0.008 on NIH and
    +0.009 on IU X-Ray, but down
    -0.016 on the pediatric Kermany archive (all three CIs
    exclude 0).
  - Over all 23 query/archive pairs, 14 improve and 4 get worse.
  - The gains are small and not universal, so the app keeps the zero-shot model.
* **The heatmaps track the score; keyword search finds what the reports say; model-based text search is weak.**
  - Hiding a heatmap's hottest regions lowers the similarity more than hiding random regions in 96% of 160
    held-out validation pairs (occlusion; Grad-CAM failed the same test).
  - Keyword search reads the reports' negations correctly (90 of 90 negated mentions checked on held-out IU
    sentences) and, with the rules fixed after a first round, 79 of 80 of its matches name the finding as present
    or uncertain ([results/keyword_search.md](results/keyword_search.md)).
  - The model-based text search ranks the named finding above chance within one source for 16 of 17 findings, but
    only modestly (mean AP 0.23 vs 0.15), so it is now an opt-in fallback.
* **A chest X-ray encoder with a trained projection finds the same finding more often.** Projected RAD-DINO raises
  P@10 for the query's findings from 0.440 to 0.502 (+0.063 [+0.050, +0.076]), also on sources it never saw in
  pretraining; tuberculosis gains the most, and seven findings do not clearly improve. The app's opt-in "match the
  predicted findings" gains +0.010 (mostly tuberculosis and pneumonia). Projected RAD-DINO is now the default
  ranking ("same findings"), in the app and in the browser demo; "same appearance" (BiomedCLIP) is one click away
  ([details](#same-finding-as-my-x-ray-finding-based-retrieval)).
* **BiomedCLIP degrades less across hospitals than ResNet50.** Its drop is smaller for Shenzhen -> Montgomery
  (0.037 vs 0.056),
  IU -> NIH (0.007 vs 0.027)
  and adult -> pediatric (0.212 vs 0.315).

## Guard: "Unsupported image type" and "No similar exam found"

Every query is checked before any result is shown:

1. **Image-type check**: the mean cosine similarity to its 10 nearest images in the whole archive (k-NN
   out-of-distribution detection, Sun et al., ICML 2022). Below the threshold: **"Unsupported image type"**.
2. **Similarity threshold per archive**: weaker results are hidden; if none is left: **"No similar exam found"**.

**Calibration (`simirad-calibrate`).**

- **Data.** Only the **combined validation splits** (1,374
  images) are used, never test queries.
- **Thresholds.** Each threshold is a split-conformal alpha-quantile (alpha = 0.01), so a genuine query
  resembling the validation data is wrongly refused with probability at most about alpha per check. The
  image-type threshold is the lowest per-archive value (0.8595).
- **Small archives.** Montgomery's validation split has only 16 images, so its threshold can only guarantee an
  effective alpha of 1/17 (6%), and its archive has just 101 images.

| Archive | Validation images | Image-type threshold | Similarity threshold | Effective alpha |
|---|---|---|---|---|
| IU X-Ray | 410 | 0.8831 | 0.8962 | 0.010 |
| NIH ChestX-ray14 | 341 | 0.8595 | 0.8951 | 0.009 |
| Kermany | 525 | 0.9154 | 0.9253 | 0.009 |
| Montgomery | 16 | 0.8987 | 0.9383 | 0.059 |
| Shenzhen | 82 | 0.8910 | 0.9084 | 0.012 |

Held-out test queries, with the archive filter set to their own archive (top-5):

| Query source | n | Passed type check | Answered |
|---|---|---|---|
| IU X-Ray | 328 | 1.000 | 1.000 |
| NIH ChestX-ray14 | 967 | 0.997 | 0.988 |
| Kermany | 624 | 1.000 | 0.998 |
| Montgomery | 21 | 1.000 | 0.857 |
| Shenzhen | 139 | 1.000 | 1.000 |

Images of other types (MedMNIST test splits, MD5-verified; never used to set a threshold):

| Image type | n | Refused | AUROC |
|---|---|---|---|
| dermoscopy (dermamnist 224 px) | 1,000 | 1.000 | 1.0000 |
| breast ultrasound (breastmnist 224 px) | 156 | 1.000 | 1.0000 |
| fundus photo (retinamnist 224 px) | 400 | 1.000 | 1.0000 |
| abdominal ct (organamnist 64 px) | 1,000 | 1.000 | 1.0000 |
| retinal oct (octmnist 64 px) | 1,000 | 1.000 | 1.0000 |
| blood microscopy (bloodmnist 64 px) | 1,000 | 1.000 | 1.0000 |

Spot checks (refused too): a photo of a person, a brain MRI slice, a logo, a blank image and random noise; see
[`results/guard.md`](results/guard.md). The thresholds live next to the index (`guard.json`, with a fingerprint of
the archive). The app refuses to start if they do not match; re-run `simirad-calibrate` after every `simirad-index`.

![Guard: validation (blue) sets the thresholds, held-out test (green), unsupported image types (red)](results/guard_scores.png)

## Cross-institution evaluation

How it was measured:

- **Queries and archives.** Queries are each source's held-out test split; archives are each source's archive split.
- **Relevance.** A retrieved image is relevant if it shares a finding with the query in the common vocabulary
  ("no finding" matches "no finding").
- **Drops.** A drop compares **the same queries** in their own archive and in another hospital's, with a 95% CI that
  resamples **patients** (NIH's 967 test images come from only 62 patients).
- **Chance.** The share of the archive that is relevant; when it differs between the two archives, part of the drop
  is a change of label prevalence, not of image style.

Full tables: [`results/crosseval.md`](results/crosseval.md).

| Queries -> archive | Queries / patients | Chance own / other | BiomedCLIP mAP own -> other (drop, 95% CI) | Fine-tuned | ResNet50 |
|---|---|---|---|---|---|
| Shenzhen -> Montgomery archive | 139 / 139 | 0.50 / 0.49 | 0.616 -> 0.580 (+0.037 [+0.019, +0.056]) | 0.612 -> 0.601 (+0.011 [-0.006, +0.029]) | 0.600 -> 0.544 (+0.056 [+0.043, +0.069]) |
| Montgomery -> Shenzhen archive | 21 / 21 | 0.50 / 0.50 | 0.613 -> 0.562 (+0.051 [-0.018, +0.119]) | 0.628 -> 0.582 (+0.046 [-0.018, +0.110]) | 0.593 -> 0.536 (+0.057 [+0.005, +0.104]) |
| NIH ChestX-ray14 -> IU X-Ray archive | 967 / 62 | 0.27 / 0.25 | 0.300 -> 0.264 (+0.036 [+0.029, +0.044]) | 0.308 -> 0.267 (+0.041 [+0.033, +0.049]) | 0.286 -> 0.253 (+0.033 [+0.025, +0.040]) |
| IU X-Ray -> NIH ChestX-ray14 archive | 296 / 152 | 0.45 / 0.42 | 0.484 -> 0.477 (+0.007 [-0.000, +0.015]) | 0.494 -> 0.504 (-0.010 [-0.019, -0.000]) | 0.471 -> 0.444 (+0.027 [+0.020, +0.033]) |
| NIH ChestX-ray14 -> Kermany archive | 347 / 48 | 0.58 / 0.29 | 0.577 -> 0.364 (+0.212 [+0.177, +0.241]) | 0.579 -> 0.336 (+0.242 [+0.210, +0.269]) | 0.575 -> 0.260 (+0.315 [+0.290, +0.340]) |
| Kermany -> NIH ChestX-ray14 archive | 624 / 404 | 0.56 / 0.23 | 0.762 -> 0.278 (+0.484 [+0.435, +0.530]) | 0.746 -> 0.295 (+0.451 [+0.401, +0.499]) | 0.674 -> 0.255 (+0.418 [+0.362, +0.473]) |

* **Same population, another hospital: small drops.**
  - Montgomery <-> Shenzhen (TB vs normal, USA vs China) and NIH <-> IU X-Ray (adult findings, two US hospitals)
    lose 0.01 to 0.05 mAP.
  - Montgomery's 21 queries give a wide interval.
* **Children vs adults: large drops.** NIH <-> Kermany differ in anatomy, image style and label mix, and the archive
  of the other age group is a poor match.

**Same-institution mAP by model**:

| Source | BiomedCLIP | Fine-tuned on NIH | ResNet50 |
|---|---|---|---|
| IU X-Ray | 0.448 | 0.457 | 0.436 |
| NIH ChestX-ray14 | 0.300 | 0.308 | 0.286 |
| Kermany | 0.762 | 0.746 | 0.674 |
| Montgomery | 0.613 | 0.628 | 0.593 |
| Shenzhen | 0.616 | 0.612 | 0.600 |
| **Mean** | **0.548** | 0.550 | 0.518 |

**Per finding** (combined archive as in the app, queries that have the finding, P@10 = share of the top-10 with
that finding; 95% CIs in [`results/crosseval.md`](results/crosseval.md)):

| Finding | Queries | Archive prevalence | BiomedCLIP | Fine-tuned | ResNet50 |
|---|---|---|---|---|---|
| no finding | 832 | 0.522 | 0.617 | 0.624 | 0.615 |
| pneumonia | 411 | 0.210 | 0.907 | 0.884 | 0.887 |
| infiltration | 222 | 0.045 | 0.221 | 0.238 | 0.225 |
| atelectasis | 166 | 0.056 | 0.162 | 0.154 | 0.138 |
| effusion | 165 | 0.038 | 0.253 | 0.259 | 0.120 |
| cardiomegaly | 133 | 0.045 | 0.199 | 0.247 | 0.064 |
| pneumothorax | 118 | 0.008 | 0.062 | 0.068 | 0.041 |
| tuberculosis | 87 | 0.017 | 0.518 | 0.425 | 0.493 |
| pleural thickening | 66 | 0.011 | 0.036 | 0.039 | 0.023 |
| consolidation | 66 | 0.012 | 0.047 | 0.059 | 0.074 |
| emphysema | 51 | 0.017 | 0.047 | 0.035 | 0.033 |
| opacity | 46 | 0.058 | 0.161 | 0.135 | 0.093 |
| edema | 46 | 0.008 | 0.065 | 0.083 | 0.070 |
| mass | 45 | 0.009 | 0.042 | 0.036 | 0.022 |
| nodule | 44 | 0.024 | 0.045 | 0.048 | 0.039 |
| fibrosis | 30 | 0.011 | 0.060 | 0.057 | 0.047 |
| granuloma | 25 | 0.048 | 0.084 | 0.112 | 0.144 |
| hernia | 16 | 0.006 | 0.006 | 0.000 | 0.031 |

### Fine-tuning

**What was trained.**

- **Layers.** BiomedCLIP's last 2 transformer blocks, final norm and projection (14.6M of 86M parameters).
- **Data.** The **NIH archive split only** (3,691 images), with early stopping and model selection on NIH's
  **validation** split.
- **Augmentation.** Crops, rotation of 7 degrees or less, and brightness/contrast changes.

**Two objectives were tried and compared on validation:**

- supervised contrastive: NIH validation mAP 0.4642 -> 0.4671;
- class-weighted multi-label classification: 0.4642 -> 0.4729 (selected).

**Did it help? Paired on the same test queries, per source:**

| Source (own archive) | Zero-shot mAP | Fine-tuned mAP | Change [95% CI] | Verdict |
|---|---|---|---|---|
| IU X-Ray | 0.448 | 0.457 | +0.009 [+0.007, +0.011] | better |
| NIH ChestX-ray14 | 0.300 | 0.308 | +0.008 [+0.005, +0.013] | better |
| Kermany | 0.762 | 0.746 | -0.016 [-0.022, -0.009] | **worse** |
| Montgomery | 0.613 | 0.628 | +0.015 [-0.010, +0.042] | no clear change |
| Shenzhen | 0.616 | 0.612 | -0.004 [-0.012, +0.004] | no clear change |

Across all 23 query/archive pairs, fine-tuning on NIH clearly helped 14 and clearly hurt 4
(CI entirely above / below 0; full list in [`results/crosseval.md`](results/crosseval.md)).

- **Adult sources:** small but real gains.
- **Pediatric archive (Kermany):** the model got worse, which is exactly the cross-source harm the fine-tuning set
  up to detect.

With about 3.7k NLP-labelled adult images from one hospital the gain is too small and too uneven to switch, so
**the app uses the zero-shot model**. To try the fine-tuned one: `simirad-index --model biomedclip_ft`, `simirad-calibrate --model biomedclip_ft`, `simirad-app --model biomedclip_ft`.

## Robustness

**Augmented queries.** The test set is
501 held-out queries, up to 120 per source. Overlap@10 is
the share of the original top-10 that stays in the top-10 after the change:

| Change | BiomedCLIP | Fine-tuned | ResNet50 | BiomedCLIP P@10 change |
|---|---|---|---|---|
| rotate 5 deg | 0.30 | 0.31 | 0.26 | -0.022 |
| rotate 10 deg | 0.17 | 0.20 | 0.21 | -0.057 |
| rotate 15 deg | 0.11 | 0.12 | 0.16 | -0.093 |
| contrast x0.7 | 0.50 | 0.57 | 0.64 | -0.037 |
| contrast x1.3 | 0.66 | 0.66 | 0.52 | +0.003 |
| gamma 0.7 | 0.65 | 0.63 | 0.67 | -0.016 |
| gamma 1.5 | 0.62 | 0.62 | 0.58 | -0.007 |
| JPEG q50 | 0.44 | 0.41 | 0.11 | -0.018 |
| JPEG q20 | 0.18 | 0.16 | 0.04 | -0.077 |
| JPEG q10 | 0.04 | 0.03 | 0.01 | -0.153 |
| resolution 112 px | 0.08 | 0.09 | 0.04 | -0.122 |
| resolution 64 px | 0.03 | 0.04 | 0.01 | -0.143 |

**Same-patient flooding.** NIH patients have many follow-up images, and IU studies a frontal + lateral pair.
Without diversification they fill the top-10:

| Query source | Repeat-patient results in top-10 | Queries with a repeat | P@10 plain | P@10 one-per-patient |
|---|---|---|---|---|
| IU X-Ray | 0.08 | 0.06 | 0.500 | 0.499 |
| NIH ChestX-ray14 | 1.71 | 0.66 | 0.295 | 0.283 |
| Kermany | 0.20 | 0.16 | 0.858 | 0.858 |
| Montgomery | 0.19 | 0.10 | 0.581 | 0.576 |
| Shenzhen | 0.08 | 0.06 | 0.667 | 0.668 |

The app shows **one result per patient** by default (checkbox) and drops near-duplicates (cosine >= 0.995 to an
already shown result).

**Near-duplicates.** Among the 15,121 archive images, 48 have a near-identical neighbour
(cosine >= 0.995): 48 of the same patient, 0 of different patients, 0 across sources.
See [`results/robustness.md`](results/robustness.md).

## Explanations, region search and keyword search

These three tools help a reader explore the archive. None of them changes the image search above or its numbers.

| Similarity heatmaps | Region search | Keyword search |
|---|---|---|
| ![Result cards pairing each archived exam with the query, both with heatmaps](docs/assets/heatmaps.jpg) | ![Region of the right lung outlined on the query and on each result](docs/assets/region.jpg) | ![Keyword search for pleural effusion: matching exams with the report sentence that matched, and counts per source](docs/assets/text.jpg) |

### Similarity heatmaps

"Show similarity heatmaps" puts the archived exam and the query side by side, each with a heatmap for that pair.
Each cell of a 7 x 7 grid is hidden in turn (replaced by the image's mean colour), and its heat is how much the
similarity to the other image drops (occlusion). **The maps explain the model's similarity score, not the patient:
a highlighted region is not a finding**, and the app says so next to the toggle and on every card.

The method was chosen with a deletion test on validation images: hiding the 10% hottest patches should lower the
similarity more than hiding as many random patches. On a selection sample of 96 pairs, Grad-CAM on the last ViT
block failed (the heatmap's drop was larger in only 46% of pairs, and smaller than random on average), gradient x
activation passed weakly (78%) and occlusion passed (94%). The check on other validation images
(`simirad-explain-check`, [results/explain_check.md](results/explain_check.md)):

| source | pairs | similarity drop, heatmap cells | similarity drop, random cells | heatmap drop larger |
|---|---|---|---|---|
| iu_xray | 40 | 0.136 | 0.061 | 98% |
| kermany | 40 | 0.171 | 0.043 | 98% |
| nih_cxr14 | 40 | 0.220 | 0.116 | 100% |
| shenzhen | 40 | 0.159 | 0.077 | 88% |
| ALL | 160 | 0.172 | 0.080 | 96% |

Montgomery is not in this table: all 16 of its validation images were in the selection sample.

### Region search

"Search a region only": click two opposite corners on a copy of the query. The box snaps to a 7 x 7 grid and only
that region is compared with the same region of every archive image, shifted by up to one cell (patients are not
positioned identically). Region features are BiomedCLIP's final patch tokens, projected like the global embedding
and averaged into 32-px cells; `simirad-region-index` computes them once (15,121 x 49 x 512, float16, 760 MB under
`indexes/`). The matched region is outlined on each result.

Region scores are **not calibrated**, so no similarity threshold applies (the image-type check still runs on the
whole query), and region search has **no quantitative evaluation**: none of the sources has region-level labels.
Treat it as an exploratory tool.

### Keyword search

Typing a finding ("pneumonia", "épanchement", "effusion, cardiomegaly") returns the archived exams that **have** it,
from the archive's own records rather than a model (`keyword.py`; [results/keyword_search.md](results/keyword_search.md)):

* **What is searched.** NIH ChestX-ray14 labels, Kermany's normal / bacterial / viral pneumonia grades, the TB sets'
  labels (local app only), and for IU X-Ray both the MeSH tags and every sentence of the report.
* **Negation and uncertainty.** Report sentences are read clause by clause (`vocab.py`): "no pneumonia" and "without
  evidence of effusion" never match; "may represent pneumonia" or "history of effusion" match as **possible** and rank
  below **definite** matches (a label, a MeSH tag or a positive sentence).
* **Vocabulary.** Synonyms and plurals in English and French (pneumonia / pneumonitis, effusion / pleural fluid,
  cardiomegaly / enlarged heart, TB / tuberculosis, ...); several findings with **all** or **any**; "without ..."
  excludes one.
* **Shown with each result:** why it matched (the label, the MeSH tag, or the report sentence with the finding
  highlighted), the source, and how many exams match per source. With an uploaded image, the matching exams are
  ranked by image similarity; without one, definite matches come first, alternating between sources.

How well the report rules work was checked on the held-out half of the IU studies (the rules were written on the
other half), by reading each clause without seeing the rules' verdict, in two rounds of 150 and 120 mentions. One
annotator, the developer, who is not a radiologist and who wrote the rules, so this check is not independent:

| round | negated mentions read as negated | matches that are negated in the clause (false matches) | "possible" verdicts that are hedged |
|---|---|---|---|
| 1, rules as first written | 50 / 50 | 9 / 100 (all "no ..., suspicious opacity, ..." lists) | 29 / 40 |
| 2, after fixing five patterns | 40 / 40 | 1 / 80 (a report that reads "Pleural effusions or pneumothorax.") | 40 / 40 |

NIH, Kermany and TB exams match on their datasets' labels, which keyword search reproduces exactly; their errors (the
NIH labels were mined from reports by NLP) are its errors.

### Model-based text search (opt-in, weak)

Ticking "Use the model-based text search instead" ranks archive images by BiomedCLIP's image-text similarity. A bare
finding is wrapped in the fixed prompt "a chest X-ray showing ..." (chosen beforehand, not tuned). With an image,
the two similarities are z-scored over the candidates and added ("Text weight", 0.5 by default). Text and
combined scores are not calibrated: no similarity threshold applies to them.

**It is weak, which is why keyword search replaced it.** On the validation splits (649 is the largest finding
count; [results/text_search.md](results/text_search.md)), the text ranks images with the named finding above
chance within one source for 16 of 17 findings, with a mean AP of 0.23 vs
0.15 by chance. Within-source numbers cannot be inflated by recognising a
hospital (tuberculosis only occurs in the two TB sets, pediatric pneumonia only in Kermany).

| finding | validation images with it | AP within source | chance | AP pooled | chance |
|---|---|---|---|---|---|
| no finding | 649 | 0.751 | 0.499 | 0.704 | 0.472 |
| atelectasis | 72 | 0.095 | 0.097 | 0.050 | 0.052 |
| cardiomegaly | 42 | 0.151 | 0.053 | 0.028 | 0.031 |
| consolidation | 14 | 0.055 | 0.029 | 0.015 | 0.010 |
| effusion | 42 | 0.236 | 0.054 | 0.107 | 0.031 |
| emphysema | 13 | 0.024 | 0.017 | 0.012 | 0.009 |
| fibrosis | 13 | 0.030 | 0.018 | 0.017 | 0.009 |
| hernia | 9 | 0.091 | 0.022 | 0.023 | 0.007 |
| infiltration | 73 | 0.120 | 0.099 | 0.082 | 0.053 |
| mass | 18 | 0.139 | 0.025 | 0.146 | 0.013 |
| nodule | 23 | 0.038 | 0.029 | 0.027 | 0.017 |
| pleural thickening | 17 | 0.077 | 0.022 | 0.048 | 0.012 |
| pneumonia | 380 | 0.826 | 0.709 | 0.428 | 0.277 |
| pneumothorax | 11 | 0.056 | 0.026 | 0.029 | 0.008 |
| tuberculosis | 48 | 0.793 | 0.494 | 0.383 | 0.035 |
| opacity | 61 | 0.163 | 0.149 | 0.069 | 0.044 |
| granuloma | 57 | 0.189 | 0.134 | 0.044 | 0.041 |

Added to an image query, the finding's text raises the share of the top 10 that has the finding from
0.16 to 0.22 on average (validation images with the
finding as queries, against the archive). It helps most for effusion, tuberculosis, infiltration and fibrosis, and
lowers precision a little for atelectasis, emphysema, nodule, granuloma and hernia.

| finding | queries | P@10, image | P@10, image + text |
|---|---|---|---|
| atelectasis | 72 | 0.11 | 0.10 |
| cardiomegaly | 42 | 0.19 | 0.29 |
| consolidation | 14 | 0.09 | 0.17 |
| edema | 6 | 0.03 | 0.07 |
| effusion | 42 | 0.16 | 0.50 |
| emphysema | 13 | 0.06 | 0.05 |
| fibrosis | 13 | 0.05 | 0.19 |
| hernia | 9 | 0.03 | 0.00 |
| infiltration | 73 | 0.12 | 0.23 |
| mass | 18 | 0.04 | 0.06 |
| nodule | 23 | 0.05 | 0.03 |
| pleural thickening | 17 | 0.05 | 0.11 |
| pneumonia | 380 | 0.91 | 0.93 |
| pneumothorax | 11 | 0.02 | 0.03 |
| tuberculosis | 48 | 0.49 | 0.83 |
| opacity | 61 | 0.13 | 0.15 |
| granuloma | 57 | 0.10 | 0.08 |

## Same finding as my X-ray (finding-based retrieval)

Visual similarity finds X-rays that *look* alike, which is not the same as X-rays that show the *same finding*. This
part asks whether models trained for findings retrieve better, and what the app can honestly show.

**The default ranking: same findings.** An image search ranks the archive by cosine in projected RAD-DINO's space
(`src/simirad/projected.py`). BiomedCLIP still runs first: the image-type check refuses what the archive does not
cover (RAD-DINO never runs on a refused image), and the per-archive similarity threshold is applied as it was
calibrated, on the query's best visual match in each archive, so an archive with no exam that looks similar enough
shows nothing, exactly as before. Within the archives that pass, exams are ranked by finding similarity, not hidden for
looking less alike. "Rank similar exams by: Same appearance" brings back the visual BiomedCLIP ranking; the heatmaps,
which explain BiomedCLIP's similarity, are offered with that ranking only. The local app uses the projection trained on
all five sources; the public demo uses one trained on IU X-Ray, NIH and Kermany only
([results/findings_public.md](results/findings_public.md)), so nothing learnt from the NLM TB sets is published.

**The finding estimate.** With a classifier trained for the app's encoder (`simirad-findings`), an image search also shows the
model's estimate of the query's findings, the three most probable with their probabilities (for example
"**pneumonia** > 0.99 · opacity 0.16"), labelled *model estimate, not a diagnosis*. The confident ones are in bold.
The option **Match the predicted findings** (off by default) feeds the confident findings to keyword search with the
query image: archived exams with those findings, ranked by similarity to it, with "why it matched" on each card. When
the model is confident about nothing, the app says so and ranks by visual similarity alone. A finding counts as
confident at a probability of at least 0.5 and above a per-finding threshold set on validation for 90% precision;
"no finding" is never matched together with a finding. The image-type check runs first, and a refused image gets no
estimate.

**How it was evaluated** ([results/findings.md](results/findings.md)). Three frozen encoders: BiomedCLIP (the app's),
[RAD-DINO](https://huggingface.co/microsoft/rad-dino) (MIT, self-supervised on 883k chest X-rays) and
torchxrayvision's CheXpert DenseNet121 (Apache-2.0). For each one, a multi-label classifier (18 findings) and a
projection head were trained on the archive splits, with a loss that lets each source teach only the findings it
labels. Weights and thresholds were selected on the validation splits; the 2,079 held-out test queries were scored
once at the end. Per finding, P@10, AP and nDCG@10 count a hit only among archive images from sources that label that
finding, with 95% intervals that resample whole patients.

| Mode (test queries, micro over 2,558 query-finding pairs) | P@10 | vs the app today | AP | vs the app today |
|---|---|---|---|---|
| Visual BiomedCLIP (the app today) | 0.440 | | 0.350 | |
| Match the predicted findings (BiomedCLIP classifier, the app's option) | 0.450 | +0.010 [+0.005, +0.016] | 0.423 | +0.073 [+0.059, +0.091] |
| Visual RAD-DINO | 0.472 | +0.033 [+0.021, +0.046] | 0.357 | +0.006 [+0.001, +0.013] |
| **Projected RAD-DINO** (recommended on validation) | **0.502** | **+0.063 [+0.050, +0.076]** | **0.449** | **+0.099 [+0.087, +0.114]** |
| Visual CheXpert DenseNet121 | 0.410 | -0.030 [-0.041, -0.020] | 0.341 | -0.010 [-0.014, -0.006] |

* **RAD-DINO's projection is clearly better, and not only where it may have an unfair advantage.** RAD-DINO saw
  every NIH image used here during its self-supervised pretraining. By query source, its gain in P@10 is +0.039 on
  NIH but +0.061 on IU X-Ray, +0.080 on Kermany and +0.199 on the TB sets, none of which it saw. Across hospitals it
  helps as well: NIH queries in the IU archive 0.13 -> 0.19, IU queries in the NIH archive 0.06 -> 0.16.
* **Per finding it helps most for tuberculosis (P@10 0.59 -> 0.90), then pneumothorax, fibrosis, consolidation,
  effusion and infiltration (+0.08 to +0.09).** Edema (+0.09) is borderline (its interval starts at 0.00). It does
  **not** clearly help emphysema, hernia, mass, nodule, pleural thickening, opacity or granuloma (intervals include 0), and rare findings stay poor in absolute terms (P@10 0.05 to
  0.16): most of the ten results still lack them.
* **The app's option helps where its classifier is reliable, and barely elsewhere.** Tuberculosis +0.14 P@10,
  pneumonia +0.04, effusion +0.01; for the other findings the BiomedCLIP classifier (test macro AUROC 0.75) is rarely
  confident, so the ranking is unchanged. It is confident on 727 of the 2,079 test queries, and on 562 of those every
  confident finding is right. The CheXpert DenseNet121's visual similarity is worse than BiomedCLIP's (-0.030 P@10).
* **The default switched, by a rule written before the final run.** The recommended mode had to gain at least 0.02
  micro P@10 at the lower end of its 95% interval, with the image-type check unchanged. Projected RAD-DINO passes, and
  so does the public-sources projection the demo ships (0.427 -> 0.475, +0.048 [+0.036, +0.061] on the 1,919 public
  test queries). With the guard applied as deployed (image-type check, then the similarity threshold per archive),
  the gain holds: +0.062 [+0.049, +0.075] in the local app and +0.047 [+0.036, +0.060] in the public archive
  ([results/findings_deployed.md](results/findings_deployed.md)). Ranking by cosine instead of the raw dot product
  of the projection (as the method was documented) changes none of the published numbers.
* **It costs time.** RAD-DINO has as many parameters as BiomedCLIP's image encoder (86.6 M) but reads 518 px images:
  about 1.9 s per image on a 4-thread CPU and 159 ms on a GTX 1660 Ti, against 234 ms and 27 ms for BiomedCLIP
  ([results/findings_costs.md](results/findings_costs.md)). In the browser demo, RAD-DINO and the public head are one
  ONNX model (174 MB, fp16 storage, float32 arithmetic; cosine 1.000000 to PyTorch and the same top 10 on 60
  validation images, [results/web_findings.md](results/web_findings.md)), downloaded the first time an image is
  searched. On our test laptop a new image takes about 6 s with WebGPU and 14 s with one WebAssembly thread (GitHub
  Pages), against about 1 s for the appearance ranking; the page says so while it runs.

Honesty notes: earlier versions of this evaluation were scored on the test queries before four changes (the blend
and soft-match modes; a calibrated, unweighted classifier; "match" ranked exactly as the app does; the 0.5 confidence
floor). They are listed in the report, and none was chosen by its effect on a test number. Soft match with the
BiomedCLIP classifier scores higher on the test queries (+0.052 P@10) than the mode validation chose for BiomedCLIP,
but it was not chosen on validation, so it is not recommended. Five random held-out queries with both rankings are in
[results/findings_examples.png](results/findings_examples.png); they are mixed (one atelectasis query gets 3 of 5
right today and 1 of 5 with projected RAD-DINO).

## Quantitative benchmark: MedMNIST

![MedMNIST: one random held-out query per dataset vs its top-5](results/qualitative.png)

The benchmark uses **MedMNIST only** (IU X-Ray has `benchmark: false`: it is the demo archive, and its
normal/abnormal tags are too coarse to serve as retrieval ground truth).

**Protocol.** For each dataset the held-out **test** split is the query set, and it is searched against
that dataset's **train** split (the archive). A retrieved exam is relevant if its label equals the query's
label. P@k is the share of relevant exams in the top *k*. mAP is computed over the full ranking of the
archive. **Chance** is what a random ranking would score given the label frequencies. ChestMNIST is
subsampled to 20,000 archive and 1,000 query images and PneumoniaMNIST uses all of its images (seed 42). Exact search with both models' L2-normalized embeddings.
Full tables: [`results/results.md`](results/results.md).

| Dataset (archive / queries / labels) | Model | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| **ChestMNIST** (20,000 / 1,000 / 415 label sets) | chance | 0.303 | 0.303 | 0.303 | 0.303 |
| | ResNet50 (ImageNet) | 0.365 | 0.356 | 0.354 | 0.327 |
| | **BiomedCLIP** | 0.365 | 0.353 | 0.355 | **0.352** |
| **PneumoniaMNIST** (4,708 / 624 / 2) | chance | 0.561 | 0.561 | 0.561 | 0.561 |
| | ResNet50 (ImageNet) | 0.840 | 0.842 | 0.834 | 0.698 |
| | **BiomedCLIP** | **0.897** | **0.896** | **0.891** | **0.743** |
| **Macro mean** | chance | 0.432 | 0.432 | 0.432 | 0.432 |
| | ResNet50 (ImageNet) | 0.602 | 0.599 | 0.594 | 0.513 |
| | **BiomedCLIP** | **0.631** | **0.624** | **0.623** | **0.548** |

**BiomedCLIP minus ResNet50**, as a paired bootstrap over queries (2,000 resamples, 95% CI):

| Dataset | Δ P@10 | Δ mAP |
|---|---|---|
| ChestMNIST | +0.001 [−0.010, +0.012] (tie) | +0.025 [+0.022, +0.028] |
| PneumoniaMNIST | +0.057 [+0.041, +0.073] | +0.046 [+0.032, +0.058] |

**ChestMNIST with relaxed relevance** (a hit if the exams share at least one finding, or both are "no finding"):
chance 0.353 · ResNet50 P@10 0.422 / mAP 0.379 · **BiomedCLIP P@10 0.440 / mAP 0.411**.

**One combined index** over the two MedMNIST benchmark archives (24,708 exams, 1,624 queries):

| Model | P@10 (dataset and label match) | same-archive@10 | Flat ms/query | HNSW ms/query | HNSW recall@10 |
|---|---|---|---|---|---|
| ResNet50 | 0.526 | 0.981 | 27.2 | 1.49 | 0.999 |
| **BiomedCLIP** | **0.546** | **0.983** | **6.8** | **0.55** | 0.999 |

What the numbers say:

* **BiomedCLIP beats the ImageNet baseline on both radiology datasets by mAP**, and by P@k on PneumoniaMNIST
  (+5.7 points P@10). All of these confidence intervals exclude zero.
* **ChestMNIST is hard for both models.** With the strict exact-set rule they are only about 5 points above
  chance and tied on P@10. Many findings are small or subtle, the images are 224 px, and "no finding"
  dominates the label space. BiomedCLIP ranks the archive better as a whole (higher mAP), and it pulls
  ahead under the relaxed rule.
* **The two chest X-ray archives stay mostly apart.** In the combined benchmark index, 98.3% of
  each query's top-10 comes from its own archive; the cross-archive hits are pediatric vs adult chest X-rays,
  which genuinely look alike.
* **Search cost is negligible.** Exact search over 24.7k vectors takes about 7 ms on CPU (BiomedCLIP is
  512-d, ResNet50 is 2048-d). HNSW is about 12x faster at 0.999 recall. The bottleneck is encoding the
  query image. BiomedCLIP embeds about 72 images/s on a GTX 1660 Ti in fp32 (about 14 ms per image when batched).
* On this GPU (GTX 16xx, no tensor cores) **fp16 was about 4× slower than fp32**, so `fp16` is off by
  default in `config.yaml`. Turn it on for RTX-class cards.

The figure above shows **one uniformly random held-out query per dataset** (seed 42), not cherry-picked
examples. It includes a ChestMNIST failure, where a consolidation retrieves "no finding" neighbours.

### Optional extra benchmark (non-radiology): DermaMNIST

DermaMNIST (dermoscopy photographs of skin lesions) is **not radiology**, so it is not in the archive and not in
the results above. It stays available as a clearly labelled extra benchmark of the retrieval method:
`simirad-prepare --only dermamnist && simirad-embed --only dermamnist && simirad-eval --extra` writes
[`results/extra_benchmark.md`](results/extra_benchmark.md).

## Online demo (runs in your browser)

The [demo](https://lawl1et-1.github.io/simirad/demo/) is a static page on GitHub Pages: **the model runs in the
visitor's browser and uploaded images never leave the device**. It is embedded on the
[project page](https://lawl1et-1.github.io/simirad/), whose language (EN/FR) and theme (dark by default, or light) it
follows. `simirad-build-web` builds it step by step (`--step export|validate|guard|assets|regions|ui|upload`), and
`python -m simirad.webtest parity|models|tokenizer` re-runs the browser checks in Chrome (Playwright).

- **Model.** BiomedCLIP's image and text towers exported to ONNX and run by onnxruntime-web 1.31.1, with WebGPU when
  the browser offers it (checked at start-up against a reference embedding; WebAssembly otherwise). Weights are stored
  as float16 and cast to float32 inside the graph, so the arithmetic stays float32 (image 173 MB, text 220 MB). The
  smaller variants were rejected on precision: weight-only int8 gave PyTorch's top-1 result for only 96% of 398
  validation images (image) and 94% of 328 text queries, and dynamic int8 for 65%
  ([results/web_variants.md](results/web_variants.md), [results/web_models.md](results/web_models.md),
  [results/web_text_variants.md](results/web_text_variants.md)).
- **Same input as the Python app, bit for bit.** The page decodes PNG itself with Pillow's mode conversions and
  reimplements Pillow's bicubic resampler and the float32 normalization: all 101 test files (every source, 16-bit,
  palette, interlaced, EXIF-rotated PNG, JPEG, WebP, GIF, BMP) give a bit-identical model input in Chrome
  ([results/web_preprocess.md](results/web_preprocess.md)). The text tokenizer gives identical ids for 702 of 703
  strings ([results/web_text.md](results/web_text.md)).
- **Agreement with the Python app** on 50 random held-out test queries (real page in Chrome vs `simirad-app` on the
  same archive): **identical results for all 50, with WebAssembly and with WebGPU**: the same
  accept/refuse decision, the same top-1 and the same top-5 list in the same order (top-10 overlap 1.000), with query
  embeddings at cosine >= 0.9999999 and a mean score difference of 7e-6. The text model agrees as closely (same top-1
  for 120 of 120 text queries) ([results/web_agreement.md](results/web_agreement.md)).
- **Guard.** Recalibrated on the browser model's embeddings of the same validation images (each threshold lowered by
  1e-5): the same decision as the Python app on 7,750 of 7,751 validation, test and unsupported-type images; the one
  difference is the image that defines a threshold, on which the Python app's own answer depends on float32 rounding
  ([results/web_guard.md](results/web_guard.md)).
- **Archive.** The 14,579 images whose terms allow it (IU X-Ray, NIH ChestX-ray14, Kermany), in the dataset repo
  [Lawl1et-1/simirad-archive](https://huggingface.co/datasets/Lawl1et-1/simirad-archive): 256 px thumbnails, the exact
  224 px images the archive vectors were computed from (for heatmaps), metadata, reports and float32 embeddings. The
  Montgomery and Shenzhen TB sets are left out: NLM asks not to share them outside a research group.
- **Region search** uses compressed region features: PCA to 128 dimensions stored as float16 (183 MB, downloaded on the first
  region search). On 300 validation region searches the top result is the same as with the full features every time,
  and the whole list of 5 in 99%; on the 50 agreement queries (a lung-zone box on each), the real page gives the
  Python app's top result 50/50 and its whole list 48/50. With int8 the agreement stops at 97.7% (rounding of
  near-ties) ([results/web_regions.md](results/web_regions.md)).
- **Keyword search** runs in the page from the evidence Python computes (`keywords.json`, 0.8 MB, loaded on the first
  keyword search; no model): on 74 test queries (54 findings with "all" and "any", 20 with an image) the real page shows
  the same exams, tiers and summary as the Python app ([results/web_keywords.md](results/web_keywords.md)).
- **Heatmaps** use a 5 x 5 occlusion grid on the first 3 result cards (about 100 model passes: under a minute with
  WebGPU, one to three minutes with WebAssembly). That setting passes the held-out deletion test in 91% of 160 pairs
  ([results/explain_check_grid5.md](results/explain_check_grid5.md)).
- **Downloads.** The first visit fetches about 204 MB (image model and archive index), which the browser keeps (Cache
  Storage), plus ONNX Runtime from the jsDelivr CDN (15 MB for WebAssembly, 30 MB with WebGPU, before compression); the keyword index on the first keyword search, the text model (220 MB) only if the opt-in model-based text search is
  used, the region features only for a region search. DICOM upload is left to the local app.

## Setup
Python **3.11**. Install a PyTorch build that matches your hardware first, then the package:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel
pip install -e ".[dev]"
```

Everything runs on a CUDA GPU if one is available, otherwise on CPU (embedding the ~42k images then takes
longer, but searching stays fast).

### Where files go (`config.yaml: cache`)

All downloads, model weights and temp files go to the folders listed under `cache:` in `config.yaml`
(`D:/cache/...` on the development machine). Edit those paths for your machine. When the `simirad`
package is imported it sets `HF_HOME`, `TORCH_HOME`, `TMP`/`TEMP`/`TMPDIR`, `GRADIO_TEMP_DIR` and
`MPLCONFIGDIR` for its own process, and the MedMNIST loaders get the download folder as an explicit `root=`.

## Usage

Each step reads `config.yaml` and caches its output. Re-running a step skips the work it has already done.

```powershell
simirad-prepare                  # download + verify every source, convert to the unified schema, build image stores
simirad-embed                    # BiomedCLIP + ResNet50 embeddings for archive / validation / query splits
simirad-finetune --loss bce --lr 1e-4 --tag bce   # optional: fine-tune on NIH (validation-selected), then
simirad-embed --model biomedclip_ft               #           embed with it
simirad-index                    # one FAISS index over all sources (also infers IU frontal/lateral views)
simirad-calibrate                # guard thresholds from the validation splits -> indexes/<model>_<type>/guard.json
simirad-eval                     # MedMNIST benchmark (simirad-eval --extra: optional non-radiology DermaMNIST)
simirad-crosseval                # cross-institution + per-finding evaluation, fine-tuned vs zero-shot
simirad-robustness               # augmented queries, same-patient flooding, near-duplicates
simirad-region-index             # optional: patch features for region search (~760 MB under indexes/)
simirad-text-eval                # optional: text-search quality on validation -> results/text_search.md
simirad-explain-check            # optional: heatmap deletion test on validation -> results/explain_check.md
simirad-app                      # http://127.0.0.1:7860  (?lang=fr for French, ?__theme=dark for dark mode)
simirad-build-web --step ...     # optional: build the browser demo's models and assets (see Online demo)
```

`simirad-fetch-iu` downloads and verifies only IU X-Ray. Every command accepts `--config`. `prepare`, `embed` and
`eval` also accept `--only <dataset ...>`, which also works for sources that are disabled in the config.

### Use from Python
```python
import simirad
from simirad.config import load_config
from simirad.data import letterbox
from simirad.embed import get_encoder
from simirad.index import SimiIndex
from PIL import Image

cfg = load_config()
index = SimiIndex.load("indexes/biomedclip_flat")
encoder = get_encoder("biomedclip", cfg)
query = encoder.encode([letterbox(Image.open("my_query.png"), 224)])[0]  # same preprocessing as the archive
hits = index.search(query, k=5, datasets=["iu_xray"])
print(hits[["rank", "score", "label", "study_id", "impression"]])
```

### Plug in your own archive (PNG/JPG/DICOM + reports)
Add an entry under `datasets:` in `config.yaml`:

```yaml
  - name: local_archive
    type: folder
    root: D:/path/to/archive        # root/<label>/<files>, or give a CSV:
    labels_csv: null                # columns: path,label[,report][,split] + any metadata columns
    query_fraction: 0.1             # used when there is no split column
    group_by: study_id              # hash this column (not the path), so a study is never split
    benchmark: false                # keep it out of the P@k tables
    max_archive: null
    max_queries: null
```

The CSV can carry the report as one free-text `report` column, or as separate `indication`, `comparison`,
`findings` and `impression` columns (like IU X-Ray), plus anything else (e.g. `study_id`). Every extra
column is kept in the index metadata. The app shows the report next to the image, escaped as plain text.
Then run `simirad-prepare --only local_archive`, `simirad-embed --only local_archive` and `simirad-index`.

### DICOM and anonymization
`simirad.dicom_io` anonymizes every DICOM **in memory, before anything else reads it**:

* removes **all patient tags** (group `0x0010`: name, ID, birth date, sex, age, address, other IDs, ...),
* removes **all private (vendor) tags**,
* removes every person-name (`PN`) element, every date/time (`DA`/`DT`/`TM`) element, and identifying
  attributes such as institution, physicians, accession number, station name, device serial and comments.
  Nested sequences are cleaned too,
* replaces study/series/instance UIDs with new random UIDs and sets `PatientIdentityRemoved = YES`.

Pixel data is converted with the modality and VOI LUTs (MONOCHROME1 is inverted) to 8-bit.
`write_anonymized_copy(src, dst)` writes a cleaned copy, so you can clean an archive once, up front.
**Text burned into the pixels is not removed.** That still needs a separate review.

## Tests

```powershell
pytest
```

What the tests cover:

- **Embeddings:** shape and normalization.
- **Index:** round-trip, merging metadata from different sources, the finding filter.
- **Search:** correctness on a toy set.
- **Metrics:** checked by hand, plus the patient-level bootstrap.
- **Data:** DICOM anonymization; IU X-Ray parsing, checksums, safe extraction and the chunked downloader.
- **Finding-based retrieval:** masked loss, confidence thresholds (0.5 floor, "no finding" exclusive), the
  app's match order, the evidence it reads, the whole evaluation on synthetic splits; in the app, the estimate line,
  the match option, its fallback, refusals and when the classifier is loaded.
- **Sources:** loaders for the new sources (12-bit images, clinical-note parsing, Kermany patient-leak filter, NIH
  official test patients).
- **Labels:** the negation-aware labeler.
- **Views:** clustering, robust to outliers.
- **Guard:** conformal maths and coverage, unsupported and no-match answers, diversification, stale calibration.
- **Evaluation and robustness:** helpers.
- **Explanations:** letterbox geometry, occlusion maps that point at what two images share, the deletion check.
- **Region search:** box-to-grid mapping (also for non-square images), shifted matches, stale feature files.
- **Keyword search:** negation, uncertainty and history cues, synonyms in both languages, all / any / without, the
  evidence shown, ranking tiers, the per-source counts, and the JavaScript port (same results as Python).
- **Text search:** prompts, score fusion, AP / P@10, the quality note.
- **App:** answers, HTML escaping, report-first ordering, the English-only page, region / text / combined modes,
  heatmap cards, and the event wiring (examples load the query; the region picker takes the clicks).

## Project layout

```
config.yaml              seed, cache dirs, sources (enabled / index / benchmark roles), models, guard, app
DATA.md                  data card: sources, licences, verification, splits, biases, excluded datasets
src/simirad/
  config.py              config loading, cache/temp routing, dataset roles, seeding
  data.py                MedMNIST / folder / prepared-store datasets, letterbox, 12/16-bit loading
  iu_xray.py             IU X-Ray download, verification, XML reports -> CSV
  sources.py             NIH ChestX-ray14 subset, Kermany, Montgomery, Shenzhen -> unified CSV schema
  vocab.py               common finding vocabulary + negation-aware labeler
  views.py               frontal/lateral inference for IU X-Ray
  dicom_io.py            DICOM reading + anonymization
  prepare.py / embed.py / index.py      pipeline steps 1-3
  finetune.py            partial fine-tuning of BiomedCLIP on one source
  guard.py / calibrate.py               unsupported-image / no-match guard, calibration, diversification
  evaluate.py            MedMNIST benchmark (P@k, mAP, CIs)
  crosseval.py           cross-institution + per-finding evaluation
  robustness.py          augmented queries, same-patient flooding, near-duplicates
  explain.py             occlusion similarity heatmaps + deletion check
  region.py              region features, box-to-grid mapping, region search
  keyword.py             keyword search: evidence per finding from labels, MeSH tags and report sentences
  findings.py            finding classifier + projection heads, finding-based retrieval evaluation, app predictor
  projected.py           the default "same findings" ranking (RAD-DINO + projection, guard applied per archive)
  textsearch.py          text tower, image + text fusion, validation evaluation (opt-in fallback)
  app.py                 Gradio UI (examples, result cards, filters, heatmaps, region and text search)
  i18n.py                every user-facing string in English and French
  deploy.py              the public archive (public sources only) shared by both online builds
  web.py                 browser demo: ONNX export, variant and guard checks, assets, upload
  webtest.py             browser checks in Chrome: preprocessing parity, models, tokenizer, agreement
scripts/screenshots.py   reproducible screenshots of the app (Playwright, starts the app itself)
docs/                    GitHub Pages project page (EN/FR, dark/light)
docs/demo/               the browser demo (HTML/JS: decoder, preprocessing, tokenizer, search engine, UI)
tests/                   pytest suite
results/                 all reported tables and figures
```

## Limitations

* **Not a clinical validation.** About 15k images from five public datasets, labels of varying quality (NLP-mined,
  MeSH-coded, diagnosis-level), and no reader study. Clinical usefulness is not measured.
* **Relevance is label overlap**, which is coarser than "clinically similar case". Expert relevance judgments would
  be needed.
* **Domain shift is real.** Drops are small between similar populations but large between children and adults, and
  hospital fingerprints (markers, borders, processing) influence similarity. See DATA.md.
* **The guard is statistical.** It refuses images that are far from everything in the archive. Non-chest radiographs
  were not among the test types. The error-rate guarantee holds only for queries like the validation data;
  thresholds must be recalibrated whenever the archive changes. Montgomery's threshold rests on 16 images.
* **Small TB sets.** Montgomery (138) and Shenzhen (662) give wide intervals. NIH is a documented subset (the first
  archive file).
* **Licences.** IU X-Ray (CC BY-NC-ND) and DermaMNIST (CC BY-NC) are non-commercial. The NLM TB sets must not be
  shared outside your research group or organization.
* **Heatmaps, regions and text are exploratory.** Heatmaps explain the model's score, not the anatomy or a finding.
  Region and text scores are not calibrated, region search has no quantitative evaluation, and the opt-in model-based
  text search is weak for most findings.
* **Keyword search is only as good as the records.** It reproduces the datasets' labels, errors included (NIH's were
  mined from reports by NLP), and its report rules were checked by one annotator who wrote them, not a radiologist.
* **The finding estimate is a model output, not a reading.** The BiomedCLIP classifier's test macro AUROC is 0.75;
  when it is confident, every confident finding is right for 77% of queries. It never sees the patient's history.
* **Anchoring risk.** Showing other patients' reports next to similar images can anchor a reader: visual similarity is
  not diagnostic similarity.

## Disclaimer
SimiRad is a **research prototype** for exploring image retrieval. It is **not a medical device**. It is not
validated for clinical use and must not be used to diagnose, treat or triage patients. Retrieved exams and
their reports and labels are shown as context for a qualified reader, who stays responsible for every
interpretation.
Using SimiRad on real patient archives requires approval from an **ethics committee / IRB**, a lawful basis
under the applicable data-protection law, and **anonymization** of all images and metadata before indexing.

## Acknowledgements

Data: Indiana University / NLM Open-i (IU X-Ray), NIH Clinical Center (ChestX-ray14), Guangzhou Women and
Children's Medical Center / UCSD (Kermany et al.), NLM with Montgomery County DHHS and Shenzhen No.3 People's
Hospital (TB sets), MedMNIST v2. Full citations are in [DATA.md](DATA.md). Methods: BiomedCLIP (Zhang et al.,
2023), FAISS (Douze et al., 2024), k-NN out-of-distribution detection (Sun et al., ICML 2022), NegEx (Chapman et
al., 2001), supervised contrastive learning (Khosla et al., 2020), occlusion sensitivity (Zeiler and Fergus, 2014), Grad-CAM
(Selvaraju et al., 2017; tested and not used).
