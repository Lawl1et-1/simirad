# SimiRad: find similar past exams

SimiRad is a research demo of **content-based retrieval for chest X-rays**. Give it a chest X-ray and it returns
the most visually similar exams from a multi-institution archive, each shown **next to its radiology report or
clinical note** when the source has one, with its institution, view, normalized findings and a similarity score.

It is meant to **assist** a radiologist ("show me past cases that look like this one, and what was reported for
them"). **It never diagnoses**, and the retrieved reports belong to other, archived patients.

Project page: **https://lawl1et-1.github.io/simirad/**

> [!WARNING]
> **Research prototype, not a medical device.** No regulatory clearance (CE/FDA); not validated for clinical use; must
> not be used for diagnosis, treatment or triage. Retrieved reports and labels describe other patients. Indexing a
> real hospital archive requires **ethics / IRB approval**, a data-protection basis (e.g. GDPR) and **anonymization**.

![SimiRad result cards: chest X-rays from two institutions next to their report / labels](results/app_screenshot.jpg)

<sub>Top-4 results for a held-out IU X-Ray query (sources: IU X-Ray, NIH ChestX-ray14, Kermany; one result per
patient), rendered with the app's own search and card code. IU X-Ray: Indiana University Chest X-ray Collection,
Open-i / U.S. National Library of Medicine, [CC BY-NC-ND 4.0](http://creativecommons.org/licenses/by-nc-nd/4.0/).
NIH ChestX-ray14: NIH Clinical Center, https://nihcc.app.box.com/v/ChestXray-NIHCC (Wang et al., CVPR 2017).
Shown downscaled.</sub>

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
image -> [guard: is it a chest X-ray?] -> BiomedCLIP image encoder (512-d, L2-normalized) -> FAISS cosine search
      -> [per-archive similarity threshold] -> [one result per patient] -> cards: image + report + metadata
```

| Part | Choice |
|---|---|
| Embeddings | [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) image tower (zero-shot, default) |
| Baselines | ImageNet ResNet50; BiomedCLIP with its last 2 blocks fine-tuned on NIH (`simirad-finetune`) |
| Index | FAISS `IndexFlatIP` (exact) or `IndexHNSWFlat`; parquet metadata (institution, view, patient, findings, report) |
| Guard | "Unsupported image type" (k-NN out-of-distribution check) and "No similar exam found" (per-archive similarity threshold), calibrated on validation splits |
| Diversification | at most one image per patient (or study) and no near-duplicates in the top-k |
| UI | Gradio: PNG/JPG/DICOM upload; filters by source and by finding (optional, empty by default); result cards |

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
simirad-app                      # http://127.0.0.1:7860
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
- **Sources:** loaders for the new sources (12-bit images, clinical-note parsing, Kermany patient-leak filter, NIH
  official test patients).
- **Labels:** the negation-aware labeler.
- **Views:** clustering, robust to outliers.
- **Guard:** conformal maths and coverage, unsupported and no-match answers, diversification, stale calibration.
- **Evaluation and robustness:** helpers.
- **App:** answers and HTML escaping.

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
  app.py                 Gradio UI (result cards, filters)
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
al., 2001), supervised contrastive learning (Khosla et al., 2020).
