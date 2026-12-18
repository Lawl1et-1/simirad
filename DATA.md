# SimiRad data card

All data is public and was downloaded **without any login, registration or data-use agreement**, into a local
cache (`D:/cache/...`, see `config.yaml: cache`). **No dataset images or reports are stored in this repository**,
except downscaled, attributed screenshots of the app and MedMNIST thumbnails in `results/qualitative.png`. The
browser demo redistributes small copies of the three sources whose terms allow it (see
[Online demo](#online-demo-public-subset)). SimiRad is a research prototype, not a medical device. None of these
datasets validates it for clinical use.

## Sources in the archive (the app's index)

| Source | Institution, country | Images used | Patients | Views | Labels (source) | Text | Licence / terms |
|---|---|---|---|---|---|---|---|
| IU X-Ray | Indiana University hospital network, USA | 7,470 (all) | 3,851 studies | frontal + lateral (inferred) | MeSH tags, manually coded from the reports | full report: indication, comparison, findings, impression (de-identified, `XXXX`) | **CC BY-NC-ND 4.0** (non-commercial, no derivatives) |
| NIH ChestX-ray14 (subset) | NIH Clinical Center, Bethesda, USA | 4,999 (`images_001.tar.gz`, the first archive file) | 1,335 | frontal (PA/AP) | 14 findings mined from reports by NLP (NIH estimates >90% accuracy) | none (NIH does not release the reports) | "Usage unrestricted"; link the NIH download site, acknowledge the NIH Clinical Center, cite Wang et al. 2017 |
| Kermany pediatric | Guangzhou Women and Children's Medical Center, China | 5,305 of 5,856 | 2,790 | frontal | normal / bacterial / viral pneumonia (expert-graded) | none | **CC BY 4.0** |
| Montgomery TB | Montgomery County Dept. of Health and Human Services TB program, Maryland, USA | 138 (all) | 138 | frontal (PA) | normal / tuberculosis | clinical reading: sex, age, finding notes | NLM terms: research use, **do not share the data set outside your research group/organization**, attribute NLM, cite Candemir et al. 2014 and Jaeger et al. 2014 |
| Shenzhen TB | Shenzhen No.3 People's Hospital, Guangdong, China | 662 (all) | 662 | frontal | normal / tuberculosis | clinical reading: sex, age, finding notes | same NLM terms as Montgomery; cite Jaeger et al. 2014 |

**Not in the archive:**

- ChestMNIST and PneumoniaMNIST (MedMNIST v2, CC BY 4.0) stay the **quantitative benchmark**. They are
  downsampled copies of NIH ChestX-ray14 and of the Kermany images, so indexing them as well would put the same
  pictures in the archive twice and leak across sources.
- DermaMNIST (dermoscopy, CC BY-NC 4.0) is not radiology. It is only an optional extra benchmark (`simirad-eval --extra`).
- Six MedMNIST sets of other image types are used **only to test the guard**: dermoscopy, breast ultrasound, fundus
  photos, abdominal CT, retinal OCT and blood-cell microscopy, all from their test splits.

**What the terms mean in practice.** The IU X-Ray and DermaMNIST licences are non-commercial (and IU X-Ray also
no-derivatives), so a commercial deployment needs other data. The NLM TB sets ask you not to share the data set
outside your research group or organization: do not copy or publish their images, and check whether showing
them to an outside audience counts as sharing (set `enabled: false` for `montgomery` and `shenzhen` to leave
them out).

## Labels behind keyword search

Keyword search (`keyword.py`) matches a finding on each source's own records, so its quality is theirs:

| Source | What a finding is matched on | Quality |
|---|---|---|
| NIH ChestX-ray14 | the 14 labels | mined from reports by NLP (authors: over 90% precision on a hand-checked subset; later studies found more noise) |
| Kermany | normal / bacterial / viral pneumonia | expert-graded (Kermany et al., 2018) |
| Montgomery, Shenzhen (local app only) | normal / tuberculosis | clinical readings |
| IU X-Ray | MeSH tags, and every report sentence read by the negation-aware rules (`vocab.py`) | MeSH coded by hand from the reports; the rules were checked on held-out sentences ([results/keyword_search.md](results/keyword_search.md)) |

"Definite" means a label, a MeSH tag or a positive report sentence; "possible" an uncertain or past mention only.

## Online demo (public subset)

The [browser demo](https://lawl1et-1.github.io/simirad/demo/) and its dataset repo
([Lawl1et-1/simirad-archive](https://huggingface.co/datasets/Lawl1et-1/simirad-archive), folder `web/`) hold **every
image whose terms allow a public, non-commercial demo**: IU X-Ray (6,732), NIH ChestX-ray14 (3,691) and Kermany
(4,156), that is 14,579 of the 15,121 archived images. `simirad-build-web --step assets` writes them as thumbnails
(JPEG, longest side 256 px) and as the 224 px letterboxed images their embeddings were computed from (PNG, used for
the heatmaps), with their metadata and reports, without local file paths; the dataset card attributes every source.

- **One DermaMNIST image** (MedMNIST v2, derived from HAM10000; CC BY-NC 4.0) is published as the demo's example of an
  image the guard refuses (`web/examples/unsupported_dermoscopy_example.png`), with attribution in the dataset card and
  the demo's About text.
- **Montgomery and Shenzhen are not published.** NLM asks not to share these sets outside a research group, so
  they stay in the local app. Nothing learnt from them is published either: the demo's "same findings" model
  (`web/models/findings_f16.onnx`, RAD-DINO + a projection head) uses a head trained on IU X-Ray, NIH and Kermany
  only; the head trained on all five sources stays local.
- **IU X-Ray** is CC BY-NC-ND 4.0: the demo is non-commercial and shows the images and reports unmodified apart
  from format and size (CC 4.0 allows such technical changes). Heatmap overlays and region outlines are drawn in the
  visitor's browser, on request, and are not published as files.
- **Nothing flows back.** The demo runs in the visitor's browser: uploaded images and typed text are processed on the
  device and never sent anywhere; the only network traffic is the download of this public archive, the models and
  the ONNX Runtime library (from the jsDelivr CDN).
- The demo's guard is **recalibrated** on the validation splits of the three public sources
  ([results/guard_public.md](results/guard_public.md)), then on the browser model's embeddings of the same images
  ([results/web_guard.md](results/web_guard.md)).

## Download and verification

| File | Where from | Size | Check |
|---|---|---|---|
| `NLMCXR_png.tgz`, `NLMCXR_reports.tgz` | openi.nlm.nih.gov | 1.36 GB, 1.1 MB | gzip CRC-32 in the trailer (written by the publisher), SHA-256 pinned in `iu_xray.py`, exactly 7,470 PNG / 3,955 XML |
| `images_001.tar.gz` | NIH Box (public static link) | 2.01 GB | **MD5 `fe8ed0a6961412fddcbb3603c11b3698`, as published in NIH's FAQ** |
| `Data_Entry_2017_v2020.csv`, `train_val_list.txt`, `test_list.txt` | NIH Box shared folder | 9 MB | official metadata and patient-level split |
| `ChestXRay2017.zip` (dataset v2) | Mendeley Data | 1.24 GB | **SHA-256 `13efc055…1ce36`, as published by Mendeley**; zip CRC-32 per file |
| Montgomery + Shenzhen images and readings | Hugging Face mirror `Famatsu123/montgomery-shenzhen-tuberculosis-cxr` | 4.38 GB | **every one of the 1,600 files byte-identical to NLM's official zips**: CRC-32 and size compared with the central directories of `NLM-MontgomeryCXRSet.zip` / `ChinaSet_AllFiles.zip`, read from openi.nlm.nih.gov |
| MedMNIST `*.npz` | Zenodo | 0.03-3.9 GB | MD5 published in `medmnist.INFO` |

Notes:

- **Montgomery/Shenzhen mirror.** Open-i throttles every connection (10-60 KB/s), so the files came from the
  mirror. NLM's own data host (`data.lhncbc.nlm.nih.gov`) serves a certificate that does not cover its name, so it
  was not used.
- **Download hardening.** Downloads use parallel byte-range requests in fixed chunks. A chunk is accepted only if
  the server answered HTTP 206 with exactly the requested length, after a Zenodo server once answered 200 with the
  whole file and silently corrupted an append-based download (the MD5 check caught it).

## Unified schema and labels

Every source is converted to one CSV (`sources.py`; IU X-Ray: `iu_xray.py`), the same format a center's own
archive export would use. Columns:

- **image and origin:** `path`, `source`, `institution`, `country`, `view`;
- **patient:** `patient_id`, `study_id`, `age`, `sex`;
- **labels:** `label` (the source's own) and `finding_labels`;
- **text and split:** `report`, `split`.

`finding_labels` maps every source onto **one vocabulary** (`vocab.py`): the 14 NIH findings + tuberculosis,
opacity, granuloma, or `no finding`. NIH labels, Kermany folders and the TB file names map directly. IU X-Ray
uses its manually coded MeSH tags, where negation is already resolved. The Montgomery and Shenzhen notes go
through a NegEx-style labeler that handles negation ("no effusion"), post-negation ("has resolved"),
pseudo-negation ("no change in the opacity") and uncertainty ("possible pneumonia" is not counted).

On IU X-Ray the labeler was checked against the MeSH coding of 3,851 reports:

- 99.3% of the MeSH-normal reports get no positive finding.
- Precision is 0.85-0.99 for most findings, lower for nodule (0.59) and mass (0.63).

As in NIH's definition, `no finding` means none of the vocabulary findings, which is not the same as "normal".

**Views.** IU X-Ray does not record frontal vs lateral. `views.py` clusters its image embeddings into two groups
and calls frontal the one closer to the images of sources that are known to be frontal. Self-check: 99.6% of
the 3,208 two-image studies come out as one frontal + one lateral (3,821 frontal and 3,649 lateral images).

## Splits (patient-level, seeded; test queries are never used for training, tuning or thresholds)

| Source | Archive | Validation (calibration, fine-tuning early stop) | Query (test) | How |
|---|---|---|---|---|
| IU X-Ray | 6,732 | 410 | 328 | hash of the study id |
| NIH ChestX-ray14 | 3,691 | 341 | 967 (62 patients) | NIH's official test patients = queries; 10% of the other patients = validation |
| Kermany | 4,156 | 525 | 624 | official test split = queries; 10% of train patients = validation |
| Montgomery | 101 | 16 | 21 | hash of the patient id (20% query, 10% validation) |
| Shenzhen | 441 | 82 | 139 | same |

Kermany's official train/test split shares patients. The 551 train images of patients who also appear in the
test split were dropped, so no patient is on both sides. NIH's query images come from only 62 patients (many
follow-ups), so confidence intervals resample patients, not images.

## Data-quality checks

- **Near-duplicates.** 48 archive images have a near-identical neighbour (cosine >= 0.995). In every case it is an
  image of the same patient, never another patient and never another source. The app shows one result per patient
  and drops near-duplicates.
- **Defective images.** The guard's image-type check also flags broken images: 4 of the 15k+ score far below its
  threshold, all in IU X-Ray. Two (study `CXR2084`, validation split) are blank white, `CXR3809_IM-1919-1003002` is a
  uniform noise-like texture, and `CXR2560_IM-1064-4001` is almost entirely overexposed. They are kept as published;
  being far from every real chest X-ray, they are never retrieved for one.
- **Patient leakage in Kermany's official split**: fixed as described under Splits.
- **IU X-Ray views** are inferred; the self-check is described above.

## Known biases and limitations

- **Hospital fingerprints.** Each source has its own scanners, image processing, borders, burned-in markers
  ("L", "PORTABLE", rulers), bit depth (Montgomery 12-bit, 4020x4892) and resolution. An image encoder can
  recognise the hospital before the pathology; the cross-institution evaluation quantifies the effect.
- **Population shift.** Kermany is pediatric (ages 1-5); the others are adults. Shenzhen and Kermany are from
  China, the rest from the USA.
- **Prevalence differs by design.** TB is ~50% in Montgomery/Shenzhen and pneumonia ~74% in Kermany, far above
  clinical prevalence.
- **Label noise.** NIH labels are NLP-mined (>90% accuracy, per NIH). IU MeSH coding is manual but not exhaustive.
  The TB labels are the clinical diagnosis, not image-only reads. `no finding` can hide findings outside the
  vocabulary.
- **Only chest X-rays**, frontal and lateral (lateral only in IU X-Ray). Nothing here supports other body parts
  or modalities; the guard refuses them.
- **Subsets.** NIH is a documented subset, the first archive file (patients 1-1,335): not random, and small
  compared with the full 112,120 images. Montgomery (138) and Shenzhen (662) are small, so their numbers have
  wide confidence intervals.
- **De-identification** was done by the publishers. IU reports contain `XXXX` placeholders. NIH, Montgomery and
  Shenzhen keep age and sex, which the app displays.

## Considered and left out

| Dataset | Why it is not included |
|---|---|
| CheXpert (Stanford) | requires registration and acceptance of a research use agreement |
| MIMIC-CXR (PhysioNet) | credentialed access, training and a data use agreement |
| VinDr-CXR (PhysioNet) | credentialed access and a data use agreement |
| PadChest (BIMCV) | access request / registration |
| RSNA Pneumonia, SIIM-ACR Pneumothorax | hosted as Kaggle competitions: login and competition rules |
| JSRT | application and agreement with the Japanese Society of Radiological Technology |
| COVID-19 image data collection (ieee8023) | licence differs per image and is unclear for many of them |
| Full NIH ChestX-ray14 (42 GB, 12 files) | too large for this demo; the documented subset `images_001` is used |
| Kermany dataset v3 (8.4 GB, OCT included) | over the 5 GB budget; v2's chest-X-ray-only zip (1.24 GB, same images) is used |

**MIMIC-CXR-JPG loader (off by default, nothing downloaded).** `sources.build_mimic_cxr` reads a release you download
yourself after PhysioNet's credentialing (`config.yaml: datasets.mimic_cxr`, `enabled: false`; files under
`cache.mimic_cxr`): the metadata, CheXpert-label and split CSVs (plain or `.gz`), `files/`, and optionally the reports'
FINDINGS and IMPRESSION sections. CheXpert 1 becomes a definite finding and -1 a possible one; "no finding" only when
CheXpert says so. The official split is kept (train / validate / test become archive / val / query), frontal views
only, with a seeded subsample of studies (`max_studies`). Its data use agreement forbids sharing, so it would never
enter the public demo or any published file. It has not been run on real MIMIC data here; the tests use a synthetic
release of the same layout.

## Models and the images they were trained on

The finding comparison (`simirad-findings`, results/findings.md) uses three frozen image encoders. What each one saw
before SimiRad matters: an encoder that was pretrained on a test image may embed it unusually well.

| Encoder | Licence | Pretraining data | Overlap with SimiRad's images |
|---|---|---|---|
| BiomedCLIP (the app's) | MIT | PMC-15M: figure-caption pairs from PubMed Central articles | none known (no source here is PMC figures) |
| RAD-DINO (`microsoft/rad-dino`) | MIT | 882,775 chest X-rays, self-supervised (no labels): MIMIC-CXR, CheXpert, NIH ChestX-ray14, PadChest, BRAX | **every NIH ChestX-ray14 image used here** (archive, validation and test) is in its published training list; none of IU X-Ray, Kermany or the TB sets |
| torchxrayvision DenseNet121 `densenet121-res224-chex` | Apache-2.0 | CheXpert only, with its labels | none (CheXpert is not a SimiRad source) |

RAD-DINO's NIH results are therefore reported separately from the other sources. Considered and not used:
`StanfordAIMI/dinov2-base-xray-224` (its training data is not documented, so overlap cannot be checked), XraySigLIP
(2.6 GB, non-commercial licence) and Google's CXR Foundation (gated, TensorFlow).

## Citations

- Demner-Fushman D. et al. Preparing a collection of radiology examinations for distribution and retrieval. *JAMIA* 23(2):304-310, 2016.
- Wang X. et al. ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. *IEEE CVPR*, 3462-3471, 2017. Data: https://nihcc.app.box.com/v/ChestXray-NIHCC (NIH Clinical Center).
- Kermany D.S. et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell* 172(5):1122-1131, 2018. Data: Mendeley Data, doi:10.17632/rscbjbr9sj.2.
- Jaeger S. et al. Automatic tuberculosis screening using chest radiographs. *IEEE TMI* 33(2):233-245, 2014.
- Candemir S. et al. Lung segmentation in chest radiographs using anatomical atlases with nonrigid registration. *IEEE TMI* 33(2):577-590, 2014.
- Jaeger S. et al. Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. *Quant Imaging Med Surg* 4(6):475-477, 2014.
- Yang J. et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10:41, 2023.
