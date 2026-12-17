# SimiRad: find similar past exams

SimiRad is a research demo of **content-based medical image retrieval**. You give it a query image and it
returns the *k* most visually similar exams from an indexed archive. Each retrieved image is shown **next to
its radiology report** when the archive has one (indication, findings, impression), with its label and a
cosine similarity score.

It is meant to **assist** a radiologist ("show me past cases that look like this one, and what was reported
for them"). **It never diagnoses.** The reports belong to other, archived patients.

Two kinds of data, for two jobs:

* **MedMNIST v2** (ChestMNIST, PneumoniaMNIST, DermaMNIST) is the **quantitative benchmark**: its labels are
  reliable ground truth for precision@k and mAP, but it has no clinical text.
* **IU X-Ray** (Indiana University chest X-rays, Open-i) is the **realistic demo archive**: 7,470 chest
  X-rays, each with its real, de-identified radiology report. That image + report pairing is what SimiRad
  would index from an imaging center's own archive.

> [!WARNING]
> **Research prototype, not a medical device.** SimiRad has no regulatory clearance (CE/FDA) and must not be
> used for clinical decisions. Retrieved reports and labels describe other patients; they are not a report or
> a prediction for the query.
> Indexing a real hospital archive requires **ethics / IRB approval**, a data-protection basis (e.g. GDPR),
> and **anonymization** of every image *before* indexing (see [DICOM and anonymization](#dicom-and-anonymization)).

![Query vs top-5 retrieved exams](results/qualitative.png)

## How it works

```
image ──► BiomedCLIP image encoder (ViT-B/16, 512-d) ──► L2-normalize ──► FAISS inner-product search ──► top-k + metadata
```

| Part | Choice |
|---|---|
| Embeddings | [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) via `open_clip`, **image tower only**, L2-normalized, so inner product = cosine similarity |
| Baseline | ImageNet ResNet50 (torchvision `IMAGENET1K_V2`), 2048-d pooled features, L2-normalized |
| Index | FAISS `IndexFlatIP` (exact, default) or `IndexHNSWFlat` (approximate), saved to disk with a parquet metadata table |
| UI | Gradio app "SimiRad": upload a PNG/JPG (or DICOM), get top-k **result cards**, each retrieved image next to its report, plus filters by archive and label, a zoomable image viewer and a metadata table |
| Benchmark data | MedMNIST v2 at 224 px (ChestMNIST, PneumoniaMNIST, DermaMNIST), no login |
| Demo archive | IU X-Ray (Open-i, NLM): chest X-rays + de-identified reports, no login, checksum-verified |
| Your archive | Any PNG/JPG/DICOM folder + optional CSV of reports (same format as IU X-Ray), see below |

## Demo archive with reports: IU X-Ray

The [Indiana University Chest X-ray Collection](https://openi.nlm.nih.gov/faq) (Demner-Fushman et al.,
JAMIA 2016), distributed by the U.S. National Library of Medicine through Open-i: **7,470 chest X-ray images**
(frontal and lateral views) from **3,851 studies**, each with a de-identified radiology report
(INDICATION, COMPARISON, FINDINGS, IMPRESSION) and MeSH tags such as `Opacity/lung/base/left/mild`.
Public download, no login.

`simirad-prepare` fetches it automatically (or run `simirad-fetch-iu` on its own) into `cache.iu_xray`:

1. **Download.** `NLMCXR_png.tgz` (1.36 GB) and `NLMCXR_reports.tgz` (1.1 MB). Open-i throttles every
   connection (10-60 KB/s), so SimiRad downloads 4 MB chunks over parallel connections and can resume.
2. **Verify.** Open-i publishes **no checksum files** (its HTTP ETag only encodes size and date), so a
   download is accepted only if (a) its byte size matches; (b) the whole gzip stream decompresses and matches
   the **CRC-32 and length in the gzip trailer**, a checksum the publisher wrote when the archive was made
   (it also catches any error in reassembling a parallel download); (c) its SHA-256 matches the value pinned
   in `src/simirad/iu_xray.py`, taken on 2026-12-17 from copies that passed (b) (two independent downloads of
   the reports archive gave the same hash); and (d) it holds exactly the 7,470 PNG / 3,955 XML files that
   Open-i states.

   | File | Bytes | gzip CRC-32 | SHA-256 |
   |---|---|---|---|
   | `NLMCXR_png.tgz` | 1,360,814,128 | `76989a7f` | `baf3abfe19ba5d58efe69002aed1e71aa2e6d5efb3238db9adcac210ad44bdf2` |
   | `NLMCXR_reports.tgz` | 1,112,632 | `408af444` | `8fb6de7eec73d8c3665067ad4bb003ccd57f971ae316d2642e1627ac7268667a` |

3. **Extract safely** (tar `data` filter: no absolute paths, `..`, links or devices) and **parse the XML
   reports** into `iu_xray.csv`, one row per image: `path, label, report, split, study_id, indication,
   comparison, findings, impression, mesh`. This is SimiRad's generic "folder + CSV" format, the same one you
   would export from your own archive.

| | Studies | Images |
|---|---|---|
| Archive (indexed, shown in the app) | 3,683 | 7,142 |
| Held-out queries (app examples) | 168 | 328 |

Whole studies are held out (a seeded hash of the study id), so a study's frontal and lateral views are never
split between archive and queries. The label is `normal` / `abnormal` / `not indexed`, derived from the
report's MeSH tags. It is **only used for filtering** in the app (4,602 abnormal, 2,696 normal and 172
not-indexed images), never for benchmarking. Images are letterboxed to 224 px for the encoder (aspect ratio
kept, nothing cropped), and the app displays the original PNG.

**Scope.** IU X-Ray is a small, single-modality demo set (chest X-rays from one U.S. hospital network). It is
not a validation set, and SimiRad makes **no claim of large-scale or clinical validation** from it.

**Licence.** CC BY-NC-ND 4.0 (attribution, **non-commercial**, no derivatives). The images and reports are
downloaded by each user and are not redistributed in this repo, except for the downscaled screenshot in this
README (attribution below the image).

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

Each step reads `config.yaml` (seed, datasets, subsampling, model, index type) and caches its output, so
re-running a step skips work that is already done.

```powershell
simirad-prepare                  # download MedMNIST + IU X-Ray, verify, write memory-mapped image stores + metadata
simirad-embed                    # embed archive + query splits with BiomedCLIP and ResNet50 -> .npy cache
simirad-index                    # build the FAISS index (default: BiomedCLIP, flat) -> indexes/biomedclip_flat/
simirad-index --type hnsw        # optional approximate index
simirad-eval                     # MedMNIST benchmark: P@1/5/10, mAP, CIs, combined index, figure -> results/
simirad-app                      # http://127.0.0.1:7860
simirad-fetch-iu                 # optional: only download + verify + convert IU X-Ray (--verify-only to re-check)
```

![SimiRad result cards: each retrieved chest X-ray next to its report](results/app_screenshot.jpg)

<sub>Top-3 result cards for a held-out IU X-Ray query, rendered with the app's own search and card code
(`SimiRadService.search` + `render_cards`). Images and reports: Indiana University Chest X-ray Collection,
Open-i / U.S. National Library of Medicine, [CC BY-NC-ND 4.0](http://creativecommons.org/licenses/by-nc-nd/4.0/),
shown downscaled.</sub>

In the app, the archive filter starts on IU X-Ray (`app.default_datasets`), so results come with reports.
Each card says the report belongs to **a different, archived patient**. Clear the filter to search all
archives. MedMNIST results show their label only.

Every command takes `--config path/to/config.yaml`. `prepare`, `embed` and `eval` also take `--only <dataset ...>`.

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

### Plug in a local archive (PNG/JPG/DICOM)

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

## Results

The benchmark uses **MedMNIST only** (IU X-Ray has `benchmark: false`: it is the demo archive, and its
normal/abnormal tags are too coarse to serve as retrieval ground truth).

**Protocol.** For each dataset the held-out **test** split is the query set, and it is searched against
that dataset's **train** split (the archive). A retrieved exam is relevant if its label equals the query's
label. P@k is the share of relevant exams in the top *k*. mAP is computed over the full ranking of the
archive. **Chance** is what a random ranking would score given the label frequencies. ChestMNIST is
subsampled to 20,000 archive and 1,000 query images, DermaMNIST to 1,000 queries, and PneumoniaMNIST uses
all of its images (seed 42). Exact search with both models' L2-normalized embeddings.
Full tables: [`results/results.md`](results/results.md).

| Dataset (archive / queries / labels) | Model | P@1 | P@5 | P@10 | mAP |
|---|---|---|---|---|---|
| **ChestMNIST** (20,000 / 1,000 / 415 label sets) | chance | 0.303 | 0.303 | 0.303 | 0.303 |
| | ResNet50 (ImageNet) | 0.365 | 0.356 | 0.354 | 0.327 |
| | **BiomedCLIP** | 0.365 | 0.353 | 0.355 | **0.352** |
| **PneumoniaMNIST** (4,708 / 624 / 2) | chance | 0.561 | 0.561 | 0.561 | 0.561 |
| | ResNet50 (ImageNet) | 0.840 | 0.842 | 0.834 | 0.698 |
| | **BiomedCLIP** | **0.897** | **0.896** | **0.891** | **0.743** |
| **DermaMNIST** (7,007 / 1,000 / 7) | chance | 0.484 | 0.484 | 0.484 | 0.484 |
| | ResNet50 (ImageNet) | 0.756 | 0.686 | 0.670 | 0.533 |
| | **BiomedCLIP** | **0.789** | **0.724** | **0.706** | **0.575** |
| **Macro mean** | chance | 0.449 | 0.449 | 0.449 | 0.449 |
| | ResNet50 (ImageNet) | 0.654 | 0.628 | 0.619 | 0.519 |
| | **BiomedCLIP** | **0.684** | **0.657** | **0.651** | **0.557** |

**BiomedCLIP minus ResNet50**, as a paired bootstrap over queries (2,000 resamples, 95% CI):

| Dataset | Δ P@10 | Δ mAP |
|---|---|---|
| ChestMNIST | +0.001 [−0.010, +0.012] (tie) | +0.025 [+0.022, +0.028] |
| PneumoniaMNIST | +0.057 [+0.041, +0.073] | +0.046 [+0.032, +0.058] |
| DermaMNIST | +0.036 [+0.024, +0.048] | +0.042 [+0.038, +0.046] |

**ChestMNIST with relaxed relevance** (a hit if the exams share at least one finding, or both are "no finding"):
chance 0.353 · ResNet50 P@10 0.422 / mAP 0.379 · **BiomedCLIP P@10 0.440 / mAP 0.411**.

**One combined index** over the three MedMNIST archives (31,715 exams, 2,624 queries), as in the app, whose
index also holds the 7,142 IU X-Ray images:

| Model | P@10 (dataset and label match) | same-archive@10 | Flat ms/query | HNSW ms/query | HNSW recall@10 |
|---|---|---|---|---|---|
| ResNet50 | 0.581 | 0.988 | 23.9 | 1.03 | 0.999 |
| **BiomedCLIP** | **0.607** | **0.990** | **6.2** | **0.45** | 0.999 |

What the numbers say:

* **BiomedCLIP beats the ImageNet baseline on every dataset by mAP**, and by P@k on PneumoniaMNIST
  (+5.7 points P@10) and DermaMNIST (+3.6). All of these confidence intervals exclude zero.
* **ChestMNIST is hard for both models.** With the strict exact-set rule they are only about 5 points above
  chance and tied on P@10. Many findings are small or subtle, the images are 224 px, and "no finding"
  dominates the label space. BiomedCLIP ranks the archive better as a whole (higher mAP), and it pulls
  ahead under the relaxed rule.
* **Modalities stay apart.** 99% of the top-10 neighbours come from the query's own archive, even in one mixed
  index. For BiomedCLIP, *every* cross-archive hit (275 of 26,240) is between the two chest X-ray archives
  (pediatric PneumoniaMNIST and adult ChestMNIST). ResNet50 also retrieves a skin image for one chest query.
* **Search cost is negligible.** Exact search over 31.7k vectors takes about 6 ms on CPU (BiomedCLIP is
  512-d, ResNet50 is 2048-d). HNSW is about 13× faster at 0.999 recall. The bottleneck is encoding the
  query image. BiomedCLIP embeds about 72 images/s on a GTX 1660 Ti in fp32 (about 14 ms per image when batched).
* On this GPU (GTX 16xx, no tensor cores) **fp16 was about 4× slower than fp32**, so `fp16` is off by
  default in `config.yaml`. Turn it on for RTX-class cards.

The figure at the top shows **one uniformly random held-out query per dataset** (seed 42), not cherry-picked
examples. It includes a ChestMNIST failure, where a consolidation retrieves "no finding" neighbours.

## Tests

```powershell
pytest
```

The tests cover embedding shape, dtype and L2 normalization (a toy encoder, plus the real BiomedCLIP when its
weights are cached), index save/load round-trips for flat and HNSW, search correctness on a small synthetic
set (self-match with score 1, agreement with brute force, unseen queries finding their own class,
label/dataset filters), the metric maths checked against hand-computed values, DICOM anonymization (patient,
private and nested tags are gone; the written file no longer contains the name or MRN), the folder loader
(report columns carried into the store, study-level splits, aspect-preserving letterbox), IU X-Ray parsing
(sections, MeSH labels, one row per image, no study split across archive and queries), checksum checks,
the tar extractor against path-traversal / absolute-path / symlink members, the chunked downloader
(including resume) against a local Range server, and HTML escaping of reports in the result cards.

## Project layout

```
config.yaml              seed, cache dirs, datasets, models, index, eval, app
src/simirad/
  config.py              config loading, cache/temp routing, seeding, device selection
  data.py                MedMNIST / folder / prepared-store datasets (one interface)
  dicom_io.py            DICOM reading + anonymization
  iu_xray.py             IU X-Ray: download, checksum verification, safe extraction, XML reports -> CSV
  prepare.py             step 1: build memory-mapped image stores + metadata
  embed.py               encoders (BiomedCLIP, ResNet50, toy) + step 2: cached embeddings
  index.py               SimiIndex (FAISS flat/HNSW + metadata, save/load, filters) + step 3
  evaluate.py            P@k, mAP, chance level, combined-index benchmark, figure
  app.py                 Gradio UI (result cards: image + report)
tests/                   pytest suite
results/                 results.md / results.csv / combined_index.csv / qualitative.png
```

## Limitations

* **Labels are a weak stand-in for "clinically similar".** The evaluation treats two exams as relevant only
  if their labels are identical. Clinically useful similarity (same finding, location, severity, patient
  context) is richer than that and would need expert relevance judgments to measure.
* **ChestMNIST relevance is strict.** It is multi-label (14 findings), so a hit requires the *exact same set*
  of findings. A query with "effusion + infiltration" is not matched by an exam with only "effusion". Labels
  come from NLP-mined reports (NIH ChestX-ray14) and are noisy.
* **Class imbalance.** PneumoniaMNIST (≈74% pneumonia in the archive) and DermaMNIST (≈67% nevi) have a high
  chance level. Compare each model against the *chance* row, not against 0.
* **Low resolution and preprocessing.** MedMNIST images are center-cropped and downsampled. Real DICOMs
  (full dynamic range, multiple views, 3D series) are a different problem, and SimiRad only uses the middle
  frame of a multi-frame object.
* **Off-the-shelf encoder.** BiomedCLIP is not fine-tuned for retrieval on these archives. Fine-tuning,
  multi-view fusion or region-level retrieval could do better.
* **No report text** in MedMNIST: its results show a label only.
* **IU X-Ray is a demo, not a validation.** About 7.5k images from about 3.9k studies, one modality (chest
  X-ray), one U.S. hospital network, and studies from the 2010s. Retrieval quality on it is not measured
  quantitatively, because its only labels are coarse MeSH-derived normal/abnormal tags. Reports are
  de-identified (`XXXX` replaces removed words), 514 studies have no FINDINGS section, and SimiRad does not
  tell frontal from lateral views (a query usually retrieves its own view type, since the two look different).
* **Anchoring risk.** Showing other patients' reports next to similar images can anchor a reader. Visual
  similarity is not diagnostic similarity: a near-identical image can carry a different report.
* **HNSW is approximate.** It can miss true neighbours, and it can return fewer than *k* results under a very
  restrictive filter.
* **Licences.** MedMNIST is CC BY 4.0, but DermaMNIST derives from HAM10000 (CC BY-NC 4.0, non-commercial).
  IU X-Ray is CC BY-NC-ND 4.0: **non-commercial use only**, so check before using it outside research
  (e.g. in a commercial setting). The only dataset images in this repo are the thumbnails in
  `results/qualitative.png` (MedMNIST v2, Yang et al. 2023: ChestMNIST from NIH ChestX-ray14, PneumoniaMNIST
  from Kermany et al. 2018, DermaMNIST from HAM10000) and the downscaled IU X-Ray screenshot
  `results/app_screenshot.jpg`. The datasets themselves are downloaded by `simirad-prepare`.

## Disclaimer

SimiRad is a **research prototype** for exploring image retrieval. It is **not a medical device**. It is not
validated for clinical use and must not be used to diagnose, treat or triage patients. Retrieved exams and
their reports and labels are shown as context for a qualified reader, who stays responsible for every
interpretation.
Using SimiRad on real patient archives requires approval from an **ethics committee / IRB**, a lawful basis
under the applicable data-protection law, and **anonymization** of all images and metadata before indexing.

## Acknowledgements

* IU X-Ray: Demner-Fushman D. et al., *Preparing a collection of radiology examinations for distribution and retrieval*, J Am Med Inform Assoc 23(2):304-310, 2016. Data: Open-i, U.S. National Library of Medicine, CC BY-NC-ND 4.0.
* MedMNIST v2: Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 2023.
* BiomedCLIP: Zhang et al., *BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs*, 2023.
* FAISS: Douze et al., *The Faiss library*, 2024.
