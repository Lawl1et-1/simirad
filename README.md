# SimiRad: find similar past exams

SimiRad is a research demo of **content-based medical image retrieval**. You give it a query image and it
returns the *k* most visually similar exams from an indexed archive, with each exam's metadata (label or
diagnosis, report text when the archive has one) and a cosine similarity score.

It is meant to **assist** a radiologist ("show me past cases that look like this one"). **It never diagnoses.**

> [!WARNING]
> **Research prototype, not a medical device.** SimiRad has no regulatory clearance (CE/FDA) and must not be
> used for clinical decisions. The labels of retrieved exams are not a prediction for the query.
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
| UI | Gradio app "SimiRad": upload a PNG/JPG (or DICOM), get a top-k gallery with scores, a metadata table, and filters by archive and label |
| Data | MedMNIST v2 at 224 px (ChestMNIST, PneumoniaMNIST, DermaMNIST): downloads without any login. A local PNG/JPG/DICOM folder can be plugged in through config |

## Setup

Python **3.11**. Install a PyTorch build that matches your hardware first, then the package:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel
pip install -e ".[dev]"
```

Everything runs on a CUDA GPU if one is available, otherwise on CPU (embedding the ~43k images then takes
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
simirad-prepare                  # download MedMNIST (224 px), subsample, write memory-mapped image stores + metadata
simirad-embed                    # embed archive + query splits with BiomedCLIP and ResNet50 -> .npy cache
simirad-index                    # build the FAISS index (default: BiomedCLIP, flat) -> indexes/biomedclip_flat/
simirad-index --type hnsw        # optional approximate index
simirad-eval                     # P@1/5/10 + mAP, combined-index benchmark, qualitative figure -> results/
simirad-app                      # http://127.0.0.1:7860
```

![SimiRad Gradio app](results/app_screenshot.jpg)

Every command takes `--config path/to/config.yaml`. `prepare`, `embed` and `eval` also take `--only <dataset ...>`.

### Use from Python

```python
import simirad
from simirad.config import load_config
from simirad.embed import get_encoder
from simirad.index import SimiIndex
from PIL import Image

cfg = load_config()
index = SimiIndex.load("indexes/biomedclip_flat")
encoder = get_encoder("biomedclip", cfg)
query = encoder.encode([Image.open("my_query.png")])[0]
print(index.search(query, k=5, datasets=["chestmnist"])[["rank", "score", "label", "item_id"]])
```

### Plug in a local archive (PNG/JPG/DICOM)

Add an entry under `datasets:` in `config.yaml`:

```yaml
  - name: local_archive
    type: folder
    root: D:/path/to/archive        # root/<label>/<files>, or give a CSV:
    labels_csv: null                # columns: path,label[,report][,split]   (split: archive|query|train|test)
    query_fraction: 0.1             # used when there is no split column (stable hash of the path)
    max_archive: null
    max_queries: null
```

Then run `simirad-prepare --only local_archive`, `simirad-embed --only local_archive` and `simirad-index`.
Reports from the CSV are stored in the metadata table and shown in the app.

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

**One combined index** (all 31,715 archive exams, as the app uses it, 2,624 queries):

| Model | P@10 (dataset and label match) | same-archive@10 | Flat ms/query | HNSW ms/query | HNSW recall@10 |
|---|---|---|---|---|---|
| ResNet50 | 0.581 | 0.988 | 24.4 | 1.07 | 0.999 |
| **BiomedCLIP** | **0.607** | **0.990** | **6.0** | **0.44** | 0.999 |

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
private and nested tags are gone; the written file no longer contains the name or MRN), and the folder loader.

## Project layout

```
config.yaml              seed, cache dirs, datasets, models, index, eval, app
src/simirad/
  config.py              config loading, cache/temp routing, seeding, device selection
  data.py                MedMNIST / folder / prepared-store datasets (one interface)
  dicom_io.py            DICOM reading + anonymization
  prepare.py             step 1: build memory-mapped image stores + metadata
  embed.py               encoders (BiomedCLIP, ResNet50, toy) + step 2: cached embeddings
  index.py               SimiIndex (FAISS flat/HNSW + metadata, save/load, filters) + step 3
  evaluate.py            P@k, mAP, chance level, combined-index benchmark, figure
  app.py                 Gradio UI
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
* **No report text** in MedMNIST. The report column is wired through and shown when a folder archive's CSV has one.
* **HNSW is approximate.** It can miss true neighbours, and it can return fewer than *k* results under a very
  restrictive filter.
* **Licences.** MedMNIST is CC BY 4.0, but DermaMNIST derives from HAM10000 (CC BY-NC 4.0, non-commercial).
  The only dataset images in this repo are the thumbnails in `results/qualitative.png` and
  `results/app_screenshot.jpg` (MedMNIST v2,
  Yang et al. 2023: ChestMNIST from NIH ChestX-ray14, PneumoniaMNIST from Kermany et al. 2018,
  DermaMNIST from HAM10000). The datasets themselves are downloaded by `simirad-prepare`.

## Disclaimer

SimiRad is a **research prototype** for exploring image retrieval. It is **not a medical device**. It is not
validated for clinical use and must not be used to diagnose, treat or triage patients. Retrieved exams and
their labels are shown as context for a qualified reader, who stays responsible for every interpretation.
Using SimiRad on real patient archives requires approval from an **ethics committee / IRB**, a lawful basis
under the applicable data-protection law, and **anonymization** of all images and metadata before indexing.

## Acknowledgements

* MedMNIST v2: Yang et al., *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 2023.
* BiomedCLIP: Zhang et al., *BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs*, 2023.
* FAISS: Douze et al., *The Faiss library*, 2024.
