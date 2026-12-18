"""Text tower variants (ONNX fp32 / fp16 storage / weight-only int8) vs the Python app's PyTorch text encoder on a
larger query set than compare_variants: every finding prompt, ten free-text queries and up to 300 sentences from
the IU X-Ray VALIDATION reports. Retrieval agreement is measured on the public archive (top-1, top-10 overlap).

    python scripts/web_text_variants.py        -> results/web_text_variants.md
"""

import re
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F

from simirad.config import load_config
from simirad.data import StoreDataset
from simirad.evaluate import to_markdown
from simirad.index import SimiIndex
from simirad.vocab import VOCAB
from simirad.web import session

cfg = load_config()
models = Path(cfg["web"]["build_dir"]) / "models"
index = SimiIndex.load(Path(cfg["web"]["bundle_dir"]) / "index")
archive = index.index.reconstruct_n(0, len(index))

texts = [f"a chest X-ray showing {f}" for f in VOCAB] + [
    "pleural effusion", "cardiomegaly with pulmonary edema", "right upper lobe consolidation",
    "small left apical pneumothorax", "normal chest radiograph", "pediatric pneumonia", "miliary tuberculosis",
    "post-operative changes with sternotomy wires", "hyperinflated lungs, emphysema", "calcified granuloma"]
val = StoreDataset(cfg.path("store_dir"), "iu_xray", "val").meta
sentences = []
for col in ("findings", "impression"):
    for t in val[col].dropna().astype(str):
        sentences += [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if 3 <= len(s.split()) <= 25]
sentences = list(dict.fromkeys(s for s in sentences if "XXXX" not in s))
rng = np.random.default_rng(cfg.seed)
texts += [sentences[i] for i in sorted(rng.choice(len(sentences), min(300, len(sentences)), replace=False))]

name = cfg["embedding"]["models"]["biomedclip"]["name"]
model, _ = open_clip.create_model_from_pretrained(name)
model.eval()
tok = open_clip.get_tokenizer(name)
with torch.no_grad():
    ref = np.concatenate([F.normalize(model.encode_text(tok(texts[s:s + 32])), dim=-1).numpy()
                          for s in range(0, len(texts), 32)])
ref_rank = np.argsort(-(archive @ ref.T), axis=0)[:10].T

rows = []
for v in ("fp32", "f16", "w8"):
    sess = session(models / f"text_{v}.onnx")
    t = np.concatenate([sess.run(None, {"input_ids": tok([x]).numpy()})[0] for x in texts])
    rank = np.argsort(-(archive @ t.T), axis=0)[:10].T
    cos = (t * ref).sum(1)
    rows.append({"model": f"text {v}", "queries": len(texts), "cosine mean": f"{cos.mean():.5f}",
                 "cosine min": f"{cos.min():.5f}", "same top-1": f"{np.mean(rank[:, 0] == ref_rank[:, 0]):.3f}",
                 "top-10 overlap": f"{np.mean([len(set(a) & set(b)) / 10 for a, b in zip(rank, ref_rank)]):.3f}",
                 "MB": f"{(models / f'text_{v}.onnx').stat().st_size / 1e6:.0f}"})
    print(rows[-1], flush=True)

md = ("## Text model variants vs PyTorch\n\n"
      f"{len(texts)} queries: {len(VOCAB)} finding prompts, 10 free-text queries and {len(texts) - len(VOCAB) - 10} "
      "sentences from IU X-Ray validation reports. Top-1 and top-10: text-to-image search in the public archive "
      f"({len(archive):,} images) with the ONNX query vs the PyTorch query.\n\n" + to_markdown(pd.DataFrame(rows)) + "\n")
(cfg.path("results_dir") / "web_text_variants.md").write_text(md, encoding="utf-8")
print(md)
