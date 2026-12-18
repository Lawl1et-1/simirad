"""Image encoders and the embedding step.

`BiomedCLIPEncoder` uses only the image tower of BiomedCLIP; `ResNet50Encoder` is the ImageNet
baseline. Both return float32 L2-normalized vectors, so inner product == cosine similarity.

Usage:  simirad-embed [--model biomedclip|resnet50|all] [--force]
Writes data/embeddings/<model>/<name>_<role>.npy for every prepared store.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from .config import ROLES, Config, dataset_entries, load_config, resolve_device, set_seed
from .data import ImageDataset, StoreDataset, store_paths


def _to_rgb(img: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    return img.convert("RGB")


class Encoder:
    """Base encoder: subclasses set `self.model`, `self.preprocess`, `self.dim`, implement `_forward`."""

    name = "encoder"
    dim = 0

    def __init__(self, device: str = "cpu", fp16: bool = True):
        self.device = device
        self.use_amp = fp16 and device == "cuda"

    def _forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    @torch.inference_mode()
    def encode(self, images: Sequence[Image.Image | np.ndarray], batch_size: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess(_to_rgb(im)) for im in images[s:s + batch_size]])
            out.append(self._encode_tensor(batch))
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(out)

    @torch.inference_mode()
    def _encode_tensor(self, batch: torch.Tensor) -> np.ndarray:
        batch = batch.to(self.device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_amp):
            feats = self._forward(batch)
        feats = F.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    def encode_dataset(self, ds: ImageDataset, batch_size: int = 64, desc: str = "") -> np.ndarray:
        """Embed a whole dataset, preprocessing in a background DataLoader."""
        loader = torch.utils.data.DataLoader(
            _PreprocessView(ds, self.preprocess), batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=self.device == "cuda")
        chunks = [self._encode_tensor(b) for b in tqdm(loader, desc=desc or self.name)]
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), np.float32)


class _PreprocessView(torch.utils.data.Dataset):
    def __init__(self, ds: ImageDataset, preprocess):
        self.ds, self.preprocess = ds, preprocess

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.preprocess(_to_rgb(self.ds.get_array(i)))


class BiomedCLIPEncoder(Encoder):
    name = "biomedclip"

    def __init__(self, model_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                 device: str = "cpu", fp16: bool = True):
        super().__init__(device, fp16)
        import open_clip

        model, preprocess = open_clip.create_model_from_pretrained(model_name)
        self.visual = model.visual.eval().to(device)  # image encoder only; text tower is dropped
        del model
        self.preprocess = preprocess
        with torch.inference_mode():
            self.dim = int(self.visual(torch.zeros(1, 3, 224, 224, device=device)).shape[-1])

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.visual(x)


class ResNet50Encoder(Encoder):
    """ImageNet-pretrained ResNet50, global-average-pooled 2048-d features (baseline)."""

    name = "resnet50"

    def __init__(self, device: str = "cpu", fp16: bool = True):
        super().__init__(device, fp16)
        from torchvision import transforms as T
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        net = resnet50(weights=weights)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(device)
        self.preprocess = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
            T.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ])
        self.dim = 2048

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


RAD_DINO_SIZE, RAD_DINO_MEAN, RAD_DINO_STD = 518, 0.5307, 0.2583   # microsoft/rad-dino preprocessor_config.json


def rad_dino_tensor(img: Image.Image) -> torch.Tensor:
    """RAD-DINO input: letterboxed to 518 px (the model's input size; its own processor centre-crops, which would cut
    anatomy off non-square films) and normalized with the model's mean and std."""
    from .data import letterbox

    x = torch.from_numpy(np.asarray(letterbox(img.convert("RGB"), RAD_DINO_SIZE), dtype=np.float32) / 255.0)
    return ((x - RAD_DINO_MEAN) / RAD_DINO_STD).permute(2, 0, 1).contiguous()


def xrv_tensor(img: Image.Image) -> torch.Tensor:
    """torchxrayvision input: one channel, 224 px (the letterboxed square, as for BiomedCLIP), scaled to [-1024, 1024]."""
    from .data import letterbox

    g = np.asarray(letterbox(img.convert("RGB"), 224).convert("L"), dtype=np.float32)
    return torch.from_numpy((g / 255.0 * 2.0 - 1.0) * 1024.0)[None]


class _OriginalFiles(torch.utils.data.Dataset):
    """The original image files of a prepared store (full resolution), for encoders that work above 224 px.
    Falls back to the store's 224 px square when an original is missing."""

    def __init__(self, ds: StoreDataset, transform):
        self.ds, self.transform = ds, transform
        self.paths = [str(p) if isinstance(p, str) else "" for p in ds.meta.get("image_path", [""] * len(ds))]

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> torch.Tensor:
        from .data import load_image_file

        p = self.paths[i]
        img = load_image_file(p)[0] if p and Path(p).exists() else Image.fromarray(self.ds.get_array(i))
        return self.transform(img)


class RadDinoEncoder(Encoder):
    """RAD-DINO (microsoft/rad-dino, MIT licence): a DINOv2 ViT-B/14 trained self-supervised on 882,775 chest X-rays
    (MIMIC-CXR, CheXpert, NIH ChestX-ray14, PadChest, BRAX). Embedding: the CLS token after the final LayerNorm
    (768-d) of the original image letterboxed to 518 px."""

    name = "raddino"

    def __init__(self, repo: str = "microsoft/rad-dino", device: str = "cpu", fp16: bool = False):
        super().__init__(device, fp16)
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(repo).eval().to(device)
        self.dim = int(self.model.config.hidden_size)
        self.preprocess = rad_dino_tensor

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).pooler_output

    def encode_dataset(self, ds: ImageDataset, batch_size: int = 16, desc: str = "") -> np.ndarray:
        src = _OriginalFiles(ds, rad_dino_tensor) if isinstance(ds, StoreDataset) else _PreprocessView(ds, self.preprocess)
        loader = torch.utils.data.DataLoader(src, batch_size=min(batch_size, 16), shuffle=False, num_workers=4,
                                             pin_memory=self.device == "cuda", persistent_workers=False)
        chunks = [self._encode_tensor(b) for b in tqdm(loader, desc=desc or self.name)]
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), np.float32)


class XRVEncoder(Encoder):
    """torchxrayvision DenseNet121 (Apache-2.0) trained with labels on one dataset only (CheXpert by default, which
    shares no image with SimiRad's sources): the pooled 1024-d features of the 224 px letterboxed square."""

    name = "xrv"

    def __init__(self, weights: str = "densenet121-res224-chex", cache_dir: str | None = None, device: str = "cpu",
                 fp16: bool = False):
        super().__init__(device, fp16)
        import torchxrayvision as xrv

        self.net = xrv.models.DenseNet(weights=weights, cache_dir=cache_dir).eval().to(device)
        self.dim = 1024
        self.preprocess = xrv_tensor

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.features2(x)


class ToyEncoder(Encoder):
    """Tiny deterministic encoder (downsampled pixels). Used by tests; no downloads."""

    name = "toy"

    def __init__(self, size: int = 8, device: str = "cpu"):
        super().__init__(device, fp16=False)
        from torchvision import transforms as T

        self.preprocess = T.Compose([T.Resize((size, size)), T.Grayscale(), T.ToTensor()])
        self.dim = size * size

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1) - x.flatten(1).mean(dim=1, keepdim=True)


def get_encoder(model_key: str, cfg: Config, device: str | None = None) -> Encoder:
    emb = cfg["embedding"]
    device = device or resolve_device(emb.get("device", "auto"))
    spec = emb["models"][model_key]
    if spec["kind"] == "open_clip":
        return BiomedCLIPEncoder(spec["name"], device=device, fp16=emb.get("fp16", False))
    if spec["kind"] == "torchvision_resnet50":
        return ResNet50Encoder(device=device, fp16=emb.get("fp16", False))
    if spec["kind"] == "rad_dino":
        return RadDinoEncoder(spec.get("name", "microsoft/rad-dino"), device=device)
    if spec["kind"] == "xrv":
        cache = spec.get("cache_dir")
        return XRVEncoder(spec.get("weights", "densenet121-res224-chex"),
                          str(cfg.root / cache) if cache and not Path(cache).is_absolute() else cache, device=device)
    if spec["kind"] == "open_clip_ft":  # BiomedCLIP + weights from simirad-finetune
        weights = finetuned_weights(cfg, model_key)
        if not weights.exists():
            raise SystemExit(f"{weights} not found: run simirad-finetune first")
        enc = BiomedCLIPEncoder(spec["name"], device=device, fp16=emb.get("fp16", False))
        enc.visual.load_state_dict(torch.load(weights, map_location=device))
        enc.visual.eval()
        enc.name = model_key
        return enc
    raise ValueError(f"Unknown encoder kind {spec['kind']}")


def finetuned_weights(cfg: Config, model_key: str) -> Path:
    p = Path(cfg["embedding"]["models"][model_key]["weights"])
    return p if p.is_absolute() else cfg.root / p


def embedding_path(cfg: Config, model_key: str, name: str, role: str) -> Path:
    d = cfg.path("embedding_dir") / model_key
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}_{role}.npy"


def load_embeddings(cfg: Config, model_key: str, name: str, role: str) -> np.ndarray:
    return np.load(embedding_path(cfg, model_key, name, role))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="all", help="model key from config (or 'all')")
    ap.add_argument("--only", nargs="*", help="dataset names to embed (default: all)")
    ap.add_argument("--force", action="store_true", help="recompute cached embeddings")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    store_dir = cfg.path("store_dir")
    models = cfg["embedding"]["models"]
    keys = [k for k, s in models.items() if not s.get("optional")] if args.model == "all" else [args.model]
    for key in keys:
        spec = cfg["embedding"]["models"][key]
        if spec["kind"] == "open_clip_ft" and not finetuned_weights(cfg, key).exists():
            print(f"[embed] {key}: skipped (no fine-tuned weights yet; run simirad-finetune)")
            continue
        encoder = None
        for ds_cfg in dataset_entries(cfg, args.only):  # disabled datasets only when named with --only
            for role in ROLES:
                out = embedding_path(cfg, key, ds_cfg["name"], role)
                if not store_paths(store_dir, ds_cfg["name"], role)[0].exists():
                    continue  # e.g. no val split for this source
                ds = StoreDataset(store_dir, ds_cfg["name"], role)
                if out.exists() and not args.force and len(np.load(out, mmap_mode="r")) == len(ds):
                    print(f"[embed] {key} {ds_cfg['name']}/{role}: cached")
                    continue
                if encoder is None:
                    encoder = get_encoder(key, cfg)
                    print(f"[embed] {key}: dim={encoder.dim} device={encoder.device} amp={encoder.use_amp}")
                emb = encoder.encode_dataset(ds, cfg["embedding"]["batch_size"], desc=f"{key} {ds_cfg['name']}/{role}")
                np.save(out, emb)
                out.with_suffix(".json").write_text(json.dumps(
                    {"model": key, "n": len(emb), "dim": int(emb.shape[1])}), encoding="utf-8")
                norms = np.linalg.norm(emb, axis=1)
                print(f"[embed] {key} {ds_cfg['name']}/{role}: {emb.shape}, norm range "
                      f"[{norms.min():.4f}, {norms.max():.4f}]")
        if encoder is not None:
            del encoder
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
