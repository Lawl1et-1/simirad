"""Fine-tune BiomedCLIP's image encoder for retrieval on ONE source (default: the NIH ChestX-ray14 archive split).

Trained: the last 2 transformer blocks, the final layer norm and the projection head (14.6M of 86M parameters;
the frozen early blocks build no autograd graph, so this fits a 6 GB GPU in fp32). Loss: supervised contrastive
with multi-label positives: two images are positives when they share a common-vocabulary finding
("no finding" included). Mild augmentation (crop, +-7 degree rotation, brightness/contrast). Early stopping on the
source's VALIDATION split (mAP against its archive, overlap relevance). Test queries are never used.

Usage:  simirad-finetune [--source nih_cxr14] [--epochs 6] [--batch-size 48]
Writes data/models/biomedclip_ft_<source>.pt (trainable weights only) and a .json training log.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import load_config, resolve_device, set_seed
from .crosseval import multi_hot_vocab, pair_metrics
from .data import StoreDataset
from .embed import BiomedCLIPEncoder

N_TRAINABLE_BLOCKS = 2


def trainable_parameters(visual: torch.nn.Module, n_blocks: int = N_TRAINABLE_BLOCKS) -> list[torch.nn.Parameter]:
    for p in visual.parameters():
        p.requires_grad = False
    mods = list(visual.trunk.blocks[-n_blocks:]) + [visual.trunk.norm, visual.head]
    params = [p for m in mods for p in m.parameters()]
    for p in params:
        p.requires_grad = True
    return params


def supcon_multilabel(z: torch.Tensor, y: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020) with positives = pairs sharing at least one label."""
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = ((y @ y.T) > 0) & ~eye
    sim = (z @ z.T / tau).masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has = pos.any(dim=1)
    if not has.any():
        return z.sum() * 0.0
    return (-(log_prob * pos).sum(dim=1)[has] / pos.sum(dim=1)[has]).mean()


class _Train(torch.utils.data.Dataset):
    def __init__(self, store: StoreDataset, labels: np.ndarray, transform):
        self.store, self.labels, self.transform = store, labels, transform

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, i: int):
        img = Image.fromarray(self.store.get_array(i)).convert("RGB")
        return self.transform(img), torch.from_numpy(self.labels[i])


def train_transform(preprocess):
    from torchvision import transforms as T

    norm = next(t for t in preprocess.transforms if isinstance(t, T.Normalize))
    return T.Compose([T.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True),
                      T.RandomRotation(7), T.ColorJitter(brightness=0.15, contrast=0.15), T.ToTensor(), norm])


@torch.no_grad()
def _embed(enc: BiomedCLIPEncoder, store: StoreDataset, bs: int) -> np.ndarray:
    enc.visual.eval()
    return enc.encode_dataset(store, bs, desc="val")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default="nih_cxr14")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--loss", choices=["supcon", "bce"], default="supcon",
                    help="supcon: multi-label supervised contrastive; bce: multi-label classification of the findings "
                         "(class-weighted) through a linear layer on the embedding, discarded after training")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = resolve_device(cfg["embedding"].get("device", "auto"))
    store_dir = cfg.path("store_dir")
    spec = cfg["embedding"]["models"]["biomedclip"]
    enc = BiomedCLIPEncoder(spec["name"], device=device, fp16=False)
    params = trainable_parameters(enc.visual)
    tr_store, va_store = StoreDataset(store_dir, args.source, "archive"), StoreDataset(store_dir, args.source, "val")
    y_tr = multi_hot_vocab(tr_store.meta["finding_labels"])
    y_va = multi_hot_vocab(va_store.meta["finding_labels"])
    loader = torch.utils.data.DataLoader(_Train(tr_store, y_tr, train_transform(enc.preprocess)), batch_size=args.batch_size,
                                         shuffle=True, drop_last=True, num_workers=0,
                                         generator=torch.Generator().manual_seed(cfg.seed))
    clf = None
    if args.loss == "bce":
        clf = torch.nn.Linear(enc.dim, y_tr.shape[1]).to(device)
        pos = y_tr.sum(axis=0)
        pos_weight = torch.tensor(np.clip((len(y_tr) - pos) / np.maximum(pos, 1), 1.0, 20.0), dtype=torch.float32,
                                  device=device)
        params = params + list(clf.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    def val_map() -> float:
        a, v = _embed(enc, tr_store, 64), _embed(enc, va_store, 64)
        return float(pair_metrics(v, y_va, a, y_tr)["AP"].mean())

    log = {"source": args.source, "loss": args.loss, "lr": args.lr, "trainable_params": int(sum(p.numel() for p in params)), "train_images": len(tr_store),
           "val_images": len(va_store), "epochs": []}
    best = val_map()
    log["zero_shot_val_mAP"] = best
    print(f"[finetune] {args.source}: {len(tr_store)} train / {len(va_store)} val images; "
          f"{log['trainable_params']/1e6:.1f}M trainable params; zero-shot val mAP {best:.4f}")
    out_dir = Path(cfg.path("data_root")) if "data_root" in cfg["paths"] else store_dir.parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"biomedclip_ft_{args.source}{('_' + args.tag) if args.tag else ''}.pt"
    best_state = {k: v.detach().cpu().clone() for k, v in enc.visual.state_dict().items()}
    for ep in range(args.epochs):
        enc.visual.train()
        t0, losses = time.time(), []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            e = enc.visual(x)
            if clf is not None:
                loss = F.binary_cross_entropy_with_logits(clf(e), y, pos_weight=pos_weight)
            else:
                loss = supcon_multilabel(F.normalize(e, dim=-1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss))
        m = val_map()
        log["epochs"].append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_mAP": m, "seconds": time.time() - t0})
        print(f"[finetune] epoch {ep + 1}: loss {np.mean(losses):.4f}, val mAP {m:.4f} ({time.time() - t0:.0f}s)")
        if m > best:
            best = m
            best_state = {k: v.detach().cpu().clone() for k, v in enc.visual.state_dict().items()}
    log["best_val_mAP"] = best
    torch.save({k: v for k, v in best_state.items()}, out)
    out.with_suffix(".json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"[finetune] best val mAP {best:.4f} (zero-shot {log['zero_shot_val_mAP']:.4f}) -> {out}")


if __name__ == "__main__":
    main()
