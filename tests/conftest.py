import numpy as np
import pandas as pd
import pytest

import simirad  # noqa: F401  (routes temp/cache dirs per config.yaml before pytest makes tmp dirs)
from simirad.embed import ToyEncoder


def make_toy_images(n_per_class: int = 6, size: int = 32, seed: int = 0):
    """Three visually distinct classes: vertical stripes, horizontal stripes, a bright centre blob."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    protos = {
        "vertical": (np.sin(xx / 2.0) > 0).astype(np.float32),
        "horizontal": (np.sin(yy / 2.0) > 0).astype(np.float32),
        "blob": (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size / 4) ** 2).astype(np.float32),
    }
    images, labels = [], []
    for label, proto in protos.items():
        for _ in range(n_per_class):
            noisy = np.clip(proto + rng.normal(0, 0.15, proto.shape), 0, 1)
            images.append((noisy * 255).astype(np.uint8))
            labels.append(label)
    return images, labels


@pytest.fixture(scope="session")
def toy_encoder():
    return ToyEncoder(size=16)


@pytest.fixture(scope="session")
def toy_archive(toy_encoder):
    images, labels = make_toy_images(n_per_class=6, seed=0)
    emb = toy_encoder.encode(images)
    meta = pd.DataFrame({
        "item_id": [f"toy/archive/{i}" for i in range(len(images))],
        "dataset": ["toy"] * len(images),
        "label": labels,
        "report": [""] * len(images),
        "source": [f"synthetic[{i}]" for i in range(len(images))],
    })
    return images, emb, meta
