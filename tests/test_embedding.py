import numpy as np
import pytest

from simirad.embed import ToyEncoder


def test_toy_encoder_shape_and_normalization(toy_encoder):
    imgs = [(np.random.default_rng(i).random((40, 30)) * 255).astype(np.uint8) for i in range(5)]
    z = toy_encoder.encode(imgs, batch_size=2)
    assert z.shape == (5, toy_encoder.dim)
    assert z.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)


def test_encoder_accepts_rgb_gray_and_pil(toy_encoder):
    from PIL import Image

    gray = np.full((20, 20), 128, np.uint8)
    gray[:, :10] = 10
    rgb = np.stack([gray] * 3, axis=-1)
    z = toy_encoder.encode([gray, rgb, Image.fromarray(gray)])
    np.testing.assert_allclose(z[0], z[1], atol=1e-5)
    np.testing.assert_allclose(z[0], z[2], atol=1e-5)


def test_empty_batch(toy_encoder):
    assert toy_encoder.encode([]).shape == (0, toy_encoder.dim)


def _hf_cached(repo: str, filename: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(repo, filename), str)
    except Exception:
        return False


@pytest.mark.skipif(not _hf_cached("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                                   "open_clip_pytorch_model.bin"),
                    reason="BiomedCLIP weights not in the local Hugging Face cache")
def test_biomedclip_shape_and_normalization():
    from simirad.embed import BiomedCLIPEncoder

    enc = BiomedCLIPEncoder(device="cpu")
    imgs = [(np.random.default_rng(i).random((224, 224)) * 255).astype(np.uint8) for i in range(3)]
    z = enc.encode(imgs)
    assert z.shape == (3, 512)
    assert z.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-4)
    # deterministic: same image -> same vector
    np.testing.assert_allclose(enc.encode(imgs[:1])[0], z[0], atol=1e-5)
