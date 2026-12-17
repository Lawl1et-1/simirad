import numpy as np

from simirad.views import spherical_2means


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_two_view_clusters_and_orientation():
    rng = np.random.default_rng(0)
    frontal_c, lateral_c = _unit(rng.normal(size=32)), _unit(rng.normal(size=32))
    x = _unit(np.vstack([frontal_c + 0.15 * rng.normal(size=(300, 32)), lateral_c + 0.15 * rng.normal(size=(280, 32)),
                         rng.normal(size=(2, 32)) * 3]))                     # two far outliers
    ref = _unit(frontal_c + 0.05 * rng.normal(size=32))                     # e.g. mean of known-frontal images
    a = spherical_2means(x, ref)
    assert (a[:300] == 0).mean() > 0.99 and (a[300:580] == 1).mean() > 0.99   # outliers do not grab a cluster
