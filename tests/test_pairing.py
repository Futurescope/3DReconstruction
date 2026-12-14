from types import SimpleNamespace

import numpy as np

from reconstruction.pairing import candidate_pairs, connection_gaps, resolve_pairing


def photos(n):
    return [SimpleNamespace(name=f"image_{i:06d}.jpg", image_id=i + 1) for i in range(n)]


def test_auto_and_existing_pairing_modes():
    assert resolve_pairing("auto", 11, 15) == "exhaustive"
    assert resolve_pairing("auto", 313, 15) == "hybrid"
    images = photos(6)
    full = list(candidate_pairs(images, "exhaustive", 1))
    assert len(full) == len(set(full)) == 15
    assert list(candidate_pairs(images, "sequential", 1)) == [(i, i + 1) for i in range(5)]


def test_hybrid_finds_distant_views_and_wraps_each_ring():
    rng = np.random.default_rng(83)
    images = photos(64)
    descriptors = {im.image_id: rng.integers(0, 180, (51, 128), np.uint8) for im in images}
    descriptors[45] = descriptors[2][::-1]
    pairs = list(candidate_pairs(images, "hybrid", 2, descriptors.get, ring_size=16))
    assert pairs == sorted(set(pairs))
    assert all(0 <= a < b < len(images) for a, b in pairs)
    assert (1, 44) in pairs
    assert (0, 63) in pairs
    assert (0, 15) in pairs and (32, 47) in pairs
    assert (3, 19) in pairs and (3, 20) in pairs
    assert len(pairs) < 64 * 63 // 2


def test_verified_components_and_weak_views_get_additional_pairs():
    images = photos(7)
    edges = [(1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 6), (6, 7)]
    gaps = connection_gaps(images, edges)
    pairs = set(candidate_pairs(images, "sequential", 1, gaps=gaps))
    assert (0, 4) in pairs and (3, 6) in pairs
    assert (0, 2) not in pairs
    assert connection_gaps(images, edges + [(1, 7)]) is None
