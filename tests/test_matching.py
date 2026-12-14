import os

import numpy as np
import pytest

from reconstruction.matching import DescriptorCache, Matcher, initialize


@pytest.fixture(scope="module", autouse=True)
def runtime(tmp_path_factory):
    backend = os.environ.get("RECON_TEST_BACKEND", "cpu")
    initialize(backend, cache_dir=tmp_path_factory.mktemp("taichi"))


def reference(a, b, ratio=0.8, max_distance=0.7):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    distance = np.sum((a[:, None] - b[None, :]) ** 2, axis=-1)
    nearest_b = np.argmin(distance, axis=1)
    nearest_a = np.argmin(distance, axis=0)
    row = np.sort(distance, axis=1)[:, :2]
    column = np.sort(distance, axis=0)[:2, :]
    matches = []
    for i, j in enumerate(nearest_b):
        if (
            nearest_a[j] == i
            and row[i, 0] < ratio**2 * row[i, 1]
            and column[0, j] < ratio**2 * column[1, j]
            and row[i, 0] <= max_distance**2
            and np.linalg.norm(a[i]) > 0
            and np.linalg.norm(b[j]) > 0
        ):
            matches.append((i, j))
    return np.array(matches, dtype=np.uint32).reshape(-1, 2)


@pytest.mark.parametrize("tile", [16, 32, 64])
def test_matches_equal_independent_float64_reference(tile):
    rng = np.random.default_rng(99)
    a = rng.integers(0, 255, size=(103, 128)).astype(np.float32)
    b = rng.integers(0, 255, size=(77, 128)).astype(np.float32)
    b[7:60] = a[rng.permutation(len(a))[:53]] + rng.normal(0, 2, (53, 128))
    np.testing.assert_array_equal(Matcher(tile).match(a, b), reference(a, b))


def test_duplicate_descriptors_are_ambiguous():
    rng = np.random.default_rng(25)
    a = rng.random((25, 128), dtype=np.float32)
    b = np.repeat(a, 2, axis=0)
    assert len(Matcher(16).match(a, b)) == 0
    assert len(Matcher(16).match(b, a)) == 0


def test_zero_and_single_descriptors():
    zero = np.zeros((3, 128), dtype=np.float32)
    assert len(Matcher(16).match(zero, zero)) == 0
    assert len(Matcher(16).match(zero[:1], zero)) == 0
    assert Matcher(16).match(zero[:0], zero).shape == (0, 2)


def test_invalid_descriptors():
    matcher = Matcher(16)
    with pytest.raises(ValueError, match="128"):
        matcher.match(np.ones((2, 64)), np.ones((2, 128)))
    with pytest.raises(ValueError, match="finite"):
        matcher.match(np.full((2, 128), np.nan), np.ones((2, 128)))


def test_cached_pairs_match_reference_after_buffer_reuse():
    rng = np.random.default_rng(72)
    base = rng.integers(0, 255, (151, 128)).astype(np.float32)
    arrays = [base[:103], base[:77][::-1].copy(), base, base[:7].copy()]
    reads = []

    def load(image_id):
        reads.append(image_id)
        return arrays[image_id]

    cache = DescriptorCache(load, 1024**2)
    matcher = Matcher(32)
    for first, second in [(0, 1), (0, 2), (3, 1), (0, 1), (1, 0)]:
        np.testing.assert_array_equal(
            matcher.match(cache.get(first), cache.get(second)),
            reference(arrays[first], arrays[second]),
        )
    assert reads == [0, 1, 2, 3]
    device = cache.get(0).device
    matcher.match(cache.get(0), cache.get(1))
    assert cache.get(0).device is device
    assert cache.statistics()["resident_bytes"] <= 1024**2


def test_descriptor_cache_evicts_old_entries_and_supports_zero_budget():
    reads = []
    descriptors = np.ones((20, 128), dtype=np.float32)

    def load(image_id):
        reads.append(image_id)
        return descriptors

    cache = DescriptorCache(load, 50000)
    for image_id in [1, 2, 1, 3, 2]:
        cache.get(image_id)
        assert cache.resident_bytes <= 50000
    assert reads == [1, 2, 3, 2]
    reads.clear()
    cache = DescriptorCache(load, 0)
    cache.get(1)
    cache.get(1)
    assert reads == [1, 1]
    assert cache.resident_bytes == 0


@pytest.mark.parametrize("tile", [17, 256])
def test_uneven_large_strips_keep_global_second_neighbors(tile):
    rng = np.random.default_rng(12)
    left = rng.integers(0, 180, (521, 128), dtype=np.uint8)
    right = rng.integers(0, 180, (279, 128), dtype=np.uint8)
    right[:80] = left[:80]
    right[-1] = right[7]
    left[-1] = left[8]
    left[51] = 0
    right[53] = 0
    matcher = Matcher(tile)
    for a, b in [(left, right), (right, left), (left[:19], right[:21])]:
        np.testing.assert_array_equal(matcher.match(a, b), reference(a, b))
