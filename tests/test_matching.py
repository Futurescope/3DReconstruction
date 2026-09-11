import os

import numpy as np
import pytest

from reconstruction.matching import Matcher, initialize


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
