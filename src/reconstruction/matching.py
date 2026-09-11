"""Exact, bounded-memory descriptor search on Taichi CUDA/Vulkan/CPU backends.

The same kernels execute for each backend. COLMAP provides feature extraction,
robust two-view geometry and bundle adjustment.
"""

import os
from pathlib import Path

import numpy as np
import taichi as ti


def initialize(backend: str, gpu_index: int = 0, cache_dir: Path | None = None) -> str:
    if backend not in {"cuda", "vulkan", "cpu"}:
        raise ValueError("Select an explicit backend before initializing Taichi")
    if backend == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if backend == "vulkan":
        os.environ["TI_VISIBLE_DEVICE"] = str(gpu_index)
    options = {}
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        options["offline_cache_file_path"] = str(cache_dir.resolve())
    architecture = {"cuda": ti.cuda, "vulkan": ti.vulkan, "cpu": ti.cpu}[backend]
    ti.init(
        arch=architecture,
        enable_fallback=False,
        default_fp=ti.f32,
        fast_math=False,
        offline_cache=cache_dir is not None,
        log_level=ti.WARN,
        **options,
    )
    if ti.lang.impl.current_cfg().arch != architecture:
        raise RuntimeError(f"Requested {backend}, but a different backend was initialized")
    return backend


@ti.kernel
def _distances(
    a: ti.types.ndarray(dtype=ti.f32, ndim=2),
    b: ti.types.ndarray(dtype=ti.f32, ndim=2),
    distances: ti.types.ndarray(dtype=ti.f32, ndim=2),
    a_start: ti.i32,
    b_start: ti.i32,
    rows: ti.i32,
    cols: ti.i32,
):
    for i, j in ti.ndrange(rows, cols):
        distance = 0.0
        for k in range(a.shape[1]):
            difference = a[a_start + i, k] - b[b_start + j, k]
            distance += difference * difference
        distances[i, j] = distance


@ti.kernel
def _reduce_rows(
    distances: ti.types.ndarray(dtype=ti.f32, ndim=2),
    best: ti.types.ndarray(dtype=ti.f32, ndim=2),
    indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
    a_start: ti.i32,
    b_start: ti.i32,
    rows: ti.i32,
    cols: ti.i32,
):
    for i in range(rows):
        first, second = best[a_start + i, 0], best[a_start + i, 1]
        index = indices[a_start + i]
        for j in range(cols):
            distance = distances[i, j]
            if distance < first:
                second = first
                first = distance
                index = b_start + j
            elif distance < second:
                second = distance
        best[a_start + i, 0], best[a_start + i, 1] = first, second
        indices[a_start + i] = index


@ti.kernel
def _reduce_columns(
    distances: ti.types.ndarray(dtype=ti.f32, ndim=2),
    best: ti.types.ndarray(dtype=ti.f32, ndim=2),
    indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
    a_start: ti.i32,
    b_start: ti.i32,
    rows: ti.i32,
    cols: ti.i32,
):
    for j in range(cols):
        first, second = best[b_start + j, 0], best[b_start + j, 1]
        index = indices[b_start + j]
        for i in range(rows):
            distance = distances[i, j]
            if distance < first:
                second = first
                first = distance
                index = a_start + i
            elif distance < second:
                second = distance
        best[b_start + j, 0], best[b_start + j, 1] = first, second
        indices[b_start + j] = index


def normalized(descriptors):
    array = np.asarray(descriptors, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 128:
        raise ValueError("Expected an N x 128 SIFT descriptor array")
    if not np.isfinite(array).all():
        raise ValueError("Descriptors must contain finite values")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return np.ascontiguousarray(array / np.maximum(norms, 1e-12))


class Matcher:
    def __init__(self, tile_size=256, ratio=0.8, max_distance=0.7):
        if not 16 <= tile_size <= 1024:
            raise ValueError("tile_size must be in [16, 1024]")
        if not 0 < ratio < 1 or not 0 < max_distance <= 2:
            raise ValueError("Invalid matching thresholds")
        self.tile_size = tile_size
        self.ratio = ratio
        self.max_distance = max_distance
        self.distances = ti.ndarray(ti.f32, shape=(tile_size, tile_size))

    def match(self, descriptors_a, descriptors_b):
        a, b = normalized(descriptors_a), normalized(descriptors_b)
        if len(a) < 2 or len(b) < 2:
            return np.empty((0, 2), dtype=np.uint32)
        device_a = ti.ndarray(ti.f32, shape=a.shape)
        device_b = ti.ndarray(ti.f32, shape=b.shape)
        device_a.from_numpy(a)
        device_b.from_numpy(b)
        best_a = ti.ndarray(ti.f32, shape=(len(a), 2))
        best_b = ti.ndarray(ti.f32, shape=(len(b), 2))
        index_a = ti.ndarray(ti.i32, shape=len(a))
        index_b = ti.ndarray(ti.i32, shape=len(b))
        best_a.fill(1e10)
        best_b.fill(1e10)
        index_a.fill(-1)
        index_b.fill(-1)
        for ai in range(0, len(a), self.tile_size):
            for bi in range(0, len(b), self.tile_size):
                rows = min(self.tile_size, len(a) - ai)
                cols = min(self.tile_size, len(b) - bi)
                _distances(device_a, device_b, self.distances, ai, bi, rows, cols)
                _reduce_rows(self.distances, best_a, index_a, ai, bi, rows, cols)
                _reduce_columns(self.distances, best_b, index_b, ai, bi, rows, cols)
        ti.sync()
        da, db = best_a.to_numpy(), best_b.to_numpy()
        ia, ib = index_a.to_numpy(), index_b.to_numpy()
        ids = np.arange(len(a))
        # Symmetric ratio tests and mutual nearest neighbors reject ambiguous matches.
        valid = (
            (ib[ia] == ids)
            & (da[:, 0] < self.ratio**2 * da[:, 1])
            & (db[ia, 0] < self.ratio**2 * db[ia, 1])
            & (da[:, 0] <= self.max_distance**2)
            & (np.linalg.norm(a, axis=1) > 0)
            & (np.linalg.norm(b[ia], axis=1) > 0)
        )
        return np.column_stack((ids[valid], ia[valid])).astype(np.uint32)


def smoke_test(backend, gpu_index=0, cache_dir=None):
    initialize(backend, gpu_index, cache_dir)
    rng = np.random.default_rng(24)
    a = rng.random((73, 128), dtype=np.float32)
    permutation = rng.permutation(len(a))
    b = a[permutation].copy()
    matches = Matcher(tile_size=32).match(a, b)
    expected = np.column_stack((np.arange(len(a)), np.argsort(permutation)))
    np.testing.assert_array_equal(matches, expected)
    return {"backend": backend, "kernel_verified": True, "matches": len(matches)}
