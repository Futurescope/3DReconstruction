"""Exact, bounded-memory descriptor search on Taichi CUDA/Vulkan/CPU backends.

The same kernels execute for each backend. COLMAP provides feature extraction,
robust two-view geometry and bundle adjustment.
"""

import os
from collections import OrderedDict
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
def _match_strip(
    a: ti.types.ndarray(dtype=ti.f32, ndim=2),
    b: ti.types.ndarray(dtype=ti.f32, ndim=2),
    distances: ti.types.ndarray(dtype=ti.f32, ndim=2),
    row_best: ti.types.ndarray(dtype=ti.f32, ndim=2),
    row_indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
    col_best: ti.types.ndarray(dtype=ti.f32, ndim=2),
    col_indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
    a_start: ti.i32,
    b_start: ti.i32,
    rows: ti.i32,
    cols: ti.i32,
):
    # Reuse each descriptor component four times. Keep the original summation
    # order, including for near ties, instead of subtracting nearly equal dot products.
    for i, j in ti.ndrange((rows + 3) // 4, (cols + 3) // 4):
        sums = ti.Matrix.zero(ti.f32, 4, 4)
        for k in range(a.shape[0]):
            u = ti.Vector([a[k, a_start + 4 * i + r] for r in ti.static(range(4))])
            v = ti.Vector([b[k, b_start + 4 * j + c] for c in ti.static(range(4))])
            for r, c in ti.static(ti.ndrange(4, 4)):
                delta = u[r] - v[c]
                sums[r, c] += delta * delta
        for r, c in ti.static(ti.ndrange(4, 4)):
            distances[4 * i + r, 4 * j + c] = sums[r, c]

    # The reductions see only real descriptors, never the padding lanes.
    for i in range(rows):
        first, second = row_best[a_start + i, 0], row_best[a_start + i, 1]
        index = row_indices[a_start + i]
        for j in range(cols):
            distance = distances[i, j]
            if distance < first:
                second = first
                first = distance
                index = b_start + j
            elif distance < second:
                second = distance
        row_best[a_start + i, 0], row_best[a_start + i, 1] = first, second
        row_indices[a_start + i] = index

    for j in range(cols):
        first, second = col_best[b_start + j, 0], col_best[b_start + j, 1]
        index = col_indices[b_start + j]
        for i in range(rows):
            distance = distances[i, j]
            if distance < first:
                second = first
                first = distance
                index = a_start + i
            elif distance < second:
                second = distance
        col_best[b_start + j, 0], col_best[b_start + j, 1] = first, second
        col_indices[b_start + j] = index


def normalized(descriptors):
    array = np.asarray(descriptors, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 128:
        raise ValueError("Expected an N x 128 SIFT descriptor array")
    if not np.isfinite(array).all():
        raise ValueError("Descriptors must contain finite values")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return np.ascontiguousarray(array / np.maximum(norms, 1e-12))


class PreparedDescriptors:
    def __init__(self, descriptors):
        self.values = normalized(descriptors)
        self.nonzero = np.linalg.norm(self.values, axis=1) > 0
        self.pitch = (len(self.values) + 3) // 4 * 4
        self.nbytes = self.values.nbytes + self.pitch * 128 * 4 + self.nonzero.nbytes
        self.device = None

    def upload(self):
        if self.device is None:
            transposed = np.zeros((128, self.pitch), dtype=np.float32)
            transposed[:, : len(self.values)] = self.values.T
            self.device = ti.ndarray(ti.f32, shape=transposed.shape)
            self.device.from_numpy(transposed)
        return self.device


class DescriptorCache:
    """Bound retained host/device descriptor storage; active pairs also need working memory."""

    def __init__(self, loader, max_bytes):
        if max_bytes < 0:
            raise ValueError("Descriptor cache budget must be >= 0")
        self.loader = loader
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.resident_bytes = 0
        self.hits = self.misses = 0

    def get(self, image_id):
        if image_id in self.entries:
            self.entries.move_to_end(image_id)
            self.hits += 1
            return self.entries[image_id]
        self.misses += 1
        entry = PreparedDescriptors(self.loader(image_id))
        if entry.nbytes <= self.max_bytes and self.max_bytes > 0:
            while self.resident_bytes + entry.nbytes > self.max_bytes:
                _, oldest = self.entries.popitem(last=False)
                self.resident_bytes -= oldest.nbytes
            self.entries[image_id] = entry
            self.resident_bytes += entry.nbytes
        return entry

    def statistics(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "resident_bytes": self.resident_bytes,
            "budget_bytes": self.max_bytes,
        }


class Matcher:
    def __init__(self, tile_size=256, ratio=0.8, max_distance=0.7):
        if not 16 <= tile_size <= 1024:
            raise ValueError("tile_size must be in [16, 1024]")
        if not 0 < ratio < 1 or not 0 < max_distance <= 2:
            raise ValueError("Invalid matching thresholds")
        self.tile_size = (tile_size + 3) // 4 * 4
        self.strip_rows = min(4096, self.tile_size * 16)
        self.ratio = ratio
        self.max_distance = max_distance
        self.distances = ti.ndarray(ti.f32, shape=(self.strip_rows, self.tile_size))
        self.buffers = [None, None]

    def scratch(self, side, count):
        buffers = self.buffers[side]
        if buffers is None or buffers[0].shape[0] < count:
            buffers = (
                ti.ndarray(ti.f32, shape=(count, 2)),
                ti.ndarray(ti.i32, shape=count),
            )
            self.buffers[side] = buffers
        best, indices = buffers
        best.fill(1e10)
        indices.fill(-1)
        return buffers

    def match(self, descriptors_a, descriptors_b):
        a = (
            descriptors_a
            if isinstance(descriptors_a, PreparedDescriptors)
            else (PreparedDescriptors(descriptors_a))
        )
        b = (
            descriptors_b
            if isinstance(descriptors_b, PreparedDescriptors)
            else (PreparedDescriptors(descriptors_b))
        )
        na, nb = len(a.values), len(b.values)
        if na < 2 or nb < 2:
            return np.empty((0, 2), dtype=np.uint32)
        device_a, device_b = a.upload(), b.upload()
        best_a, index_a = self.scratch(0, na)
        best_b, index_b = self.scratch(1, nb)
        for ai in range(0, na, self.strip_rows):
            for bi in range(0, nb, self.tile_size):
                rows = min(self.strip_rows, na - ai)
                cols = min(self.tile_size, nb - bi)
                _match_strip(
                    device_a,
                    device_b,
                    self.distances,
                    best_a,
                    index_a,
                    best_b,
                    index_b,
                    ai,
                    bi,
                    rows,
                    cols,
                )
        ti.sync()
        da, db = best_a.to_numpy()[:na], best_b.to_numpy()[:nb]
        ia, ib = index_a.to_numpy()[:na], index_b.to_numpy()[:nb]
        ids = np.arange(na)
        # Symmetric ratio tests and mutual nearest neighbors reject ambiguous matches.
        valid = (
            (ib[ia] == ids)
            & (da[:, 0] < self.ratio**2 * da[:, 1])
            & (db[ia, 0] < self.ratio**2 * db[ia, 1])
            & (da[:, 0] <= self.max_distance**2)
            & a.nonzero
            & b.nonzero[ia]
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
