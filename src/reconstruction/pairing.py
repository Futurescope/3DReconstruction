"""Choose image pairs. The final descriptor search is exact for every selected pair."""

from itertools import combinations

import numpy as np

PAIRING_MODES = ("auto", "hybrid", "exhaustive", "sequential")


def resolve_pairing(mode, count, overlap):
    if mode == "auto":
        return "exhaustive" if count <= max(48, 2 * overlap + 1) else "hybrid"
    return mode


def pairs(images, pairing, overlap):
    """Stream full and linear-window pairs without building a quadratic list."""
    for i, first in enumerate(images):
        stop = len(images) if pairing == "exhaustive" else min(len(images), i + overlap + 1)
        for j in range(i + 1, stop):
            yield first, images[j]


def _unit_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def _visual_scores(images, load):
    # A small, deterministic visual vocabulary sampled from this capture. Only
    # retrieval is sampled. Keep the original arrays intact for exact matching.
    rng = np.random.default_rng(42)
    samples = []
    for index in rng.choice(len(images), min(128, len(images)), replace=False):
        array = load(images[index].image_id)
        samples.append(array[rng.choice(len(array), min(len(array), 8), replace=False)])
    words = _unit_rows(np.concatenate(samples).astype(np.float32))
    histograms = np.zeros((len(images), len(words)), np.float32)
    for i, image in enumerate(images):
        array = load(image.image_id)
        if len(array) > 2048:
            array = array[rng.choice(len(array), 2048, replace=False)]
        # Dividing a descriptor by its norm does not affect its winning word.
        assignments = np.argmax(array.astype(np.float32) @ words.T, axis=1)
        histograms[i] = np.bincount(assignments, minlength=len(words))
    # Suppress repetitive patterns and the common background.
    signatures = _unit_rows(np.sqrt(histograms))
    signatures = _unit_rows(signatures - signatures.mean(axis=0))
    for start in range(0, len(images), 64):
        yield from signatures[start : start + 64] @ signatures.T


def candidate_pairs(images, mode, overlap, load=None, ring_size=0, gaps=None):
    """Yield unique, ordered indices into the list sorted by working image name."""
    n = len(images)
    mode = resolve_pairing(mode, n, overlap)
    if mode == "exhaustive" or overlap >= n - 1:
        yield from combinations(range(n), 2)
        return
    if mode not in {"sequential", "hybrid"}:
        raise ValueError(f"Unknown pairing mode: {mode}")
    neighbors = [set() for _ in images]
    for i, j in pairs(range(n), "sequential", overlap):
        neighbors[i].add(j)

    def connect(i, j):
        if i != j:
            neighbors[min(i, j)].add(max(i, j))

    if mode == "hybrid":
        for i in range(n):
            for step in range(1, overlap + 1):
                connect(i, (i + step) % n)
                if ring_size:
                    start = i // ring_size * ring_size
                    length = min(ring_size, n - start)
                    connect(i, start + (i - start + step) % length)
            if ring_size and i >= ring_size:
                previous = (i // ring_size - 1) * ring_size
                for offset in range(-2, 3):
                    connect(i, previous + (i + offset) % ring_size)

        if n > 2 * overlap + 1:
            # Seek visually similar *non-local* views, even if a neighbor has
            # already selected this image. Symmetrize after ranking each view.
            for i, scores in enumerate(_visual_scores(images, load)):
                found = 0
                for j in np.argsort(-scores, kind="stable"):
                    j = int(j)
                    if min(abs(i - j), n - abs(i - j)) <= overlap:
                        continue
                    # The best view may lie slightly to either side of a
                    # retrieval hit, particularly on a neighboring orbit.
                    for offset in range(-2, 3):
                        connect(i, (j + offset) % n)
                    found += 1
                    if found == 12:
                        break

    if gaps:
        groups = gaps["components"]
        weak = set(gaps["weak"])
        for i, j in combinations(range(n), 2):
            if i in weak or j in weak or groups[i] != groups[j]:
                connect(i, j)
    for i, others in enumerate(neighbors):
        for j in sorted(others):
            yield i, j


def connection_gaps(images, edges):
    """Locate weak views and disconnected components using verified image IDs."""
    adjacency = {image.image_id: set() for image in images}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    labels = {}
    weak = []
    for index, image in enumerate(images):
        root = image.image_id
        if len(adjacency[root]) < 2:
            weak.append(index)
        if root in labels:
            continue
        pending = [root]
        while pending:
            node = pending.pop()
            if node in labels:
                continue
            labels[node] = index
            pending.extend(adjacency[node] - labels.keys())
    if weak or len(set(labels.values())) > 1:
        return {"weak": weak, "components": [labels[image.image_id] for image in images]}
    return None
