"""Time warmed-up exact descriptor matching with a known permutation."""

import argparse
import statistics
import time

import numpy as np

from reconstruction.matching import Matcher, PreparedDescriptors, initialize
from reconstruction.pipeline import cache_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["vulkan", "cuda", "cpu"], default="vulkan")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--features", type=int, default=8192)
    parser.add_argument("--tiles", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.features < 2 or args.repeat < 1 or args.gpu_index < 0:
        parser.error("Use at least two features, one repetition and a nonnegative device index")
    if any(t < 16 or t > 1024 for t in args.tiles):
        parser.error("Tile sizes must be in [16, 1024]")
    initialize(args.backend, args.gpu_index, cache_root() / "taichi")
    rng = np.random.default_rng(42)
    data = rng.integers(0, 180, (args.features, 128), dtype=np.uint8)
    order = rng.permutation(args.features)
    left, right = PreparedDescriptors(data), PreparedDescriptors(data[order])
    expected = np.column_stack([np.arange(args.features), np.argsort(order)])
    timings = {}
    for tile in args.tiles:
        matcher = Matcher(tile)
        np.testing.assert_array_equal(matcher.match(left, right), expected)
        samples = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            actual = matcher.match(left, right)
            samples.append(time.perf_counter() - start)
            np.testing.assert_array_equal(actual, expected)
        timings[tile] = statistics.median(samples)
        print(
            f"{args.backend} {args.features} features, tile {tile}: "
            f"{timings[tile]:.4f} s/pair (median), verified",
            flush=True,
        )
    print(f"Fastest tested setting: --tile-size {min(timings, key=timings.get)}")


if __name__ == "__main__":
    main()
