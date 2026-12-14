"""Subprocess boundary for native libraries, GPU contexts and their logs."""

import json
import logging
import sys
from pathlib import Path

from reconstruction.workspace import write_json


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    action = request.pop("action")
    folder = Path(request.pop("folder"))
    if action == "probe":
        from reconstruction.matching import smoke_test

        result = smoke_test(request["backend"], request["gpu_index"], Path(request["cache"]))
    elif action == "export":
        from PIL import Image

        from reconstruction.artifacts import export_mesh

        # Only this isolated process reads the engine's atlases, up to 16384 x 16384.
        Image.MAX_IMAGE_PIXELS = 16384**2
        result = export_mesh(Path(request["obj"]), folder)
    else:
        from reconstruction import sfm

        actions = {
            "features": sfm.extract,
            "matching": sfm.match,
            "verification": sfm.verify,
            "sfm": sfm.reconstruct,
            "undistort": sfm.undistort,
        }
        result = actions[action](request, folder)
    write_json(folder / "result.json", result)


if __name__ == "__main__":
    main()
