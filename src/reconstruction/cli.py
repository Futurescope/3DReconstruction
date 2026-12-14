import argparse
import json
import logging
import sys
from pathlib import Path

from reconstruction.config import PRESETS, Config
from reconstruction.pairing import PAIRING_MODES


def parser():
    cli = argparse.ArgumentParser(
        prog="reconstruct",
        description="Multi-view photographs to textured OBJ and GLB meshes",
    )
    commands = cli.add_subparsers(dest="command", required=True)
    install = commands.add_parser(
        "install-engine", help="Download the pinned OpenMVS Windows engine"
    )
    install.add_argument("--variant", choices=["cpu", "cuda"], default="cpu")
    doctor = commands.add_parser(
        "doctor", help="Execute compute kernels and check engine dependencies"
    )
    doctor.add_argument("--backend", choices=["auto", "cuda", "vulkan", "cpu"], default="auto")
    doctor.add_argument("--gpu-index", type=int, default=0)
    doctor.add_argument("--dense-backend", choices=["auto", "cuda", "cpu"], default="auto")
    doctor.add_argument("--openmvs-bin", type=Path)
    doctor.add_argument("--json", type=Path, help="Write the diagnostic report")
    run = commands.add_parser("run", help="Reconstruct a folder of overlapping photographs")
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--backend", choices=["auto", "cuda", "vulkan", "cpu"], default="auto")
    run.add_argument("--quality", choices=list(PRESETS), default="high")
    run.add_argument("--dense-backend", choices=["auto", "cuda", "cpu"], default="auto")
    run.add_argument("--openmvs-bin", type=Path)
    run.add_argument("--gpu-index", type=int, default=0)
    run.add_argument("--threads", type=int, default=0, help="0: at most 8 CPU threads")
    run.add_argument("--tile-size", type=int, default=256)
    run.add_argument(
        "--descriptor-cache-mb",
        type=int,
        default=128,
        help="Memory budget for cached host/device descriptors; 0 disables caching",
    )
    run.add_argument("--ratio", type=float, default=0.8)
    run.add_argument("--max-distance", type=float, default=0.7)
    run.add_argument("--min-registered-fraction", type=float, default=0.8)
    run.add_argument("--camera-model", default="SIMPLE_RADIAL")
    run.add_argument("--single-camera", action="store_true")
    run.add_argument("--camera-params", default="", help="Known COLMAP camera intrinsics")
    run.add_argument(
        "--pairing",
        choices=PAIRING_MODES,
        default="auto",
        help="Auto uses exhaustive search for small sets and hybrid retrieval for larger sets",
    )
    run.add_argument("--overlap", type=int, default=15, help="Number of adjacent views to match")
    run.add_argument(
        "--ring-size",
        type=int,
        default=0,
        help="Images per ordered capture ring, for auto/hybrid (0: unknown)",
    )
    run.add_argument("--dense-size", type=int, help="Override maximum depth-map image dimension")
    run.add_argument("--max-features", type=int, help="Override feature count per image")
    run.add_argument(
        "--resume",
        action="store_true",
        help="Resume the same input photos; rerun stages affected by changed settings",
    )
    run.add_argument(
        "--restart-from",
        choices=["depth", "refine", "texture", "export"],
        help="With --resume, rerun this stage and its successors; preserve old artifacts",
    )
    inspect = commands.add_parser("inspect", help="Validate a textured OBJ and its texture assets")
    inspect.add_argument("obj", type=Path)
    sample = commands.add_parser(
        "download-sample", help="Download the OpenMVG Sceaux Castle photos"
    )
    sample.add_argument("--output", type=Path, default=Path("data/SceauxCastle"))
    return cli


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    arguments = vars(parser().parse_args(argv))
    command = arguments.pop("command")
    try:
        if command == "install-engine":
            from reconstruction.engine import install_engine

            print(install_engine(arguments["variant"]))
        elif command == "doctor":
            from reconstruction.pipeline import preflight
            from reconstruction.workspace import write_json

            if arguments["gpu_index"] < 0:
                raise ValueError("gpu-index must be >= 0")
            probe, dense, binary_dir, engines = preflight(
                arguments["backend"],
                arguments["gpu_index"],
                arguments["dense_backend"],
                arguments["openmvs_bin"],
            )
            result = {
                "compute": probe,
                "dense_backend": dense,
                "openmvs_bin": str(binary_dir),
                "engines": engines,
            }
            if arguments["json"]:
                write_json(arguments["json"], result)
            print(json.dumps(result, indent=2))
        elif command == "run":
            from reconstruction.pipeline import run

            report = run(Config(**arguments))
            print(json.dumps(report["outputs"], indent=2))
        elif command == "inspect":
            from reconstruction.artifacts import inspect_obj

            _, _, statistics = inspect_obj(arguments["obj"])
            print(json.dumps(statistics, indent=2))
        elif command == "download-sample":
            from reconstruction.sample import download_sample

            print(download_sample(arguments["output"]))
        return 0
    except KeyboardInterrupt:
        logging.error("Interrupted. Use the identical command with --resume to continue.")
        return 130
    except (RuntimeError, ValueError, OSError) as error:
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
