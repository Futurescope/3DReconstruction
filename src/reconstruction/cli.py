import argparse
import json
import logging
import sys
from dataclasses import fields
from pathlib import Path

from reconstruction.config import PRESETS, SEAM_MODES, Config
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
    # Preserve the distinction between omitted flags and explicit overrides on resume.
    run = commands.add_parser(
        "run",
        help="Reconstruct a folder of overlapping photographs",
        argument_default=argparse.SUPPRESS,
    )
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--backend", choices=["auto", "cuda", "vulkan", "cpu"])
    run.add_argument("--quality", choices=list(PRESETS))
    run.add_argument("--dense-backend", choices=["auto", "cuda", "cpu"])
    run.add_argument("--openmvs-bin", type=Path)
    run.add_argument("--gpu-index", type=int)
    run.add_argument("--threads", type=int, help="0: at most 8 CPU threads")
    run.add_argument("--tile-size", type=int)
    run.add_argument(
        "--memory-limit-mb", type=int, help="Stop a child process above this RSS in MiB (0: off)"
    )
    run.add_argument(
        "--min-free-disk-gb", type=int, help="Stop below this free output space in GiB (0: off)"
    )
    run.add_argument(
        "--descriptor-cache-mb",
        type=int,
        help="Memory budget for cached host/device descriptors; 0 disables caching",
    )
    run.add_argument("--ratio", type=float)
    run.add_argument("--max-distance", type=float)
    run.add_argument("--min-registered-fraction", type=float)
    run.add_argument("--camera-model")
    run.add_argument("--single-camera", action=argparse.BooleanOptionalAction)
    run.add_argument("--camera-params", help="Known COLMAP camera intrinsics")
    run.add_argument(
        "--pairing",
        choices=PAIRING_MODES,
        help="Auto uses exhaustive search for small sets and hybrid retrieval for larger sets",
    )
    run.add_argument("--overlap", type=int, help="Number of adjacent views to match")
    run.add_argument(
        "--ring-size",
        type=int,
        help="Images per ordered capture ring, for auto/hybrid (0: unknown)",
    )
    run.add_argument("--dense-size", type=int, help="Override maximum depth-map image dimension")
    run.add_argument("--max-features", type=int, help="Override feature count per image")
    run.add_argument(
        "--max-faces",
        type=int,
        help="Target face count for texturing only (0: use the full refined mesh)",
    )
    run.add_argument(
        "--texture-resolution-level",
        type=int,
        choices=range(5),
        help="Image downsampling steps for texturing only (0: original, 1: half dimensions)",
    )
    run.add_argument(
        "--texture-size", type=int, help="Maximum edge of each texture atlas in pixels"
    )
    run.add_argument("--seam-leveling", choices=SEAM_MODES, help="Texture seam correction")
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


def run_config(arguments):
    from reconstruction.workspace import saved_config

    if not arguments.get("resume"):
        return Config(**arguments)
    manifest = arguments["output"] / "manifest.json"
    if not manifest.is_file():
        raise ValueError("--resume requires an existing manifest.json")
    previous = saved_config(json.loads(manifest.read_text(encoding="utf-8")))
    # An output directory must never be able to select an executable on its own.
    if previous.get("openmvs_bin") and "openmvs_bin" not in arguments:
        raise ValueError("Repeat --openmvs-bin when resuming with a custom engine directory")
    excluded = {"images", "output", "openmvs_bin", "resume", "restart_from"}
    keys = {field.name for field in fields(Config)} - excluded
    defaults = {key: previous[key] for key in keys if key in previous}
    return Config(**{**defaults, **arguments})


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

            report = run(run_config(arguments))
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
