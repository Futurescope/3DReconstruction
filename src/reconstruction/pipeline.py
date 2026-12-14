import json
import logging
import os
import re
import sys
import uuid
from pathlib import Path

from reconstruction import __version__
from reconstruction.artifacts import export_mesh
from reconstruction.config import Config
from reconstruction.engine import (
    dense_commands,
    engine_info,
    executable,
    resolve_engine,
    tools_root,
)
from reconstruction.images import inventory, prepare
from reconstruction.workspace import (
    Workspace,
    record_failure,
    run_logged,
    workspace_lock,
    write_json,
)

LOG = logging.getLogger(__name__)


def cache_root():
    return tools_root().parent / ".cache" / "reconstruction"


def worker(action, spec, folder):
    request = folder / "request.json"
    write_json(request, {**spec, "action": action, "folder": str(folder)})
    run_logged(
        [sys.executable, "-m", "reconstruction._worker", str(request)],
        folder,
        folder / "process.log",
    )
    return json.loads((folder / "result.json").read_text(encoding="utf-8"))


def probe_backend(requested, gpu_index=0):
    candidates = ["cuda", "vulkan", "cpu"] if requested == "auto" else [requested]
    attempts = []
    for backend in candidates:
        folder = cache_root() / "probes" / f"{backend}-{uuid.uuid4().hex[:12]}"
        folder.mkdir(parents=True)
        try:
            result = worker(
                "probe",
                {
                    "backend": backend,
                    "gpu_index": gpu_index,
                    "cache": str(cache_root() / "taichi"),
                },
                folder,
            )
            attempts.append({"backend": backend, "available": True, "log": str(folder)})
            return {**result, "attempts": attempts}
        except RuntimeError as error:
            attempts.append({"backend": backend, "available": False, "log": str(folder)})
            if requested != "auto":
                raise RuntimeError(f"{backend} kernel verification failed: {error}") from error
            LOG.warning("%s unavailable; probe log: %s", backend, folder)
    raise RuntimeError(f"All compute backend probes failed: {attempts}")


def choose_dense_backend(requested, backend):
    if requested == "auto":
        return "cuda" if backend == "cuda" else "cpu"
    if requested == "cuda" and backend != "cuda":
        raise ValueError("CUDA dense reconstruction requires the CUDA compute backend")
    return requested


def preflight(backend, gpu_index, dense_requested, explicit_bin):
    probe = probe_backend(backend, gpu_index)
    dense = choose_dense_backend(dense_requested, probe["backend"])
    binary_dir = resolve_engine(explicit_bin, dense)
    info = engine_info(binary_dir, cache_root() / "engine-probes")
    if dense == "cuda":
        for name in ("DensifyPointCloud", "RefineMesh"):
            if not info[name]["cuda_option"]:
                raise RuntimeError(f"{name} has no CUDA support. Install the CUDA engine variant.")
    return probe, dense, binary_dir, info


def run(config: Config):
    config.validate()
    source, output = config.images.resolve(), config.output.resolve()
    if config.resume and (output / "manifest.json").is_file() is False:
        raise ValueError("--resume requires an existing manifest.json")
    with workspace_lock(output):
        try:
            LOG.info("Validating input photographs")
            records = inventory(source)
            probe, dense_backend, binary_dir, info = preflight(
                config.backend,
                config.gpu_index,
                config.dense_backend,
                config.openmvs_bin,
            )
        except BaseException as error:
            if config.resume:
                record_failure(output, error, "preflight")
            raise
        backend = probe["backend"]
        LOG.info(
            "Feature matching: %s; depth estimation and mesh refinement: %s", backend, dense_backend
        )
        signature = {
            "project_version": __version__,
            "config": config.signature(),
            "inputs": records,
            "matching_backend": backend,
            "dense_backend": dense_backend,
            "engines": info,
        }
        restart = {
            "depth": "08_depth",
            "refine": "10_refine",
            "texture": "11_texture",
            "export": "12_export",
        }.get(config.restart_from)
        workspace = Workspace(
            output,
            signature,
            config.resume,
            stage_settings=config.stage_settings(backend, dense_backend, info),
            restart_from=restart,
        )
        handler = logging.FileHandler(output / "pipeline.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(handler)
        try:
            with workspace.execution():
                return execute(
                    workspace, config, source, records, probe, dense_backend, binary_dir, info
                )
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()


def execute(workspace, config, source, records, probe, dense_backend, binary_dir, info):
    stage = workspace.stage
    prepared = stage(
        "01_images",
        lambda folder: prepare(
            source,
            records,
            folder,
            config.single_camera,
        ),
    )
    spec = {
        **config.signature(),
        **prepared,
        "settings": config.settings(),
        "image_count": len(records),
        "backend": probe["backend"],
        "cache": str(cache_root() / "taichi"),
        "threads": config.threads or min(os.cpu_count() or 1, 8),
        "descriptor_cache_mb": config.descriptor_cache_mb,
    }
    features = stage("02_features", lambda folder: worker("features", spec, folder))

    def match_and_verify(gaps):
        request = {**spec, **features, "checkpoint_format": 1, "gaps": gaps}
        matched = stage("03_matching", lambda folder: worker("matching", request, folder))
        checked = stage(
            "04_verification",
            lambda folder: worker("verification", {**spec, **matched}, folder),
        )
        return matched, checked

    matches, verified = match_and_verify(None)
    if verified.get("gaps"):
        gaps = verified["gaps"]
        LOG.info(
            "Expanding verified graph: %d weak views, %d connected components",
            len(gaps["weak"]),
            len(set(gaps["components"])),
        )
        workspace.restart_from("03_matching")
        matches, verified = match_and_verify(gaps)
    remaining = matches.get("possible_pairs", 0) - matches.get("total_pairs", 0)
    sparse = stage(
        "05_sfm",
        lambda folder: worker("sfm", {**spec, **verified, "remaining_pairs": remaining}, folder),
    )
    undistorted = stage(
        "06_undistort",
        lambda folder: worker(
            "undistort",
            {**spec, **sparse},
            folder,
        ),
    )

    def convert(folder):
        scene = folder / "scene.mvs"
        command = [
            executable(binary_dir, "InterfaceCOLMAP"),
            "-i",
            undistorted["colmap"],
            "-o",
            str(scene),
            "--image-folder",
            undistorted["images"],
            "--archive-type",
            "1",
        ]
        run_logged(command, folder, folder / "process.log")
        require_files(scene)
        return {"scene": str(scene)}

    converted = stage("07_mvs_import", convert)
    completed_dirs = []
    names = ["08_depth", "09_mesh", "10_refine", "11_texture"]
    stems = ["dense", "mesh", "refined", "textured"]

    def native_stage(index, folder):
        directories = completed_dirs + [folder] * (4 - index)
        command = dense_commands(
            binary_dir,
            Path(converted["scene"]),
            directories,
            config.settings(),
            dense_backend,
            config.gpu_index,
            spec["threads"],
            cuda_capable=info["DensifyPointCloud"]["cuda_option"],
        )[index]
        log = folder / "process.log"
        run_logged(command, folder, log)
        if index in {0, 2} and dense_backend == "cuda":
            text = log.read_text(encoding="utf-8", errors="replace")
            if re.search(r"CUDA device.*initialized", text, re.IGNORECASE) is None:
                raise RuntimeError(
                    f"CUDA execution was requested but device initialization is absent: {log}"
                )
        scene = folder / f"{stems[index]}.mvs"
        surface = folder / f"{stems[index]}.{'obj' if index == 3 else 'ply'}"
        require_files(scene, surface)
        return {"folder": str(folder), "scene": str(scene), "surface": str(surface)}

    for index, name in enumerate(names):
        result = stage(name, lambda folder, index=index: native_stage(index, folder))
        completed_dirs.append(Path(result["folder"]))
    exported = stage("12_export", lambda folder: export_mesh(Path(result["surface"]), folder))
    report = {
        "version": __version__,
        "status": "complete",
        "matching_backend": probe["backend"],
        "matching": {
            **{
                key: matches[key]
                for key in (
                    "pairing_used",
                    "total_pairs",
                    "possible_pairs",
                    "matched_pairs",
                    "reused_pairs",
                    "raw_matches",
                    "expanded",
                )
                if key in matches
            },
            "verified_pairs": verified["verified_pairs"],
        },
        "dense_backend": dense_backend,
        "backend_probe": probe,
        "quality": config.quality,
        "settings": config.settings(),
        "texture_policy": "source colors; global and local seam leveling disabled",
        "sfm": sparse["statistics"],
        "mesh": exported["statistics"],
        "outputs": {"obj": exported["obj"], "glb": exported["glb"]},
        "stages_seconds": {
            name: item["seconds"] for name, item in workspace.manifest["stages"].items()
        },
        "reused_native_executions": {
            name: {key: item["result"][key] for key in ("adopted_from", "native_seconds")}
            for name, item in workspace.manifest["stages"].items()
            if "adopted_from" in item.get("result", {})
        },
        "scale": "arbitrary; use a measured reference to establish metric scale",
    }
    write_json(workspace.root / "report.json", report)
    LOG.info("Textured OBJ: %s", exported["obj"])
    LOG.info("Textured GLB: %s", exported["glb"])
    return report


def require_files(*paths):
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Expected reconstruction artifact is missing: {path}")
