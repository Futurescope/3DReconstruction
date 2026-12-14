import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import uuid
import zipfile
from pathlib import Path

OPENMVS_VERSION = "v2.4.0"
PROGRAMS = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh")
ASSETS = {
    "cpu": "OpenMVS_Windows_x64.zip",
    "cuda": "OpenMVS_Windows_x64_CUDA.7z",
}


def project_root():
    return Path(__file__).resolve().parents[2]


def tools_root():
    return Path(os.environ.get("RECONSTRUCTION_TOOLS", project_root() / ".tools")).resolve()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "multiview-reconstruction/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    partial.replace(destination)


def install_engine(variant="cpu"):
    if os.name != "nt":
        raise RuntimeError(
            "Automatic installation targets Windows. Supply --openmvs-bin elsewhere."
        )
    target = tools_root() / f"openmvs-{OPENMVS_VERSION}-{variant}"
    marker = target / "installation.json"
    if marker.is_file():
        return find_engine(target)
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(
            f"Incomplete installation at {target}; use a new RECONSTRUCTION_TOOLS path"
        )
    name = ASSETS[variant]
    url = f"https://github.com/cdcseacave/openMVS/releases/download/{OPENMVS_VERSION}/{name}"
    metadata_url = (
        f"https://api.github.com/repos/cdcseacave/openMVS/releases/tags/{OPENMVS_VERSION}"
    )
    request = urllib.request.Request(
        metadata_url, headers={"User-Agent": "multiview-reconstruction"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    asset = next(item for item in release["assets"] if item["name"] == name)
    archive = tools_root() / "downloads" / name
    if not archive.is_file():
        print(f"Downloading {url}", flush=True)
        download(url, archive)
    digest = sha256(archive)
    if archive.stat().st_size != asset["size"]:
        raise RuntimeError(f"Download size mismatch: {archive}")
    published_digest = asset.get("digest")
    if published_digest and published_digest != f"sha256:{digest}":
        raise RuntimeError(f"Download digest mismatch: {archive}")
    target.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            for member in packed.infolist():
                validate_archive_path(target, member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError("Archive links are unsupported")
            packed.extractall(target)
    else:
        import py7zr

        with py7zr.SevenZipFile(archive) as packed:
            for member in packed.list():
                validate_archive_path(target, member.filename)
                if member.is_symlink:
                    raise RuntimeError("Archive links are unsupported")
            packed.extractall(target)
    binary_dir = find_engine(target)
    marker.write_text(
        json.dumps(
            {
                "version": OPENMVS_VERSION,
                "variant": variant,
                "url": url,
                "sha256": digest,
                "published_digest": published_digest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return binary_dir


def validate_archive_path(root, name):
    destination = (root / name).resolve()
    if destination != root.resolve() and root.resolve() not in destination.parents:
        raise RuntimeError(f"Archive entry escapes destination: {name}")


def find_engine(root):
    root = Path(root).resolve()
    suffix = ".exe" if os.name == "nt" else ""
    candidates = [root] + [p.parent for p in root.rglob(f"DensifyPointCloud{suffix}")]
    for candidate in candidates:
        if all((candidate / (name + suffix)).is_file() for name in PROGRAMS):
            return candidate
    raise RuntimeError(f"OpenMVS executables are missing under {root}")


def resolve_engine(explicit, dense_backend):
    if explicit:
        return find_engine(explicit)
    configured = os.environ.get("OPENMVS_BIN")
    if configured:
        return find_engine(configured)
    variant = "cuda" if dense_backend == "cuda" else "cpu"
    root = tools_root() / f"openmvs-{OPENMVS_VERSION}-{variant}"
    if root.is_dir():
        return find_engine(root)
    executable = shutil.which("DensifyPointCloud")
    if executable:
        return find_engine(Path(executable).parent)
    raise RuntimeError(f"Install OpenMVS: reconstruct install-engine --variant {variant}")


def executable(binary_dir, name):
    return str(binary_dir / (name + (".exe" if os.name == "nt" else "")))


def engine_info(binary_dir, log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in PROGRAMS:
        path = Path(executable(binary_dir, name))
        probe_dir = log_dir / f"{name}-{uuid.uuid4().hex[:8]}"
        probe_dir.mkdir()
        run = subprocess.run(
            [str(path), "--help"],
            cwd=probe_dir,
            capture_output=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        output = run.stdout + run.stderr
        # Windows release binaries send their console logger to native log files.
        output += "\n".join(
            path.read_text(encoding="utf-8", errors="replace")
            for path in probe_dir.glob(f"{name}-*.log")
        )
        # OpenMVS 2.4 returns 1 for --help, since an input scene is absent.
        if "Available options" not in output:
            raise RuntimeError(f"{name} could not start (exit {run.returncode}): {output[-2000:]}")
        result[name] = {
            "path": str(path),
            "sha256": sha256(path),
            "cuda_option": "--cuda-device" in output,
        }
        (log_dir / f"{name}-help.txt").write_text(output, encoding="utf-8")
    return result


def ply_face_count(path):
    """Read only the header, including for binary OpenMVS meshes."""
    with Path(path).open("rb") as stream:
        if stream.readline(16).strip() == b"ply":
            faces = None
            remaining = 65536
            while remaining > 0:
                line = stream.readline(remaining)
                if not line:
                    break
                remaining -= len(line)
                fields = line.split()
                if fields[:2] == [b"element", b"face"]:
                    if len(fields) != 3 or not fields[2].isdigit() or len(fields[2]) > 10:
                        break
                    faces = int(fields[2])
                if fields == [b"end_header"]:
                    if faces:
                        return faces
                    break
    raise RuntimeError(f"Missing or invalid PLY face count: {path}")


def simplify_command(binary_dir, scene, mesh, output, target, threads):
    # A mesh file selects OpenMVS's cleanup path and skips surface reconstruction.
    return [
        executable(binary_dir, "ReconstructMesh"),
        str(scene),
        "--mesh-file",
        str(mesh),
        "-o",
        str(output),
        "--target-face-num",
        str(target),
        "--remove-spurious",
        "0",
        "--remove-spikes",
        "0",
        "--close-holes",
        "0",
        "--smooth",
        "0",
        "--crop-to-roi",
        "0",
        "--max-threads",
        str(threads),
        "--archive-type",
        "1",
    ]


def dense_commands(
    binary_dir,
    scene,
    stage_dirs,
    settings,
    dense_backend,
    gpu_index,
    threads,
    cuda_capable=False,
    texture_scene=None,
):
    dense_dir, mesh_dir, refine_dir, texture_dir = stage_dirs
    dense = dense_dir / "dense.mvs"
    mesh = mesh_dir / "mesh.mvs"
    refined = refine_dir / "refined.mvs"
    result = texture_dir / "textured.mvs"
    seams = settings["seam_leveling"]
    common = ["--max-threads", str(threads), "--archive-type", "1"]
    cuda = []
    if dense_backend == "cuda":
        cuda = ["--cuda-device", str(gpu_index)]
    elif cuda_capable:
        cuda = ["--cuda-device", "-2"]
    return [
        [
            executable(binary_dir, "DensifyPointCloud"),
            str(scene),
            "-o",
            str(dense),
            "--resolution-level",
            "0",
            "--max-resolution",
            str(settings["dense_size"]),
            "--min-resolution",
            str(min(640, settings["dense_size"])),
            "--number-views",
            str(settings["views"]),
            "--number-views-fuse",
            "3",
            "--iters",
            str(settings["iterations"]),
            "--geometric-iters",
            str(settings["geometric_iterations"]),
            "--estimate-colors",
            "2",
            "--estimate-normals",
            "2",
            "--tower-mode",
            "0",
            "--estimate-roi",
            "0",
            "--crop-to-roi",
            "0",
            *common,
            *cuda,
        ],
        [
            executable(binary_dir, "ReconstructMesh"),
            str(dense),
            "-o",
            str(mesh),
            "--decimate",
            "1",
            "--close-holes",
            "30",
            *common,
        ],
        [
            executable(binary_dir, "RefineMesh"),
            str(mesh),
            "-o",
            str(refined),
            "--resolution-level",
            "0",
            "--max-views",
            str(settings["views"]),
            "--decimate",
            "1",
            "--scales",
            "3",
            "--reduce-memory",
            "1",
            *common,
            *cuda,
        ],
        [
            executable(binary_dir, "TextureMesh"),
            str(texture_scene or refined),
            "-o",
            str(result),
            "--export-type",
            "obj",
            "--resolution-level",
            str(settings["texture_resolution_level"]),
            "--decimate",
            "1",
            "--global-seam-leveling",
            "1" if seams in {"global", "both"} else "0",
            "--local-seam-leveling",
            "1" if seams in {"local", "both"} else "0",
            "--virtual-face-images",
            str(settings["virtual_face_images"]),
            "--cost-smoothness-ratio",
            "0.02",
            "--max-texture-size",
            str(settings["texture_size"]),
            *common,
        ],
    ]
