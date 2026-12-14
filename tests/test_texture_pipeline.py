"""Exercise stage routing with header-only mesh fixtures and no engine processes."""

from dataclasses import replace
from pathlib import Path

import pytest

from reconstruction import pipeline
from reconstruction.config import Config
from reconstruction.engine import PROGRAMS, dense_commands, ply_face_count
from reconstruction.workspace import Workspace


def mesh_header(faces):
    return (
        "ply\r\nformat binary_little_endian 1.0\r\nelement vertex 42\r\n"
        f"element face {faces}\r\nproperty list uchar int vertex_indices\r\nend_header\r\n"
    ).encode() + b"\x80\xff"


def argument(command, flag):
    return command[command.index(flag) + 1]


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"bad\nelement face 5\nend_header\n",
        mesh_header(0),
        mesh_header("bad"),
        b"ply\nelement face 5\n",
        b"ply\n" + b"x" * 65536 + b"\nelement face 5\nend_header\n",
    ],
    ids=["empty", "wrong-format", "zero", "bad-count", "truncated", "oversized"],
)
def test_invalid_mesh_headers_stop_before_baking(tmp_path, content):
    path = tmp_path / "mesh.ply"
    path.write_bytes(content)
    with pytest.raises(RuntimeError, match="PLY face count"):
        ply_face_count(path)


@pytest.mark.parametrize(
    "quality,faces,level",
    [
        ("preview", 500_000, 1),
        ("high", 2_000_000, 0),
        ("ultra", 5_000_000, 0),
    ],
)
def test_presets_keep_full_mesh(quality, faces, level):
    config = Config(Path("in"), Path("out"), quality=quality)
    settings = config.settings()
    assert settings["max_faces"] == faces
    commands = dense_commands(Path("."), Path("input"), [Path("work")] * 4, settings, "cpu", 0, 4)
    assert all(argument(cmd, "--decimate") == "1" for cmd in commands[1:])
    assert argument(commands[2], "--resolution-level") == "0"
    assert argument(commands[3], "--resolution-level") == str(level)
    assert argument(commands[3], "--global-seam-leveling") == "0"
    assert argument(commands[3], "--local-seam-leveling") == "0"


def test_texture_runs_reuse_the_right_mesh_and_preserve_original(tmp_path, monkeypatch):
    config = Config(tmp_path / "in", tmp_path, backend="vulkan", threads=4)
    engines = {name: {"cuda_option": False} for name in PROGRAMS}
    invocations = []

    def fake_worker(action, spec, folder):
        if action == "export":
            assert Path(spec["obj"]).read_bytes() == b"obj"
            return {"statistics": {}, "obj": spec["obj"], "glb": "mock.glb"}
        return {"verified_pairs": 3, "statistics": {}, "images": "images", "colmap": "colmap"}

    def fake_native(command, folder, log_file, *, stage, **options):
        invocations.append((stage, command))
        assert options["threads"] == 4
        path = Path(argument(command, "-o"))
        assert path.parent == folder
        path.write_bytes(b"mock scene")
        if stage == "11_texture":
            path.with_suffix(".obj").write_bytes(b"obj")
        elif stage == "10_texture_mesh":
            target = int(argument(command, "--target-face-num"))
            path.with_suffix(".ply").write_bytes(mesh_header(target - 1))
        elif stage != "07_mvs_import":
            path.with_suffix(".ply").write_bytes(mesh_header(23_070_000))

    monkeypatch.setattr(pipeline, "worker", fake_worker)
    monkeypatch.setattr(pipeline, "run_logged", fake_native)
    monkeypatch.setattr(pipeline, "prepare", lambda *_: {})

    def simulate(current):
        invocations.clear()
        ws = Workspace(
            tmp_path,
            {"config": current.signature()},
            current.resume,
            current.stage_settings("vulkan", "cpu", engines),
        )
        return pipeline.execute(
            ws, current, current.images, [], {"backend": "vulkan"}, "cpu", Path("engine"), engines
        )

    report = simulate(config)
    assert [stage for stage, _ in invocations] == [
        "07_mvs_import",
        "08_depth",
        "09_mesh",
        "10_refine",
        "10_texture_mesh",
        "11_texture",
    ]
    original = Path(report["outputs"]["refined_ply"])
    original_scene = report["outputs"]["refined_mvs"]
    assert ply_face_count(original) == 23_070_000
    assert report["texture_mesh"]["faces"] == 1_999_999
    assert report["texture_mesh"]["reduced"]
    assert report["texture_mesh"]["source_faces"] == 23_070_000
    first_copy = Path(report["outputs"]["texture_ply"])
    assert first_copy != original
    simplify = invocations[-2][1]
    assert simplify[1] == original_scene
    assert argument(simplify, "--mesh-file") == str(original)
    assert argument(simplify, "--target-face-num") == "2000000"
    for flag in (
        "--remove-spurious",
        "--remove-spikes",
        "--smooth",
        "--close-holes",
        "--crop-to-roi",
    ):
        assert argument(simplify, flag) == "0"
    assert invocations[-1][1][1] == str(first_copy.with_suffix(".mvs"))

    tuned = replace(
        config, resume=True, texture_size=4096, texture_resolution_level=1, seam_leveling="local"
    )
    report = simulate(tuned)
    assert [name for name, _ in invocations] == ["11_texture"]
    texture = invocations[0][1]
    assert texture[1] == str(first_copy.with_suffix(".mvs"))
    assert argument(texture, "--resolution-level") == "1"
    assert argument(texture, "--max-texture-size") == "4096"
    assert argument(texture, "--local-seam-leveling") == "1"
    assert argument(texture, "--global-seam-leveling") == "0"

    report = simulate(replace(tuned, max_faces=5_000_000))
    assert [name for name, _ in invocations] == ["10_texture_mesh", "11_texture"]
    assert argument(invocations[0][1], "--mesh-file") == str(original)
    assert report["texture_mesh"]["faces"] == 4_999_999

    for target in (0, 23_070_000, 30_000_000):
        report = simulate(replace(tuned, max_faces=target))
        assert [name for name, _ in invocations] == ["11_texture"]
        assert invocations[0][1][1] == original_scene
        assert report["outputs"]["texture_ply"] == str(original)
        assert not report["texture_mesh"]["reduced"]
    assert original.read_bytes() == mesh_header(23_070_000)
    assert ply_face_count(first_copy) == 1_999_999


def test_ineffective_decimation_stops_before_texture(tmp_path, monkeypatch):
    source = tmp_path / "refined.ply"
    source.write_bytes(mesh_header(3_000_000))

    def mock_process(command, *args, **kwargs):
        path = Path(argument(command, "-o"))
        path.write_bytes(b"mock scene")
        path.with_suffix(".ply").write_bytes(mesh_header(2_500_000))

    monkeypatch.setattr(pipeline, "run_logged", mock_process)
    refined = {"surface": str(source), "scene": "refined.mvs"}
    with pytest.raises(RuntimeError, match="exceeding --max-faces"):
        pipeline.prepare_texture_mesh(tmp_path, refined, 2_000_000, Path("."), {"threads": 4})
