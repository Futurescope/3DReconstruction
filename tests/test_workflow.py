import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from reconstruction.config import Config
from reconstruction.engine import dense_commands, validate_archive_path
from reconstruction.images import inventory, prepare
from reconstruction.pipeline import choose_dense_backend
from reconstruction.workspace import Workspace, workspace_lock


def test_cuda_and_vulkan_dense_routing():
    assert choose_dense_backend("auto", "cuda") == "cuda"
    assert choose_dense_backend("auto", "vulkan") == "cpu"
    with pytest.raises(ValueError):
        choose_dense_backend("cuda", "vulkan")


def test_cpu_selection_disables_cuda_in_cuda_engine():
    commands = dense_commands(
        Path("engine"),
        Path("scene.mvs"),
        [Path(str(i)) for i in range(4)],
        Config(Path("images"), Path("output")).settings(),
        "cpu",
        0,
        4,
        cuda_capable=True,
    )
    for index in (0, 2):
        command = commands[index]
        assert command[command.index("--cuda-device") + 1] == "-2"
    assert "--export-type" in commands[-1]
    assert "obj" in commands[-1]


def test_cuda_commands_keep_quality_settings():
    settings = Config(Path("images"), Path("output")).settings()
    commands = dense_commands(
        Path("engine"),
        Path("scene.mvs"),
        [Path(str(i)) for i in range(4)],
        settings,
        "cuda",
        1,
        4,
        cuda_capable=True,
    )
    for index in (0, 2):
        command = commands[index]
        assert command[command.index("--cuda-device") + 1] == "1"
    assert commands[0][commands[0].index("--geometric-iters") + 1] == "3"
    assert commands[0][commands[0].index("--number-views-fuse") + 1] == "3"


def test_config_rejects_nested_output_and_invalid_values(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    config = Config(images, tmp_path / "result")
    config.validate()
    for invalid in (
        replace(config, output=images / "output"),
        replace(config, output=tmp_path),
        replace(config, ratio=1),
        replace(config, dense_size=1),
        replace(config, min_registered_fraction=0),
        replace(config, backend="vulkan", dense_backend="cuda"),
        replace(config, restart_from="texture"),
        replace(config, descriptor_cache_mb=-1),
        replace(config, memory_limit_mb=-1),
        replace(config, min_free_disk_gb=-1),
        replace(config, max_faces=-1),
        replace(config, texture_size=8191),
        replace(config, texture_resolution_level=5),
        replace(config, seam_leveling="unknown"),
    ):
        with pytest.raises(ValueError):
            invalid.validate()


def test_resume_checks_artifact_integrity(tmp_path):
    with workspace_lock(tmp_path):
        workspace = Workspace(tmp_path, {"test": 1}, False)

        def action(folder):
            (folder / "data.bin").write_bytes(b"original")
            return {"value": 42}

        assert workspace.stage("step", action) == {"value": 42}
        resumed = Workspace(tmp_path, {"test": 1}, True)
        assert resumed.stage("step", lambda _: pytest.fail("reran completed stage")) == {
            "value": 42
        }
        artifact = next(tmp_path.rglob("data.bin"))
        artifact.write_bytes(b"modified")
        with pytest.raises(RuntimeError, match="changed"):
            resumed.stage("step", action)
        with pytest.raises(ValueError, match="changed"):
            Workspace(tmp_path, {"test": 2}, True)


def test_failed_stage_preserves_previous_attempt(tmp_path):
    with workspace_lock(tmp_path):
        workspace = Workspace(tmp_path, {}, False)

        def fail(folder):
            (folder / "partial.bin").write_bytes(b"diagnostic")
            raise RuntimeError("expected failure")

        with pytest.raises(RuntimeError):
            workspace.stage("step", fail)
        workspace.stage("step", lambda _: {"success": True})
        assert next(tmp_path.rglob("partial.bin")).read_bytes() == b"diagnostic"
        assert len(list((tmp_path / "work/step").iterdir())) == 2


def test_restart_preserves_history_and_reuses_upstream(tmp_path):
    with workspace_lock(tmp_path):
        workspace = Workspace(tmp_path, {}, False)

        def action(folder):
            (folder / "result.bin").write_bytes(b"original")
            return {"folder": str(folder)}

        upstream = workspace.stage("10_refine", action)
        texture = workspace.stage("11_texture", action)
        workspace.stage("12_export", action)
        workspace.restart_from("11_texture")
        assert workspace.stage("10_refine", lambda _: pytest.fail("reran refinement")) == upstream
        assert workspace.stage("11_texture", action) != texture
        assert Path(texture["folder"], "result.bin").read_bytes() == b"original"
        assert "12_export" not in workspace.manifest["stages"]
        assert "12_export" in workspace.manifest["history"][0]["stages"]
        assert Config(tmp_path, tmp_path, resume=True, restart_from="texture").signature() == (
            Config(tmp_path, tmp_path).signature()
        )


def test_workspace_lock_blocks_second_writer(tmp_path):
    with workspace_lock(tmp_path), pytest.raises(RuntimeError, match="Another"):
        with workspace_lock(tmp_path):
            pass


def test_exif_rotation_and_source_preservation(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    for index in range(3):
        image = Image.new("RGB", (120, 80), (20, index * 50, 80))
        exif = Image.Exif()
        exif[274] = 6
        image.save(source / f"image {index}.jpg", exif=exif)
    records = inventory(source)
    output = tmp_path / "prepared"
    output.mkdir()
    result = prepare(source, records, output, True)
    mapping = json.loads(Path(result["image_map"]).read_text())
    assert len(mapping) == 3
    assert mapping[0]["prepared_size"] == [80, 120]
    assert inventory(source) == records
    with Image.open(Path(result["images"]) / mapping[0]["name"]) as image:
        assert image.getexif()[274] == 1


def test_archive_traversal_rejected(tmp_path):
    with pytest.raises(RuntimeError):
        validate_archive_path(tmp_path, "../../escape.txt")


def test_mpo_primary_frame_is_lossless_rotated_and_mapped(tmp_path):
    source, work = tmp_path / "photos", tmp_path / "work"
    source.mkdir()
    work.mkdir()
    exif = Image.Exif()
    exif[274] = 6
    exif[272] = "Camera"
    for i, suffix in enumerate((".JPG", ".mpo", ".jpeg")):
        primary = Image.new("RGB", (120, 80), (200, 20 * i, 10))
        primary.save(
            source / f"{i}{suffix}",
            format="MPO",
            save_all=True,
            exif=exif,
            append_images=[Image.new("RGB", (120, 80), "blue")],
        )
    records = inventory(source)
    result = prepare(source, records, work, True)
    mapping = json.loads(Path(result["image_map"]).read_text())
    assert len(mapping) == 3
    for record in mapping:
        assert record["format"] == "MPO"
        assert record["selected_frame"] == 0 and record["frame_count"] == 2
        with (
            Image.open(source / record["source"]) as original,
            Image.open(Path(result["images"]) / record["name"]) as copy,
        ):
            assert copy.size == (80, 120)
            assert copy.format == "PNG"
            assert copy.getexif()[274] == 1 and copy.getexif()[272] == "Camera"
            assert copy.tobytes() == original.transpose(Image.Transpose.ROTATE_270).tobytes()
    assert inventory(source) == records


def test_other_multiframe_formats_remain_rejected(tmp_path):
    Image.new("RGB", (64, 64), "red").save(
        tmp_path / "frames.tiff", save_all=True, append_images=[Image.new("RGB", (64, 64), "blue")]
    )
    with pytest.raises(ValueError, match="single-frame"):
        inventory(tmp_path)


def test_duplicate_photos_fail_with_source_names(tmp_path):
    original = tmp_path / "original.png"
    Image.new("RGB", (64, 64), (20, 80, 120)).save(original)
    shutil.copy2(original, tmp_path / "copy.png")
    shutil.copy2(original, tmp_path / "third.png")
    with pytest.raises(ValueError, match="Duplicate photographs") as error:
        inventory(tmp_path)
    assert "original.png" in str(error.value)
    assert "copy.png" in str(error.value)
