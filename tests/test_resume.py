import json
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from reconstruction import pipeline
from reconstruction.cli import parser, run_config
from reconstruction.config import Config
from reconstruction.engine import PROGRAMS
from reconstruction.workspace import Workspace, workspace_lock, write_json


@pytest.fixture
def simulated_run(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    for index in range(3):
        Image.new("RGB", (64, 64), (index * 60, 10, 20)).save(images / f"{index}.png")
    config = Config(images, tmp_path / "output", backend="cpu")
    engines = {name: {"sha256": name, "cuda_option": False} for name in PROGRAMS}
    monkeypatch.setattr(
        pipeline, "preflight", lambda *_: ({"backend": "cpu"}, "cpu", Path("engine"), engines)
    )
    calls = []

    def execute(workspace, config, *_):
        for name in config.stage_settings("cpu", "cpu", engines):

            def action(folder, name=name):
                calls.append(name)
                (folder / "result.bin").write_bytes(name.encode())
                return {"folder": str(folder)}

            workspace.stage(name, action)
        report = {"status": "complete", "outputs": {"example": "result"}}
        write_json(workspace.root / "report.json", report)
        return report

    monkeypatch.setattr(pipeline, "execute", execute)
    return config, calls, engines


def manifest(config):
    return json.loads((config.output / "manifest.json").read_text(encoding="utf-8"))


def test_resume_requires_existing_run_before_processing(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    output = tmp_path / "new-run"
    monkeypatch.setattr(pipeline, "inventory", lambda *_: pytest.fail("read photos"))
    with pytest.raises(ValueError, match="existing manifest"):
        pipeline.run(Config(images, output, resume=True))
    assert output.exists() is False
    with workspace_lock(output), pytest.raises(ValueError, match="existing manifest"):
        Workspace(output, {}, True)
    assert (output / "manifest.json").exists() is False


def test_integrity_failure_replaces_success_report(simulated_run):
    config, calls, _ = simulated_run
    pipeline.run(config)
    artifact = next(config.output.rglob("result.bin"))
    artifact.write_bytes(b"changed")
    calls.clear()
    with pytest.raises(RuntimeError, match="Completed artifact changed"):
        pipeline.run(replace(config, resume=True))
    report = json.loads((config.output / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["stage"] in manifest(config)["stages"]
    assert "outputs" not in report
    assert manifest(config)["last_successful_report"]["status"] == "complete"
    assert calls == []


def test_depth_resize_reuses_camera_solution_and_keeps_old_results(simulated_run):
    config, calls, _ = simulated_run
    pipeline.run(config)
    original = manifest(config)
    calls.clear()
    pipeline.run(replace(config, resume=True, dense_size=1000))
    updated = manifest(config)
    assert calls == [
        "08_depth",
        "09_mesh",
        "10_refine",
        "10_texture_mesh",
        "11_texture",
        "12_export",
    ]
    for name in ("02_features", "03_matching", "05_sfm", "07_mvs_import"):
        assert updated["stages"][name] == original["stages"][name]
    assert updated["stages"]["08_depth"]["folder"] != original["stages"]["08_depth"]["folder"]
    old_depth = config.output / original["stages"]["08_depth"]["folder"] / "result.bin"
    assert old_depth.read_bytes() == b"08_depth"
    assert updated["history"][-1]["signature"] == original["signature"]
    assert updated["history"][-1]["report"]["status"] == "complete"


def test_resource_changes_reuse_completed_stages(simulated_run):
    config, calls, _ = simulated_run
    pipeline.run(config)
    original = manifest(config)["stages"]
    calls.clear()
    pipeline.run(
        replace(
            config,
            resume=True,
            threads=2,
            tile_size=16,
            descriptor_cache_mb=0,
            memory_limit_mb=8192,
            min_free_disk_gb=5,
        )
    )
    assert calls == []
    assert manifest(config)["stages"] == original


def test_engine_change_restarts_its_first_consumer(simulated_run):
    config, calls, engines = simulated_run
    pipeline.run(config)
    calls.clear()
    engines["TextureMesh"]["sha256"] = "replacement engine"
    pipeline.run(replace(config, resume=True))
    assert calls == ["11_texture", "12_export"]


def test_resume_texture_overrides_preserve_previous_capture_settings(simulated_run):
    config, calls, _ = simulated_run
    original = replace(
        config,
        quality="ultra",
        dense_size=2600,
        pairing="hybrid",
        single_camera=True,
        ring_size=12,
        threads=4,
        memory_limit_mb=8192,
    )
    pipeline.run(original)
    before = manifest(config)

    def resume(*options):
        arguments = vars(
            parser().parse_args(
                [
                    "run",
                    "--images",
                    str(config.images),
                    "--output",
                    str(config.output),
                    "--resume",
                    *options,
                ]
            )
        )
        arguments.pop("command")
        calls.clear()
        resumed = run_config(arguments)
        pipeline.run(resumed)
        return resumed

    changed = resume("--max-faces", "2000000", "--restart-from", "texture")
    assert changed == replace(original, resume=True, restart_from="texture", max_faces=2_000_000)
    assert calls == ["10_texture_mesh", "11_texture", "12_export"]
    reduced = manifest(config)["stages"]["10_texture_mesh"]
    changed = resume(
        "--texture-size=4096", "--texture-resolution-level", "1", "--seam-leveling", "both"
    )
    assert changed.max_faces == 2_000_000
    assert calls == ["11_texture", "12_export"]
    assert manifest(config)["stages"]["10_texture_mesh"] == reduced
    resume("--texture-size", "4096")
    assert calls == []
    resume("--max-faces", "0")
    assert calls == ["10_texture_mesh", "11_texture", "12_export"]
    assert manifest(config)["stages"]["10_refine"] == before["stages"]["10_refine"]
    resume("--no-single-camera")
    assert calls[0] == "01_images"


@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("had_attempt", [False, True])
def test_pre_upgrade_refinement_can_resume_at_texture(simulated_run, schema, had_attempt):
    config, calls, _ = simulated_run
    pipeline.run(config)
    previous = manifest(config)
    previous["schema"] = schema
    previous["stages"].pop("10_texture_mesh")
    previous["stages"].pop("12_export")
    if had_attempt:
        previous["stages"]["11_texture"]["status"] = "failed"
    else:
        previous["stages"].pop("11_texture")
    previous["stage_settings"].pop("10_texture_mesh")
    for key in ("texture_resolution_level", "seam_leveling"):
        previous["stage_settings"]["11_texture"].pop(key)
    for key in (
        "max_faces",
        "texture_size",
        "texture_resolution_level",
        "seam_leveling",
        "memory_limit_mb",
        "min_free_disk_gb",
    ):
        previous["signature"]["config"].pop(key)
    if schema == 1:
        previous.pop("stage_settings")
    write_json(config.output / "manifest.json", previous)
    calls.clear()
    pipeline.run(replace(config, resume=True, restart_from="texture", max_faces=2_000_000))
    assert calls == ["10_texture_mesh", "11_texture", "12_export"]
    assert manifest(config)["stages"]["10_refine"] == previous["stages"]["10_refine"]


@pytest.mark.parametrize("schema", [1, 2])
def test_upgrading_completed_legacy_bake_preserves_full_resolution(simulated_run, schema):
    config, calls, _ = simulated_run
    config = replace(config, quality="preview")
    pipeline.run(config)
    saved = manifest(config)
    saved["schema"] = schema
    saved["stages"].pop("10_texture_mesh")
    saved["stage_settings"].pop("10_texture_mesh")
    if schema == 1:
        saved.pop("stage_settings")
    else:
        for key in ("texture_resolution_level", "seam_leveling"):
            saved["stage_settings"]["11_texture"].pop(key)
    for key in (
        "max_faces",
        "texture_size",
        "texture_resolution_level",
        "seam_leveling",
        "memory_limit_mb",
        "min_free_disk_gb",
        "descriptor_cache_mb",
    ):
        saved["signature"]["config"].pop(key)
    write_json(config.output / "manifest.json", saved)
    calls.clear()
    resumed = run_config({"images": config.images, "output": config.output, "resume": True})
    assert resumed.max_faces == 0 and resumed.texture_resolution_level == 0
    pipeline.run(resumed)
    assert calls == ["10_texture_mesh"]
    assert manifest(config)["stages"]["11_texture"] == saved["stages"]["11_texture"]


def test_explicit_restart_includes_earlier_parameter_changes(simulated_run):
    config, calls, _ = simulated_run
    pipeline.run(config)
    calls.clear()
    pipeline.run(replace(config, resume=True, ratio=0.7, restart_from="texture"))
    assert calls[0] == "03_matching"
    assert calls[-1] == "12_export"


def test_changed_inputs_preserve_existing_run(simulated_run):
    config, _, _ = simulated_run
    pipeline.run(config)
    original = manifest(config)
    Image.new("RGB", (64, 64), (200, 200, 200)).save(config.images / "0.png")
    with pytest.raises(ValueError, match="Inputs"):
        pipeline.run(replace(config, resume=True))
    assert manifest(config) == original


def test_legacy_manifest_accepts_resource_changes_when_recording_stage_settings(simulated_run):
    config, calls, _ = simulated_run
    pipeline.run(config)
    original = manifest(config)
    original.pop("stage_settings")
    original["schema"] = 1
    write_json(config.output / "manifest.json", original)
    calls.clear()
    with pytest.raises(ValueError, match="original parameters"):
        pipeline.run(replace(config, resume=True, dense_size=1000))
    pipeline.run(replace(config, resume=True, threads=2, tile_size=16))
    assert calls == []
    assert manifest(config)["stages"] == original["stages"]
    assert manifest(config)["schema"] == 2


def test_preflight_failure_updates_report_and_preserves_success(simulated_run, monkeypatch):
    config, _, _ = simulated_run
    pipeline.run(config)
    original = manifest(config)

    def fail(*_):
        raise RuntimeError("GPU probe failed")

    monkeypatch.setattr(pipeline, "preflight", fail)
    with pytest.raises(RuntimeError, match="GPU probe failed"):
        pipeline.run(replace(config, resume=True))
    report = json.loads((config.output / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["stage"] == "preflight"
    assert report["last_successful_report"]["status"] == "complete"
    assert manifest(config) == original


def test_ring_change_keeps_features_and_replans_matching(simulated_run):
    config, calls, _ = simulated_run
    pipeline.run(config)
    calls.clear()
    pipeline.run(replace(config, resume=True, ring_size=32))
    assert calls[0] == "03_matching"
    with pytest.raises(ValueError, match="ring-size"):
        replace(config, pairing="sequential", ring_size=32).validate()


def test_verified_gaps_expand_matching_once_before_mapping(tmp_path, monkeypatch):
    config = Config(tmp_path / "images", tmp_path / "run", backend="cpu")
    config.output.mkdir()
    workspace = Workspace(config.output, {}, False)
    gaps = {"weak": [1], "components": [0, 0, 0]}
    attempts = []

    def worker(action, request, _folder):
        if action == "features":
            return {"database": "features.db"}
        if action == "matching":
            attempts.append(request["gaps"])
            return {"database": "matches.db"}
        if action == "verification":
            return {"gaps": gaps if len(attempts) == 1 else None}
        assert action == "sfm"
        raise RuntimeError("mapping reached")

    monkeypatch.setattr(pipeline, "prepare", lambda *_: {"images": "images"})
    monkeypatch.setattr(pipeline, "worker", worker)
    with pytest.raises(RuntimeError, match="mapping reached"):
        pipeline.execute(workspace, config, config.images, [], {"backend": "cpu"}, "cpu", None, {})
    assert attempts == [None, gaps]
    assert workspace.manifest["history"][-1]["restart_from"] == "03_matching"
