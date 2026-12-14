import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reconstruction import progress, workspace
from reconstruction.progress import ProcessMonitor, parse_progress


@pytest.fixture
def process(monkeypatch):
    child = Mock(pid=42)
    child.wait.return_value = 0
    child.memory_info.return_value = SimpleNamespace(rss=100 * 1024**2)
    child.cpu_percent.return_value = 30.0
    monkeypatch.setattr(progress.psutil, "Process", lambda pid: child)
    monkeypatch.setattr(
        progress.psutil, "virtual_memory", lambda: SimpleNamespace(available=8192 * 1024**2)
    )
    monkeypatch.setattr(progress.shutil, "disk_usage", lambda _: SimpleNamespace(free=30 * 1024**3))
    monkeypatch.setattr(workspace.subprocess, "Popen", Mock(return_value=child))
    return child


def test_openmvs_per_pass_progress_and_unknown_eta():
    assert parse_progress("Estimated depth-maps 15 (15.15%, 3m, ETA 1h3m2s500ms)...") == {
        "phase": "Estimated depth-maps",
        "percent": 15.15,
        "completed": 15,
        "eta_seconds": 3782.5,
    }
    assert parse_progress("Initialized views 1 (0.20%, 2s, ETA 0ms)...")["eta_seconds"] is None
    assert parse_progress("Processed iterations 45 (100%, 36s)")["eta_seconds"] == 0
    assert parse_progress("Mesh subdivided: 204007/407791 -> 204140/408045 vertices/faces") is None
    assert parse_progress("geometry 10 (158%, 2s)") is None


def test_console_and_native_logs_are_followed_incrementally(tmp_path, process):
    console = tmp_path / "process.log"
    native = tmp_path / "TextureMesh-001.log"
    monitor = ProcessMonitor(42, tmp_path, "11_texture", set(), 0, 0)
    console.write_bytes(b"\rInitialized views 1 (1.00%, 1s, ETA 1m39s)...\rInitialized vi")
    monitor.sample("running")
    assert monitor.state["phase"] == "Initialized views"
    assert monitor.state["percent"] == 1
    with console.open("ab") as stream:
        stream.write(b"ews 5 (5.00%, 5s, ETA 1m35s)...")
    monitor.sample("running")
    assert monitor.state["completed"] == 5
    assert monitor.state["eta_seconds"] == 95
    assert monitor.state["rss_mb"] == 100
    assert monitor.state["available_memory_mb"] == 8192
    assert monitor.state["free_disk_gb"] == 30
    native.write_text(
        "11:20:15 [ScnTxtr ] Assigning the best view to each face completed: 8 faces\n"
    )
    monitor.sample("running")
    assert monitor.state["phase"] == "Assigning the best view to each face completed"
    assert monitor.state["percent"] is None and monitor.state["eta_seconds"] is None
    monitor.sample("running")
    assert monitor.state["percent"] is None


def test_mock_native_process_finishes_with_progress(tmp_path, process):
    def wait(*, timeout):
        if process.wait.call_count == 1:
            (tmp_path / "RefineMesh-1.log").write_bytes(
                b"\rProcessed iterations 4 (20.00%, 2s, ETA 8s)..."
            )
            raise subprocess.TimeoutExpired("mock", timeout)
        running = json.loads((tmp_path / "progress.json").read_text())
        assert running["status"] == "running"
        assert running["phase"] == "Processed iterations" and running["percent"] == 20
        return 0

    process.wait.side_effect = wait
    log = tmp_path / "process.log"
    workspace.run_logged(["mock"], tmp_path, log, stage="10_refine", threads=3)
    result = json.loads((tmp_path / "progress.json").read_text())
    assert result["status"] == "complete" and result["percent"] == 100
    assert "Processed iterations" in log.read_text()
    environment = workspace.subprocess.Popen.call_args.kwargs["env"]
    assert environment["OMP_NUM_THREADS"] == environment["OPENBLAS_NUM_THREADS"] == "3"
    process.terminate.assert_not_called()


def test_native_depth_counts_views_by_pass_not_image_index(tmp_path, process):
    native = tmp_path / "DensifyPointCloud-1.log"
    monitor = ProcessMonitor(42, tmp_path, "08_depth", set(), 0, 0)
    native.write_text("Selecting images for dense reconstruction completed: 2 images (5ms)\n")
    for view, expected in [(19, 50), (4, 100), (4, 50)]:
        with native.open("a") as stream:
            stream.write(f"Depth-map for image {view:3} estimated using  5 images: 3200x2000\n")
        monitor.sample("running")
        assert monitor.state["percent"] == expected
        assert monitor.state["eta_seconds"] is None


def test_memory_limit_terminates_only_current_child_and_keeps_failure(tmp_path, process):
    with pytest.raises(RuntimeError, match="memory-limit-mb"):
        workspace.run_logged(
            ["mock"], tmp_path, tmp_path / "process.log", stage="08_depth", memory_limit_mb=90
        )
    process.terminate.assert_called_once()
    state = json.loads((tmp_path / "progress.json").read_text())
    assert state["stage"] == "08_depth" and state["status"] == "failed"
    assert "memory-limit-mb" in state["error"] and state["peak_rss_mb"] == 100


def test_disk_reserve_checked_before_start(tmp_path, process):
    with pytest.raises(RuntimeError, match="min-free-disk-gb"):
        workspace.run_logged(
            ["mock"], tmp_path, tmp_path / "process.log", stage="08_depth", min_free_disk_gb=31
        )
    workspace.subprocess.Popen.assert_not_called()


def test_nonzero_exit_has_no_fake_completion(tmp_path, process):
    process.wait.return_value = 2
    with pytest.raises(RuntimeError, match="exit 2"):
        workspace.run_logged(["mock"], tmp_path, tmp_path / "process.log", stage="11_texture")
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "failed"


def test_failed_artifact_check_replaces_successful_process_progress(tmp_path, process):
    run = workspace.Workspace(tmp_path, {}, False)

    def invalid_result(folder):
        workspace.run_logged(["mock"], folder, folder / "process.log", stage="10_texture_mesh")
        raise RuntimeError("Mesh exceeds face limit")

    with pytest.raises(RuntimeError, match="face limit"):
        run.stage("10_texture_mesh", invalid_result)
    progress_file = next(tmp_path.rglob("progress.json"))
    state = json.loads(progress_file.read_text())
    assert state["status"] == "failed" and state["percent"] is None
    assert "face limit" in state["error"]


def test_worker_resource_monitor_leaves_matching_progress_owned_by_worker(tmp_path, process):
    state = tmp_path / "progress.json"
    state.write_text('{"completed": 7}')
    workspace.run_logged(["mock"], tmp_path, tmp_path / "process.log", memory_limit_mb=300)
    assert json.loads(state.read_text()) == {"completed": 7}
