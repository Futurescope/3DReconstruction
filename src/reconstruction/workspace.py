import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from reconstruction.engine import sha256
from reconstruction.progress import ProcessMonitor, check_disk

LOG = logging.getLogger(__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def record_failure(root, error, stage):
    report = Path(root) / "report.json"
    result = {
        "status": "failed",
        "stage": stage,
        "error": str(error) or type(error).__name__,
    }
    if report.is_file():
        previous = json.loads(report.read_text(encoding="utf-8"))
        successful = (
            previous
            if previous.get("status") == "complete"
            else (previous.get("last_successful_report"))
        )
        if successful:
            result["last_successful_report"] = successful
    write_json(report, result)


@contextmanager
def workspace_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".run.lock"
    # OS locks release automatically when the process exits, including crashes.
    with lock_path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another reconstruction owns {root}") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def saved_config(manifest):
    """Resolve defaults from an existing run without mutating its history."""
    config = manifest.get("signature", {}).get("config")
    if not isinstance(config, dict):
        raise ValueError("Missing run configuration in manifest.json")
    texture = manifest["stages"].get("11_texture", {})
    if "max_faces" not in config and texture.get("status") == "complete":
        # Older successful bakes always used the full mesh and original image size.
        return {"max_faces": 0, "texture_resolution_level": 0, "seam_leveling": "none", **config}
    return config


def _resume_changes(manifest, signature, stage_settings):
    previous = manifest["signature"]
    prior = manifest.get("stage_settings")
    incompatible = (
        "Run settings changed; resume with the original parameters or choose a new output folder"
    )
    if stage_settings is None:
        if previous != signature:
            raise ValueError(incompatible)
        return []
    if prior is None:
        # Schema 1 has no per-stage settings. Permit only changes known to
        # leave the full-resolution mesh and all its inputs untouched.
        if previous == signature:
            return []
        if "config" not in previous or "config" not in signature:
            raise ValueError(incompatible)
        downstream = {
            "max_faces": "10_texture_mesh",
            "texture_size": "11_texture",
            "texture_resolution_level": "11_texture",
            "seam_leveling": "11_texture",
        }
        adjustable = {
            "threads",
            "tile_size",
            "descriptor_cache_mb",
            "memory_limit_mb",
            "min_free_disk_gb",
            *downstream,
        }

        def fixed_settings(run):
            config = {k: v for k, v in run["config"].items() if k not in adjustable}
            return {**run, "config": config}

        if fixed_settings(previous) != fixed_settings(signature):
            raise ValueError(incompatible)
        old = saved_config(manifest)
        return [
            stage
            for key, stage in downstream.items()
            if old.get(key) != signature["config"].get(key)
        ]

    adjustable = {"config", "matching_backend", "dense_backend", "engines"}
    identity = {key: value for key, value in signature.items() if key not in adjustable}
    old_identity = {key: value for key, value in previous.items() if key not in adjustable}
    if identity != old_identity:
        raise ValueError("Inputs or project version changed; choose a new output folder")
    if "10_texture_mesh" not in prior and "11_texture" in prior and "09_mesh" in prior:
        prior = {
            **prior,
            "10_texture_mesh": {"max_faces": 0, "engine": prior["09_mesh"]["engine"]},
            "11_texture": {
                "texture_resolution_level": 0,
                "seam_leveling": "none",
                **prior["11_texture"],
            },
        }
    return [name for name, value in stage_settings.items() if prior.get(name) != value]


class Workspace:
    def __init__(self, root, signature, resume, stage_settings=None, restart_from=None):
        self.root = Path(root).resolve()
        self.path = self.root / "manifest.json"
        self.current_stage = None
        if self.path.exists():
            if not resume:
                raise ValueError("Output already contains a run; choose a new folder or --resume")
            self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
            changed = _resume_changes(self.manifest, signature, stage_settings)
            if restart_from:
                stages = self.manifest["stages"]
                ready_for_texture = (
                    restart_from == "11_texture"
                    and stages.get("10_refine", {}).get("status") == "complete"
                )
                if restart_from not in stages and not ready_for_texture:
                    raise ValueError(f"Stage has no previous attempt: {restart_from}")
                changed.append(restart_from)
            if changed:
                earliest = min(changed)
                if any(name >= earliest for name in self.manifest["stages"]):
                    self._archive_from(earliest)
        else:
            if resume:
                raise ValueError("--resume requires an existing manifest.json")
            existing = [p for p in self.root.iterdir() if p.name != ".run.lock"]
            if existing:
                raise ValueError("Output must be empty for a new reconstruction")
            self.manifest = {"schema": 1, "signature": signature, "stages": {}}
        self.manifest["signature"] = signature
        if stage_settings is not None:
            self.manifest.update(schema=2, stage_settings=stage_settings)
        self.save()

    def save(self):
        write_json(self.path, self.manifest)

    def restart_from(self, name):
        if name not in self.manifest["stages"]:
            raise ValueError(f"Stage has no previous attempt: {name}")
        self._archive_from(name)

    def _archive_from(self, name):
        stages = self.manifest["stages"]
        replaced = {key: value for key, value in stages.items() if key >= name}
        history = {
            "restart_from": name,
            "stages": replaced,
            "signature": self.manifest["signature"],
            "stage_settings": self.manifest.get("stage_settings"),
        }
        report = self.root / "report.json"
        if report.exists():
            history["report"] = json.loads(report.read_text(encoding="utf-8"))
        self.manifest.setdefault("history", []).append(history)
        for key in replaced:
            del stages[key]
        self.save()
        write_json(report, {"status": "in_progress", "restart_from": name})
        LOG.info("Restart from %s; previous attempts retained in manifest history", name)

    @contextmanager
    def execution(self):
        report = self.root / "report.json"
        if report.is_file():
            previous = json.loads(report.read_text(encoding="utf-8"))
            successful = (
                previous
                if previous.get("status") == "complete"
                else (previous.get("last_successful_report"))
            )
            if successful:
                self.manifest["last_successful_report"] = successful
                self.save()
        write_json(report, {"status": "in_progress"})
        try:
            yield
        except BaseException as error:
            record_failure(self.root, error, self.current_stage)
            raise

    def stage(self, name, action):
        self.current_stage = name
        previous = self.manifest["stages"].get(name)
        if previous and previous["status"] == "complete":
            for item in previous["artifacts"]:
                path = self.root / item["path"]
                if not path.is_file() or sha256(path) != item["sha256"]:
                    raise RuntimeError(
                        f"Completed artifact changed: {path}; use a new output folder"
                    )
            LOG.info("Resume: %s already complete", name)
            return previous["result"]
        attempt = self.root / "work" / name / uuid.uuid4().hex[:12]
        attempt.mkdir(parents=True)
        record = {"status": "running", "folder": str(attempt.relative_to(self.root))}
        self.manifest["stages"][name] = record
        self.save()
        start = time.monotonic()
        LOG.info("Starting %s", name)
        try:
            result = action(attempt)
            artifacts = [
                {"path": str(path.relative_to(self.root)), "sha256": sha256(path)}
                for path in sorted(attempt.rglob("*"))
                if path.is_file() and path.suffix.lower() != ".log"
            ]
            record.update(status="complete", result=result, artifacts=artifacts)
        except BaseException as error:
            record.update(status="failed", error=str(error))
            # A zero exit code still needs artifact validation before the stage succeeds.
            progress = attempt / "progress.json"
            if progress.is_file():
                try:
                    state = json.loads(progress.read_text(encoding="utf-8"))
                    if state.get("stage") == name and state.get("status") == "complete":
                        state.update(
                            status="failed", error=str(error), percent=None, eta_seconds=None
                        )
                        write_json(progress, state)
                except (ValueError, OSError) as progress_error:
                    LOG.warning("Could not update %s progress: %s", name, progress_error)
            raise
        finally:
            record["seconds"] = round(time.monotonic() - start, 3)
            self.save()
        LOG.info("Completed %s in %.1fs", name, record["seconds"])
        return result


def _log_heartbeat(cwd, command, log_file, monitor):
    if monitor and monitor.state["stage"]:
        state = monitor.state
        LOG.info(
            "%s %s | %.0fs elapsed | %s%% | ETA %ss | RSS %s MiB | %.0fs since log output",
            state["stage"],
            state["phase"] or Path(command[0]).stem,
            state["elapsed_seconds"],
            state["percent"] if state["percent"] is not None else "?",
            state["eta_seconds"] if state["eta_seconds"] is not None else "?",
            state.get("rss_mb", "?"),
            state["quiet_seconds"],
        )
        return
    progress = Path(cwd) / "progress.json"
    if progress.is_file():
        state = json.loads(progress.read_text(encoding="utf-8"))
        LOG.info(
            "Matching %d/%d pairs (%.1f%%), reused %d, accepted %d",
            state["completed"],
            state["total"],
            100 * state["completed"] / state["total"],
            state["reused"],
            state["matched"],
        )
    else:
        LOG.info("Running %s; log: %s", Path(command[0]).name, log_file)


def run_logged(
    command, cwd, log_file, *, stage=None, threads=0, memory_limit_mb=0, min_free_disk_gb=0
):
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONUTF8"] = "1"
    if threads:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[name] = str(threads)
    if min_free_disk_gb:
        check_disk(cwd, min_free_disk_gb)
    previous_logs = set(Path(cwd).glob("*.log"))
    monitor = None
    interval = 2 if memory_limit_mb or min_free_disk_gb else (5 if stage else 20)

    def update(status):
        if monitor:
            monitor.sample(status)
            if stage:
                try:
                    write_json(Path(cwd) / "progress.json", monitor.state)
                except OSError as error:
                    LOG.warning("Could not update %s progress: %s", stage, error)

    with log_file.open("w", encoding="utf-8") as output:
        output.write(json.dumps(command, ensure_ascii=False) + "\n")
        output.flush()
        child = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=environment,
            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0,
        )
        try:
            if stage or memory_limit_mb or min_free_disk_gb:
                monitor = ProcessMonitor(
                    child.pid, cwd, stage, previous_logs, memory_limit_mb, min_free_disk_gb
                )
                update("running")
            next_log = time.monotonic() + 20
            while True:
                try:
                    code = child.wait(timeout=interval)
                    break
                except subprocess.TimeoutExpired:
                    update("running")
                    if time.monotonic() >= next_log:
                        _log_heartbeat(cwd, command, log_file, monitor)
                        next_log = time.monotonic() + 20
            update("failed" if code else "complete")
        except BaseException as error:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            if monitor:
                monitor.state["error"] = str(error) or type(error).__name__
                update("interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
            raise
    native_logs = set(Path(cwd).glob("*.log")) - previous_logs - {log_file}
    with log_file.open("ab") as output:
        for native in sorted(native_logs):
            with native.open("rb") as stream:
                shutil.copyfileobj(stream, output)
    if code:
        with log_file.open("rb") as stream:
            stream.seek(max(0, log_file.stat().st_size - 6000))
            tail = stream.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Process failed (exit {code}). Log: {log_file}\n{tail}")
