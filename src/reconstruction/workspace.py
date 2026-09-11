import json
import logging
import os
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from reconstruction.engine import sha256

LOG = logging.getLogger(__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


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


class Workspace:
    def __init__(self, root, signature, resume):
        self.root = Path(root).resolve()
        self.path = self.root / "manifest.json"
        if self.path.exists():
            if not resume:
                raise ValueError("Output already contains a run; choose a new folder or --resume")
            self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
            if self.manifest["signature"] != signature:
                raise ValueError(
                    "Inputs, configuration or engines changed; choose a new output folder"
                )
        else:
            existing = [p for p in self.root.iterdir() if p.name != ".run.lock"]
            if existing:
                raise ValueError("Output must be empty for a new reconstruction")
            self.manifest = {"schema": 1, "signature": signature, "stages": {}}
            self.save()

    def save(self):
        write_json(self.path, self.manifest)

    def restart_from(self, name):
        stages = self.manifest["stages"]
        if name not in stages:
            raise ValueError(f"Stage has no previous attempt: {name}")
        replaced = {key: value for key, value in stages.items() if key >= name}
        history = {"restart_from": name, "stages": replaced}
        report = self.root / "report.json"
        if report.exists():
            history["report"] = json.loads(report.read_text(encoding="utf-8"))
        self.manifest.setdefault("history", []).append(history)
        for key in replaced:
            del stages[key]
        self.save()
        write_json(report, {"status": "in_progress", "restart_from": name})
        LOG.info("Restart from %s; previous attempts retained in manifest history", name)

    def stage(self, name, action):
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
            raise
        finally:
            record["seconds"] = round(time.monotonic() - start, 3)
            self.save()
        LOG.info("Completed %s in %.1fs", name, record["seconds"])
        return result


def run_logged(command, cwd, log_file):
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONUTF8"] = "1"
    previous_logs = set(Path(cwd).glob("*.log"))
    with log_file.open("w", encoding="utf-8") as output:
        output.write(json.dumps(command, ensure_ascii=False) + "\n")
        output.flush()
        child = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=environment,
        )
        try:
            while True:
                try:
                    code = child.wait(timeout=20)
                    break
                except subprocess.TimeoutExpired:
                    LOG.info("Running %s; log: %s", Path(command[0]).name, log_file)
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    native_logs = set(Path(cwd).glob("*.log")) - previous_logs - {log_file}
    with log_file.open("a", encoding="utf-8") as output:
        for native in sorted(native_logs):
            output.write(native.read_text(encoding="utf-8", errors="replace"))
    if code:
        with log_file.open("rb") as stream:
            stream.seek(max(0, log_file.stat().st_size - 6000))
            tail = stream.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Process failed (exit {code}). Log: {log_file}\n{tail}")
