"""Read OpenMVS console progress and native log files without blocking the child."""

import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil

_PROGRESS = re.compile(
    r"(?P<phase>[A-Za-z][\w -]{0,80}?)\s+(?P<count>\d{1,12})\s+"
    r"\((?P<percent>\d{1,3}(?:\.\d+)?)%,\s*[^,)]*(?:,\s*ETA\s+(?P<eta>[^)]+))?\)"
)
_TIME = re.compile(r"(\d+(?:\.\d+)?)(ms|d|h|m|s)")
_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 0.001}
_SELECTED = re.compile(r"Selecting images for dense reconstruction completed: (\d+) images")
_DEPTH = re.compile(r"Depth-map for image\s+(\d+) (?:with image\s+\d+ )?estimated")
_ITERATION = re.compile(r"\s(\d+)\. f:\s")


def parse_progress(line):
    # OpenMVS reports a percentage per pass, e.g. "Processed iterations 5 (25%, 2s, ETA 6s)".
    match = _PROGRESS.search(line)
    if not match:
        return None
    percent = float(match["percent"])
    if not 0 <= percent <= 100:
        return None
    parts = _TIME.findall(match["eta"] or "")
    eta = sum(float(value) * _SECONDS[unit] for value, unit in parts)
    return {
        "phase": match["phase"].strip(),
        "completed": int(match["count"]),
        "percent": percent,
        "eta_seconds": round(eta, 3) if eta or percent == 100 else None,
    }


def check_disk(folder, minimum_gb):
    free = shutil.disk_usage(folder).free
    if free < minimum_gb * 1024**3:
        raise RuntimeError(f"Free disk space below --min-free-disk-gb {minimum_gb}: {folder}")
    return round(free / 1024**3, 2)


class ProcessMonitor:
    def __init__(self, pid, folder, stage, previous_logs, memory_limit_mb, min_free_disk_gb):
        self.folder = Path(folder)
        self.previous_logs = previous_logs
        self.memory_limit_mb = memory_limit_mb
        self.min_free_disk_gb = min_free_disk_gb
        self.started = self.last_activity = time.monotonic()
        self.offsets = {}
        self.fragments = {}
        self.depth_views = set()
        self.depth_count = None
        self.console_progress = False
        self.state = {
            "stage": stage,
            "pid": pid,
            "phase": None,
            "percent": None,
            "eta_seconds": None,
            "completed": None,
            "peak_rss_mb": 0,
        }
        try:
            self.process = psutil.Process(pid)
            self.process.cpu_percent()
        except psutil.NoSuchProcess:
            self.process = None
        except psutil.AccessDenied as error:
            if memory_limit_mb:
                raise RuntimeError("Cannot monitor the requested memory limit") from error
            self.process = None

    def _parse_line(self, line):
        self.state["last_log"] = line[-300:]
        progress = parse_progress(line)
        if progress:
            self.console_progress = True
            self.state.update(progress)
            return
        if match := _SELECTED.search(line):
            self.depth_count = int(match[1])
        # Some builds only write native per-image / per-iteration messages.
        # Image identifiers can arrive out of order and recur in later passes.
        if not self.console_progress and self.depth_count and (match := _DEPTH.search(line)):
            if len(self.depth_views) == self.depth_count:
                self.depth_views.clear()
            self.depth_views.add(int(match[1]))
            self.state.update(
                phase="Estimated depth-maps",
                completed=len(self.depth_views),
                percent=round(100 * len(self.depth_views) / self.depth_count, 2),
                eta_seconds=None,
            )
        elif not self.console_progress and (match := _ITERATION.search(line)):
            self.state.update(
                phase="Processed iterations",
                completed=int(match[1]),
                percent=None,
                eta_seconds=None,
            )
        elif " completed:" in line or "Mesh subdivided:" in line:
            phase = line.rsplit("]", 1)[-1].split(":", 1)[0].strip()
            self.state.update(phase=phase, completed=None, percent=None, eta_seconds=None)

    def _read_logs(self, now):
        for path in sorted(set(self.folder.glob("*.log")) - self.previous_logs):
            try:
                with path.open("rb") as stream:
                    offset = self.offsets.get(path, 0)
                    size = path.stat().st_size
                    if size < offset or size - offset > 262144:
                        offset = max(0, size - 262144)
                        self.fragments.pop(path, None)
                    stream.seek(offset)
                    chunk = stream.read(262144)
                    self.offsets[path] = stream.tell()
            except OSError:
                # Some Windows builds hold exclusive access while writing their log.
                continue
            if not chunk:
                continue
            self.last_activity = now
            data = self.fragments.get(path, b"") + chunk
            lines = re.split(rb"[\r\n]", data)
            self.fragments[path] = lines[-1][-1024:]
            for raw in lines[:-1]:
                line = raw[-1024:].decode("utf-8", errors="replace").strip()
                if not line or line.startswith('["'):
                    continue
                self._parse_line(line)
            # The console prints a leading carriage return and flushes before the next update.
            tail = self.fragments[path].decode("utf-8", errors="replace").strip()
            if parse_progress(tail):
                self._parse_line(tail)
                self.fragments[path] = b""

    def sample(self, status):
        now = time.monotonic()
        state = self.state
        state.update(
            status=status,
            updated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            elapsed_seconds=round(now - self.started, 1),
        )
        if state["stage"]:
            self._read_logs(now)
            state["quiet_seconds"] = round(now - self.last_activity, 1)
        if status != "running":
            state["eta_seconds"] = 0 if status == "complete" else None
            if status == "complete":
                state["percent"] = 100
            return
        state["free_disk_gb"] = check_disk(self.folder, self.min_free_disk_gb)
        state["available_memory_mb"] = psutil.virtual_memory().available // 1024**2
        if self.process is not None:
            try:
                rss = self.process.memory_info().rss
                state["cpu_percent"] = self.process.cpu_percent()
            except psutil.NoSuchProcess:
                return
            except psutil.AccessDenied as error:
                if self.memory_limit_mb:
                    raise RuntimeError("Cannot monitor the requested memory limit") from error
                return
            state["rss_mb"] = round(rss / 1024**2, 1)
            state["peak_rss_mb"] = max(state["peak_rss_mb"], state["rss_mb"])
            if self.memory_limit_mb and rss > self.memory_limit_mb * 1024**2:
                raise RuntimeError(
                    f"Child process RSS {state['rss_mb']} MiB exceeds "
                    f"--memory-limit-mb {self.memory_limit_mb}"
                )
