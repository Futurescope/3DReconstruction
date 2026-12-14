"""Durable per-pair matches, independent of the selected set and stage attempts."""

import hashlib
import json
import logging
import re
import shutil
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap

from reconstruction.engine import sha256

LOG = logging.getLogger(__name__)
MIN_MATCHES = 15
MATCH_OPTIONS = ("backend", "gpu_index", "ratio", "max_distance")
LEGACY_LINE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} (\S+) <-> (\S+): (\d+) matches$")


def _digest(first, second, count, data):
    digest = hashlib.sha256(f"{first}/{second}/{count}/".encode())
    digest.update(data)
    return digest.digest()


class PairCheckpoints:
    def __init__(self, folder, spec):
        identity = {
            "format": 1,
            "features": sha256(spec["database"]),
            **{key: spec[key] for key in MATCH_OPTIONS},
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.path = folder.parent / f"pairs-{key}.sqlite3"
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS pairs (a INTEGER, b INTEGER, n INTEGER, "
            "data BLOB, digest BLOB, PRIMARY KEY (a,b)) WITHOUT ROWID"
        )

    def close(self):
        self.db.close()

    def accepted_pairs(self, images):
        # Hybrid retrieval can retain already discovered links for free. The
        # caller still validates each stored payload before writing the new DB.
        indices = {image.image_id: i for i, image in enumerate(images)}
        for a, b in self.db.execute("SELECT a,b FROM pairs WHERE n>=?", (MIN_MATCHES,)):
            if a in indices and b in indices and indices[a] < indices[b]:
                yield indices[a], indices[b]

    def get(self, a, b):
        row = self.db.execute(
            "SELECT n,data,digest FROM pairs WHERE a=? AND b=?", (a, b)
        ).fetchone()
        if row is None:
            return None
        n, data, digest = row
        size = 8 * n if n >= MIN_MATCHES else 0
        if len(data) != size or digest != _digest(a, b, n, data):
            LOG.warning("Damaged checkpoint for images %d and %d. Recomputing.", a, b)
            return None
        return n, np.frombuffer(data, dtype="<u4").reshape(-1, 2)

    def put(self, a, b, n, matches):
        data = np.asarray(matches, dtype="<u4").tobytes() if n >= MIN_MATCHES else b""
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO pairs VALUES (?, ?, ?, ?, ?)",
                (a, b, n, data, _digest(a, b, n, data)),
            )

    def import_legacy(self, folder, spec, images):
        """Recover the old worker's flushed decisions, including below-threshold pairs."""
        if self.db.execute("PRAGMA user_version").fetchone()[0]:
            return
        by_name = {image.name: image.image_id for image in images}
        for request in folder.parent.glob("*/request.json"):
            old = request.parent
            log = old / "process.log"
            if old == folder or not log.is_file() or not (old / "matches.db").is_file():
                continue
            try:
                previous = json.loads(request.read_text(encoding="utf-8"))
                if previous.get("action") != "matching" or "checkpoint_format" in previous:
                    continue
                if any(previous.get(k) != spec[k] for k in ("database", *MATCH_OPTIONS)):
                    continue
                self._read_legacy(old, log, by_name)
            except (OSError, ValueError, RuntimeError) as error:
                LOG.warning("Could not import previous attempt %s: %s", old, error)
        self.db.execute("PRAGMA user_version=1")

    def _read_legacy(self, old, log, by_name):
        # Recover any pending SQLite transactions on a copy, never the old attempt.
        with TemporaryDirectory(dir=self.path.parent) as temporary:
            snapshot = Path(temporary) / "matches.db"
            for name in ("matches.db", "matches.db-wal", "matches.db-journal"):
                if (old / name).is_file():
                    shutil.copyfile(old / name, snapshot.parent / name)
            with (
                pycolmap.Database.open(str(snapshot)) as db,
                log.open(encoding="utf-8", errors="replace") as stream,
            ):
                imported = 0
                for line in stream:
                    match = LEGACY_LINE.fullmatch(line.rstrip("\r\n"))
                    if match is None:
                        continue
                    left, right, count = match.groups()
                    if left not in by_name or right not in by_name or left >= right:
                        continue
                    a, b = by_name[left], by_name[right]
                    n = int(count)
                    matches = None
                    if n >= MIN_MATCHES:
                        if not db.exists_matches(a, b):
                            continue
                        matches = db.read_matches(a, b)
                        if len(matches) != n:
                            continue
                    self.put(a, b, n, matches)
                    imported += 1
                LOG.info("Imported %d matching decisions from %s", imported, old)
