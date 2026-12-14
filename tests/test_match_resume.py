import json
import shutil
import sqlite3
from contextlib import closing

import numpy as np
import pycolmap
import pytest

from reconstruction import matching, sfm
from reconstruction.engine import sha256


@pytest.fixture
def match_run(tmp_path, monkeypatch):
    root = tmp_path / "03_matching"
    root.mkdir()
    features = tmp_path / "features.db"
    with pycolmap.Database.open(str(features)) as db:
        camera = pycolmap.Camera.create(1, pycolmap.CameraModelId.PINHOLE, 500, 640, 480)
        camera_id = db.write_camera(camera)
        for index in range(4):
            image = pycolmap.Image(name=f"image_{index:06d}.jpg", camera_id=camera_id)
            image_id = db.write_image(image)
            db.write_descriptors(image_id, np.full((20, 128), index + 1, dtype=np.uint8))
    original = sha256(features)
    spec = {
        "database": str(features),
        "backend": "cpu",
        "gpu_index": 0,
        "cache": str(tmp_path),
        "tile_size": 32,
        "ratio": 0.8,
        "max_distance": 0.7,
        "pairing": "exhaustive",
        "overlap": 1,
    }
    calls = []

    class FakeMatcher:
        def __init__(self, *_):
            pass

        def match(self, *_):
            calls.append(1)
            if len(calls) == 3:
                raise KeyboardInterrupt()
            indices = np.arange(5 if len(calls) == 2 else 20, dtype=np.uint32)
            return np.column_stack([indices, indices])

    monkeypatch.setattr(matching, "initialize", lambda *_: None)
    monkeypatch.setattr(matching, "Matcher", FakeMatcher)

    def run(name, **changes):
        attempt = root / name
        attempt.mkdir()
        return sfm.match({**spec, **changes}, attempt)

    yield run, calls, spec, root
    assert sha256(features) == original


def test_restart_keeps_both_accepted_and_rejected_pairs(match_run):
    run, calls, _, root = match_run
    with pytest.raises(KeyboardInterrupt):
        run("interrupted")
    result = run("new", tile_size=64, descriptor_cache_mb=0)
    assert len(calls) == 7
    assert result["reused_pairs"] == 2
    assert result["matched_pairs"] == 5
    assert result["total_pairs"] == 6
    with pycolmap.Database.open(result["database"]) as db:
        assert db.num_matched_image_pairs() == 5
        assert db.exists_matches(1, 3) is False
    lines = (root / "new" / "pairs.txt").read_text().splitlines()
    assert len(lines) == len(set(lines)) == 5
    subset = run("sequential", pairing="sequential")
    assert subset["reused_pairs"] == subset["matched_pairs"] == 3
    assert len(calls) == 7
    assert run("new-threshold", ratio=0.7)["reused_pairs"] == 0
    assert len(calls) == 13


def test_hybrid_retains_previous_links_outside_the_new_shortlist(match_run, monkeypatch):
    run, calls, _, _ = match_run
    calls.extend([1, 1, 1])
    run("original", pairing="sequential")
    monkeypatch.setattr(sfm, "candidate_pairs", lambda *_: [(0, 3)])
    result = run("expanded", pairing="hybrid")
    assert result["reused_pairs"] == 3
    assert result["matched_pairs"] == 4


def test_legacy_attempt_imports_only_confirmed_pairs(match_run):
    run, calls, spec, root = match_run
    old = root / "old"
    old.mkdir()
    (old / "request.json").write_text(json.dumps({**spec, "action": "matching"}))
    (old / "process.log").write_text(
        "2026-09-16 20:30:51,665 image_000000.jpg <-> image_000001.jpg: 20 matches\n"
        "2026-09-16 20:30:52,665 image_000000.jpg <-> image_000002.jpg: 5 matches\n"
        "2026-09-16 20:30:53,665 image_000000.jpg <-> image_000003.jpg: 16 matches\n"
    )
    shutil.copy2(spec["database"], old / "matches.db")
    with pycolmap.Database.open(str(old / "matches.db")) as db:
        ids = np.arange(20, dtype=np.uint32)
        db.write_matches(1, 2, np.column_stack([ids, ids]))
    old_hash = sha256(old / "matches.db")
    calls.extend([1, 1, 1])
    result = run("new")
    assert result["reused_pairs"] == 2
    assert result["matched_pairs"] == 5
    assert sha256(old / "matches.db") == old_hash


def test_damaged_checkpoint_recomputes_only_that_pair(match_run):
    run, calls, _, root = match_run
    calls.extend([1, 1, 1])
    run("first")
    with closing(sqlite3.connect(next(root.glob("pairs-*.sqlite3")))) as db, db:
        db.execute("UPDATE pairs SET data=zeroblob(length(data)) WHERE a=1 AND b=2")
    calls_before = len(calls)
    result = run("retry")
    assert len(calls) == calls_before + 1
    assert result["reused_pairs"] == 5
    assert result["raw_matches"] == 120


def test_feature_change_uses_separate_checkpoints(match_run, tmp_path):
    run, calls, spec, _ = match_run
    calls.extend([1, 1, 1])
    run("first")
    other = tmp_path / "other.db"
    shutil.copy2(spec["database"], other)
    with pycolmap.Database.open(str(other)) as database:
        database.clear_descriptors()
        for i in range(1, 5):
            database.write_descriptors(i, np.full((20, 128), i + 10, dtype=np.uint8))
    assert run("other", database=str(other))["reused_pairs"] == 0
