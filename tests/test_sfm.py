from pathlib import Path

import pytest

from reconstruction import sfm


def test_mapper_database_writes_are_isolated(tmp_path, monkeypatch):
    verified = tmp_path / "verified.db"
    verified.write_bytes(b"verified checkpoint")
    folder = tmp_path / "mapping"
    folder.mkdir()

    def mapper(database, *_args, **_kwargs):
        Path(database).write_bytes(b"mapper changed camera metadata")
        return {}

    monkeypatch.setattr(sfm.pycolmap, "incremental_mapping", mapper)
    with pytest.raises(RuntimeError, match="Camera reconstruction failed"):
        sfm.reconstruct({"database": str(verified), "images": "images", "threads": 1}, folder)
    assert verified.read_bytes() == b"verified checkpoint"
    assert (folder / "mapping.db").read_bytes() == b"mapper changed camera metadata"
