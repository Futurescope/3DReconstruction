import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from reconstruction.engine import download, sha256, validate_archive_path
from reconstruction.pipeline import cache_root
from reconstruction.workspace import write_json

REPOSITORY = "openMVG/ImageDataset_SceauxCastle"


def download_sample(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty sample destination")
    request = urllib.request.Request(
        f"https://api.github.com/repos/{REPOSITORY}/commits/master",
        headers={"User-Agent": "multiview-reconstruction"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        revision = json.load(response)["sha"]
    url = f"https://codeload.github.com/{REPOSITORY}/zip/{revision}"
    archive = cache_root() / "downloads" / f"sceaux-{revision}.zip"
    download(url, archive)
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as packed:
        for member in packed.infolist():
            parts = Path(member.filename).parts
            if len(parts) < 2 or member.is_dir():
                continue
            relative = Path(*parts[1:])
            validate_archive_path(output, str(relative))
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise RuntimeError("Sample archive links are unsupported")
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with packed.open(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
    write_json(
        output / "source.json",
        {
            "repository": f"https://github.com/{REPOSITORY}",
            "commit": revision,
            "archive_sha256": sha256(archive),
            "attribution": "Photographer: Copyright 2012 Pierre MOULON",
        },
    )
    return output / "images"
