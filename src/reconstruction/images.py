import shutil
from pathlib import Path

from PIL import Image, ImageOps

from reconstruction.engine import sha256
from reconstruction.workspace import write_json

EXTENSIONS = {".jpg", ".jpeg", ".mpo", ".png", ".tif", ".tiff", ".webp"}


def inventory(folder):
    folder = Path(folder).resolve()
    result = []
    hashes = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            with Image.open(path) as image:
                frames = getattr(image, "n_frames", 1)
                metadata = {}
                if image.format == "MPO":
                    image.seek(0)
                    metadata = {"format": "MPO", "frame_count": frames, "selected_frame": 0}
                elif frames != 1:
                    raise ValueError(f"Use a single-frame image: {path}")
                if min(image.size) < 64:
                    raise ValueError(f"Image is too small: {path}")
                width, height = image.size
                image.verify()
            digest = sha256(path)
            if digest in hashes:
                raise ValueError(
                    f"Duplicate photographs: {hashes[digest]} and {path.relative_to(folder)}. "
                    "Supply distinct overlapping views."
                )
            hashes[digest] = str(path.relative_to(folder))
            result.append(
                {
                    "source": str(path.relative_to(folder)),
                    "sha256": digest,
                    "width": width,
                    "height": height,
                    **metadata,
                }
            )
    if len(result) < 3:
        raise ValueError("Supply at least three overlapping photographs")
    return result


def prepare(folder, records, destination, single_camera):
    image_dir = destination / "images"
    image_dir.mkdir()
    mapped = []
    dimensions = set()
    for index, record in enumerate(records):
        source = folder / record["source"]
        if sha256(source) != record["sha256"]:
            raise RuntimeError(f"Input changed during reconstruction: {source}")
        with Image.open(source) as original:
            if "selected_frame" in record:
                original.seek(record["selected_frame"])
            orientation = original.getexif().get(274, 1)
            if original.format == "JPEG" and original.mode == "RGB" and orientation == 1:
                name = f"image_{index:06d}.jpg"
                shutil.copy2(source, image_dir / name)
                size = original.size
            else:
                image = ImageOps.exif_transpose(original).convert("RGB")
                name = f"image_{index:06d}.png"
                exif = image.getexif()
                exif[274] = 1
                image.save(image_dir / name, exif=exif.tobytes(), compress_level=1)
                size = image.size
        dimensions.add(size)
        mapped.append({**record, "name": name, "prepared_size": list(size)})
    if single_camera and len(dimensions) > 1:
        raise ValueError("--single-camera requires equal image dimensions after EXIF rotation")
    write_json(destination / "image-map.json", mapped)
    return {"images": str(image_dir), "image_map": str(destination / "image-map.json")}
