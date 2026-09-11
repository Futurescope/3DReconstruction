import json
import logging
import shutil
from pathlib import Path

import pycolmap

from reconstruction.workspace import write_json

LOG = logging.getLogger(__name__)


def extract(spec, folder):
    database = folder / "features.db"
    options = pycolmap.FeatureExtractionOptions()
    options.max_image_size = spec["settings"]["feature_size"]
    options.num_threads = spec["threads"]
    options.sift.max_num_features = spec["settings"]["max_features"]
    options.sift.estimate_affine_shape = spec["quality"] != "preview"
    options.sift.domain_size_pooling = spec["quality"] != "preview"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_params = spec["camera_params"]
    pycolmap.extract_features(
        str(database),
        spec["images"],
        camera_mode=pycolmap.CameraMode.SINGLE
        if spec["single_camera"]
        else pycolmap.CameraMode.AUTO,
        camera_model=spec["camera_model"],
        reader_options=reader,
        extraction_options=options,
        device=pycolmap.Device.cpu,
    )
    with pycolmap.Database.open(str(database)) as db:
        images = db.read_all_images()
        statistics = {image.name: len(db.read_keypoints(image.image_id)) for image in images}
    if len(statistics) != spec["image_count"]:
        raise RuntimeError("COLMAP did not extract every input image; inspect the feature log")
    weak = [name for name, count in statistics.items() if count < 30]
    if weak:
        raise RuntimeError(f"Insufficient image features: {weak}")
    return {"database": str(database), "features_per_image": statistics}


def pairs(images, pairing, overlap):
    for i, first in enumerate(images):
        stop = len(images) if pairing == "exhaustive" else min(len(images), i + overlap + 1)
        for j in range(i + 1, stop):
            yield first, images[j]


def match(spec, folder):
    from reconstruction.matching import Matcher, initialize

    initialize(spec["backend"], spec["gpu_index"], Path(spec["cache"]))
    matcher = Matcher(spec["tile_size"], spec["ratio"], spec["max_distance"])
    database = folder / "matches.db"
    shutil.copy2(spec["database"], database)
    count = 0
    total_matches = 0
    pairs_path = folder / "pairs.txt"
    with pycolmap.Database.open(str(database)) as db, pairs_path.open("w", encoding="utf-8") as out:
        images = sorted(db.read_all_images(), key=lambda image: image.name)
        for first, second in pairs(images, spec["pairing"], spec["overlap"]):
            matches = matcher.match(
                db.read_descriptors(first.image_id),
                db.read_descriptors(second.image_id),
            )
            if len(matches) >= 15:
                db.write_matches(first.image_id, second.image_id, matches)
                out.write(f"{first.name} {second.name}\n")
                count += 1
                total_matches += len(matches)
            LOG.info("%s <-> %s: %d matches", first.name, second.name, len(matches))
    if count == 0:
        raise RuntimeError(
            "No image pair has sufficient matches; check overlap, focus and exposure"
        )
    return {
        "database": str(database),
        "pairs": str(pairs_path),
        "matched_pairs": count,
        "raw_matches": total_matches,
        "backend": spec["backend"],
    }


def verify(spec, folder):
    database = folder / "verified.db"
    shutil.copy2(spec["database"], database)
    options = pycolmap.TwoViewGeometryOptions()
    options.ransac.max_error = 2.0
    options.ransac.confidence = 0.9999
    options.ransac.max_num_trials = 50000
    options.ransac.random_seed = 42
    pycolmap.verify_matches(str(database), spec["pairs"], options)
    with pycolmap.Database.open(str(database)) as db:
        _, geometries = db.read_two_view_geometries()
        count = sum(len(geometry.inlier_matches) >= 15 for geometry in geometries)
    if count == 0:
        raise RuntimeError("Geometric verification rejected all image pairs")
    return {"database": str(database), "verified_pairs": count}


def reconstruct(spec, folder):
    # COLMAP updates camera/rig metadata while mapping; keep the verified input immutable.
    database = folder / "mapping.db"
    shutil.copy2(spec["database"], database)
    models_dir = folder / "models"
    models_dir.mkdir()
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = spec["threads"]
    options.random_seed = 42
    options.min_model_size = 3
    options.ba_local_max_num_iterations = 40
    options.ba_global_max_num_iterations = 100
    options.mapper.filter_max_reproj_error = 2.0
    models = pycolmap.incremental_mapping(
        str(database),
        spec["images"],
        str(models_dir),
        options=options,
    )
    if not models:
        raise RuntimeError("Camera reconstruction failed; use overlapping views with parallax")
    model_id, model = max(models.items(), key=lambda item: item[1].num_reg_images())
    model_statistics = [
        {"model_id": int(key), "registered": value.num_reg_images(), "points": value.num_points3D()}
        for key, value in models.items()
    ]
    ba = pycolmap.BundleAdjustmentOptions()
    ba.solver_options.max_num_iterations = 150
    ba.solver_options.num_threads = spec["threads"]
    pycolmap.bundle_adjustment(model, ba)
    selected = folder / "selected"
    selected.mkdir()
    model.write(str(selected))
    registered_names = {image.name for image in model.images.values()}
    image_map = json.loads(Path(spec["image_map"]).read_text(encoding="utf-8"))
    excluded = [item["source"] for item in image_map if item["name"] not in registered_names]
    statistics = {
        "models": model_statistics,
        "selected_model": int(model_id),
        "registered_images": model.num_reg_images(),
        "input_images": spec["image_count"],
        "registered_fraction": model.num_reg_images() / spec["image_count"],
        "sparse_points": model.num_points3D(),
        "mean_reprojection_error_px": model.compute_mean_reprojection_error(),
        "excluded_images": excluded,
    }
    write_json(folder / "sfm-quality.json", statistics)
    if model.num_reg_images() < 3 or model.num_points3D() < 50:
        raise RuntimeError(f"Insufficient geometry: {statistics}")
    if statistics["registered_fraction"] < spec["min_registered_fraction"]:
        raise RuntimeError(
            f"Registered {model.num_reg_images()}/{spec['image_count']} images. "
            f"See {folder / 'sfm-quality.json'}. Improve overlap or explicitly adjust "
            "--min-registered-fraction in a new run."
        )
    return {"model": str(selected), "statistics": statistics}


def undistort(spec, folder):
    workspace = folder / "colmap"
    options = pycolmap.UndistortCameraOptions()
    # Preserve source resolution for texturing; OpenMVS bounds depth estimation separately.
    options.max_image_size = -1
    pycolmap.undistort_images(
        str(workspace),
        spec["model"],
        spec["images"],
        undistort_options=options,
    )
    return {"colmap": str(workspace), "images": str(workspace / "images")}
