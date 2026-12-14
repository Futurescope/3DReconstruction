import json
import logging
import shutil
import time
from contextlib import closing
from pathlib import Path

import pycolmap

from reconstruction.checkpoints import MIN_MATCHES, PairCheckpoints
from reconstruction.pairing import candidate_pairs, connection_gaps, pairs, resolve_pairing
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


def _matching_plan(images, spec, db, checkpoints):
    n = len(images)
    overlap = spec["overlap"]
    mode = resolve_pairing(spec["pairing"], n, overlap)
    if mode != "hybrid":
        width = n - 1 if mode == "exhaustive" else min(n - 1, overlap)
        total = width * n - width * (width + 1) // 2
        return mode, total, pairs(images, mode, overlap)
    candidates = candidate_pairs(
        images, mode, overlap, db.read_descriptors, spec.get("ring_size", 0), spec.get("gaps")
    )
    indices = sorted(set(candidates).union(checkpoints.accepted_pairs(images)))
    return mode, len(indices), ((images[i], images[j]) for i, j in indices)


def match(spec, folder):
    from reconstruction.matching import DescriptorCache, Matcher, initialize

    initialize(spec["backend"], spec["gpu_index"], Path(spec["cache"]))
    matcher = Matcher(spec["tile_size"], spec["ratio"], spec["max_distance"])
    database = folder / "matches.db"
    shutil.copy2(spec["database"], database)
    count = total_matches = reused = 0
    pairs_path = folder / "pairs.txt"
    with (
        pycolmap.Database.open(str(database)) as db,
        pairs_path.open("w", encoding="utf-8") as out,
        closing(PairCheckpoints(folder, spec)) as checkpoints,
    ):
        cache = DescriptorCache(db.read_descriptors, spec.get("descriptor_cache_mb", 128) * 1024**2)
        images = sorted(db.read_all_images(), key=lambda image: image.name)
        checkpoints.import_legacy(folder, spec, images)
        mode, total, plan = _matching_plan(images, spec, db, checkpoints)
        full = len(images) * (len(images) - 1) // 2
        LOG.info("Matching %d/%d image pairs (%s)", total, full, mode)
        last_update = 0
        for done, (first, second) in enumerate(plan, 1):
            a, b = first.image_id, second.image_id
            entry = checkpoints.get(a, b)
            if entry is None:
                matches = matcher.match(cache.get(a), cache.get(b))
                n = len(matches)
                checkpoints.put(a, b, n, matches)
            else:
                n, matches = entry
                reused += 1
            if n >= MIN_MATCHES:
                db.write_matches(a, b, matches)
                out.write(f"{first.name} {second.name}\n")
                count += 1
                total_matches += n
            LOG.info("%s <-> %s: %d matches", first.name, second.name, n)
            now = time.monotonic()
            if done == total or now - last_update >= 5:
                try:
                    write_json(
                        folder / "progress.json",
                        {
                            "completed": done,
                            "total": total,
                            "reused": reused,
                            "matched": count,
                        },
                    )
                except PermissionError:
                    # Windows can briefly keep the previous progress file open.
                    LOG.debug("Progress display busy. Will retry on next update.")
                last_update = now
    can_expand = mode == "hybrid" and total < full and not spec.get("gaps")
    if count == 0 and not can_expand:
        raise RuntimeError(
            "No image pair has sufficient matches; check overlap, focus and exposure"
        )
    return {
        "database": str(database),
        "pairs": str(pairs_path),
        "pairing_used": mode,
        "total_pairs": total,
        "possible_pairs": full,
        "reused_pairs": reused,
        "can_expand": can_expand,
        "expanded": bool(spec.get("gaps")),
        "matched_pairs": count,
        "raw_matches": total_matches,
        "backend": spec["backend"],
        "descriptor_cache": cache.statistics(),
    }


def verify(spec, folder):
    database = folder / "verified.db"
    shutil.copy2(spec["database"], database)
    options = pycolmap.TwoViewGeometryOptions()
    options.ransac.max_error = 2.0
    options.ransac.confidence = 0.9999
    options.ransac.max_num_trials = 50000
    options.ransac.random_seed = 42
    if spec["matched_pairs"]:
        pycolmap.verify_matches(str(database), spec["pairs"], options)
    gaps = None
    with pycolmap.Database.open(str(database)) as db:
        pair_ids, geometries = db.read_two_view_geometries()
        edges = [
            pycolmap.pair_id_to_image_pair(pair_id)
            for pair_id, geometry in zip(pair_ids, geometries, strict=True)
            if len(geometry.inlier_matches) >= MIN_MATCHES
        ]
        count = len(edges)
        if spec.get("can_expand"):
            images = sorted(db.read_all_images(), key=lambda image: image.name)
            gaps = connection_gaps(images, edges)
    if count == 0 and gaps is None:
        raise RuntimeError("Geometric verification rejected all image pairs")
    return {"database": str(database), "verified_pairs": count, "gaps": gaps}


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
        hint = ""
        if spec.get("remaining_pairs"):
            hint = " Try --pairing exhaustive --resume to check remaining pairs."
        raise RuntimeError(
            f"Registered {model.num_reg_images()}/{spec['image_count']} images. "
            f"See {folder / 'sfm-quality.json'}.{hint} Improve overlap or explicitly adjust "
            "--min-registered-fraction with --resume."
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
