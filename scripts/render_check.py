"""Render an exported GLB from a recovered camera for visual verification.

Install the project's visual extra. The renderer uses an offscreen framebuffer.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
import pyrender
import trimesh
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--image-index", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--mesh", type=Path, help="Override mesh for controlled texture comparisons"
    )
    parser.add_argument(
        "--max-dark-mismatch",
        type=float,
        help="Optional dataset-specific limit for dark render / bright photo pixels",
    )
    arguments = parser.parse_args()
    report = json.loads((arguments.run / "report.json").read_text(encoding="utf-8"))
    manifest = json.loads((arguments.run / "manifest.json").read_text(encoding="utf-8"))
    dense = manifest["stages"]["06_undistort"]["result"]
    reconstruction = pycolmap.Reconstruction(str(Path(dense["colmap"]) / "sparse"))
    images = sorted(reconstruction.images.values(), key=lambda image: image.name)
    image = images[arguments.image_index]
    camera = reconstruction.cameras[image.camera_id]
    transform = np.eye(4)
    transform[:3] = image.cam_from_world().matrix()
    scene = trimesh.load_scene(arguments.mesh or report["outputs"]["glb"], process=False)
    render_scene = pyrender.Scene.from_trimesh_scene(
        scene,
        bg_color=[0.92, 0.92, 0.92, 1.0],
        ambient_light=[1.0, 1.0, 1.0],
    )
    render_camera = pyrender.IntrinsicsCamera(
        fx=camera.focal_length_x,
        fy=camera.focal_length_y,
        cx=camera.principal_point_x,
        cy=camera.principal_point_y,
        znear=0.01,
        zfar=10000,
    )
    render_scene.add(render_camera, pose=np.linalg.inv(transform) @ np.diag([1, -1, -1, 1]))
    output = arguments.output or arguments.run / "render-check.png"
    renderer = pyrender.OffscreenRenderer(camera.width, camera.height)
    try:
        color, depth = renderer.render(render_scene, flags=pyrender.RenderFlags.FLAT)
    finally:
        renderer.delete()
    if np.count_nonzero(depth) < depth.size * 0.01 or color.std() < 5:
        raise RuntimeError("Mesh rendering is blank or outside the recovered camera")
    Image.fromarray(color).save(output)
    reference = Path(dense["images"]) / image.name
    with Image.open(reference) as photograph:
        source = np.asarray(photograph.convert("RGB"), dtype=np.float32).mean(axis=2)
    covered = depth > 0
    dark_mismatch = float(
        np.mean((color[..., :3].mean(axis=2)[covered] < 20) & (source[covered] > 60))
    )
    metrics = {
        "mesh": str(arguments.mesh or report["outputs"]["glb"]),
        "reference": str(reference),
        "covered_fraction": float(covered.mean()),
        "render_mean": float(color[..., :3].mean(axis=2)[covered].mean()),
        "reference_mean": float(source[covered].mean()),
        "dark_mismatch_fraction": dark_mismatch,
    }
    output.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if arguments.max_dark_mismatch is not None and dark_mismatch > arguments.max_dark_mismatch:
        raise RuntimeError(f"Texture/photo dark mismatch {dark_mismatch:.3f} exceeds limit")
    print(f"Render: {output}; reference: {Path(dense['images']) / image.name}")


if __name__ == "__main__":
    main()
