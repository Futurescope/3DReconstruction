import shlex
import shutil
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from reconstruction.workspace import write_json


def local_asset(folder, name):
    path = (folder / name).resolve()
    if folder.resolve() not in path.parents or not path.is_file():
        raise RuntimeError(f"Missing or external mesh asset: {name}")
    return path


def inspect_obj(obj):
    """Validate the engine's OBJ/MTL references, then parse geometry with trimesh."""
    obj = Path(obj).resolve()
    assets = {obj}
    libraries = []
    with obj.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("mtllib "):
                libraries.extend(shlex.split(line)[1:])
    if not libraries:
        raise RuntimeError("The mesh has no material library")
    textures = []
    for name in libraries:
        mtl = local_asset(obj.parent, name)
        assets.add(mtl)
        for line in mtl.read_text(encoding="utf-8").splitlines():
            if line.startswith("map_Kd "):
                # OpenMVS writes a plain relative texture name without MTL map options.
                texture = local_asset(mtl.parent, line.partition(" ")[2].strip())
                with Image.open(texture) as image:
                    image.load()
                    textures.append({"name": texture.name, "size": list(image.size)})
                assets.add(texture)
    if not textures:
        raise RuntimeError("The material library contains no diffuse textures")
    scene = trimesh.load_scene(obj, process=False)
    triangles = vertices = degenerate = 0
    for mesh in scene.geometry.values():
        if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.shape[1] != 3:
            raise RuntimeError("Expected triangle mesh geometry")
        if len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
            raise RuntimeError("Mesh has empty or invalid geometry")
        if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
            raise RuntimeError("Mesh face references an invalid vertex")
        uv = getattr(mesh.visual, "uv", None)
        if uv is None or len(uv) != len(mesh.vertices) or not np.isfinite(uv).all():
            raise RuntimeError("Mesh is missing valid texture coordinates")
        triangles += len(mesh.faces)
        vertices += len(mesh.vertices)
        degenerate += int(np.count_nonzero(mesh.area_faces <= 1e-16))
    if triangles == 0:
        raise RuntimeError("Textured mesh contains no triangles")
    return (
        scene,
        sorted(assets),
        {
            "vertices": vertices,
            "triangles": triangles,
            "degenerate_triangles": degenerate,
            "textures": textures,
            "bounds": scene.bounds.tolist(),
        },
    )


def export_mesh(obj, destination):
    scene, assets, statistics = inspect_obj(obj)
    for asset in assets:
        shutil.copy2(asset, destination / asset.name)
    glb = destination / "textured.glb"
    scene.export(glb, file_type="glb")
    loaded = trimesh.load_scene(glb, process=False)
    if sum(len(mesh.faces) for mesh in loaded.geometry.values()) != statistics["triangles"]:
        raise RuntimeError("GLB round-trip changed the triangle count")
    write_json(destination / "mesh-quality.json", statistics)
    return {
        "obj": str(destination / Path(obj).name),
        "glb": str(glb),
        "statistics": statistics,
    }
