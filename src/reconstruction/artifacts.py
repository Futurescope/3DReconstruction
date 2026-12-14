import hashlib
import shlex
import shutil
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial, SimpleMaterial

from reconstruction.workspace import write_json


def local_asset(folder, name):
    path = (folder / name).resolve()
    if folder.resolve() not in path.parents or not path.is_file():
        raise RuntimeError(f"Missing or external mesh asset: {name}")
    return path


def diffuse_texture(mesh):
    material = getattr(mesh.visual, "material", None)
    texture = None
    if isinstance(material, PBRMaterial):
        texture = material.baseColorTexture
    elif isinstance(material, SimpleMaterial):
        texture = material.image
    if texture is None or min(texture.size) < 1:
        raise RuntimeError("Mesh material is missing a diffuse texture")
    texture.load()
    return texture


def inspect_scene(scene):
    triangles = vertices = degenerate = 0
    for mesh in scene.geometry.values():
        if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.shape[1] != 3:
            raise RuntimeError("Expected triangle mesh geometry")
        if len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
            raise RuntimeError("Mesh has empty or invalid geometry")
        if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
            raise RuntimeError("Mesh face references an invalid vertex")
        uv = getattr(mesh.visual, "uv", None)
        if uv is None or uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
            raise RuntimeError("Mesh is missing valid texture coordinates")
        diffuse_texture(mesh)
        triangles += len(mesh.faces)
        vertices += len(mesh.vertices)
        degenerate += int(np.count_nonzero(mesh.area_faces <= 1e-16))
    if triangles == 0:
        raise RuntimeError("Textured mesh contains no triangles")
    return {
        "vertices": vertices,
        "triangles": triangles,
        "degenerate_triangles": degenerate,
        "bounds": scene.bounds.tolist(),
    }


def texture_fingerprints(scene):
    fingerprints = {}
    seen = {}
    for name, mesh in scene.geometry.items():
        texture = diffuse_texture(mesh)
        if id(texture) in seen:
            fingerprints[name] = seen[id(texture)]
            continue
        digest = hashlib.sha256()
        width, height = texture.size
        # Hash strips to bound temporary memory for large texture atlases.
        for row in range(0, height, 64):
            strip = texture.crop((0, row, width, min(row + 64, height))).convert("RGBA")
            digest.update(strip.tobytes())
        fingerprints[name] = (width, height, digest.hexdigest())
        seen[id(texture)] = fingerprints[name]
    return fingerprints


def material_properties(material):
    if isinstance(material, SimpleMaterial):
        material = material.to_pbr()
    defaults = {
        "baseColorFactor": [255, 255, 255, 255],
        "emissiveFactor": [0.0, 0.0, 0.0],
        "metallicFactor": 1.0,
        "roughnessFactor": 1.0,
        "alphaCutoff": 0.5,
    }
    values = []
    for name, default in defaults.items():
        value = getattr(material, name)
        values.extend(np.atleast_1d(default if value is None else value))
    return (
        np.asarray(values, dtype=np.float64),
        material.alphaMode or "OPAQUE",
        bool(material.doubleSided),
    )


def check_round_trip(source, loaded):
    if source.geometry.keys() != loaded.geometry.keys():
        raise RuntimeError("GLB round-trip changed the mesh groups")
    for name, original in source.geometry.items():
        mesh = loaded.geometry[name]
        if not np.array_equal(mesh.faces, original.faces):
            raise RuntimeError("GLB round-trip changed the mesh topology")
        if not np.array_equal(mesh.vertices, original.vertices.astype(np.float32)):
            raise RuntimeError("GLB round-trip changed the vertex positions")
        if mesh.visual.uv.shape != original.visual.uv.shape or not np.allclose(
            mesh.visual.uv, original.visual.uv, rtol=1e-6, atol=1e-7
        ):
            raise RuntimeError("GLB round-trip changed the texture coordinates")
        expected, expected_alpha, expected_sides = material_properties(original.visual.material)
        actual, alpha, sides = material_properties(mesh.visual.material)
        if alpha != expected_alpha or sides != expected_sides or not np.allclose(actual, expected):
            raise RuntimeError("GLB round-trip changed the material properties")
    if texture_fingerprints(loaded) != texture_fingerprints(source):
        raise RuntimeError("GLB round-trip changed the diffuse textures")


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
    statistics = inspect_scene(scene)
    return (
        scene,
        sorted(assets),
        {**statistics, "textures": textures},
    )


def export_mesh(obj, destination):
    scene, assets, statistics = inspect_obj(obj)
    for asset in assets:
        shutil.copy2(asset, destination / asset.name)
    glb = destination / "textured.glb"
    scene.export(glb, file_type="glb")
    loaded = trimesh.load_scene(glb, process=False)
    glb_statistics = inspect_scene(loaded)
    if glb_statistics["triangles"] != statistics["triangles"]:
        raise RuntimeError("GLB round-trip changed the triangle count")
    check_round_trip(scene, loaded)
    write_json(destination / "mesh-quality.json", statistics)
    return {
        "obj": str(destination / Path(obj).name),
        "glb": str(glb),
        "statistics": statistics,
    }
