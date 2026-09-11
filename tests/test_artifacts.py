import numpy as np
import pytest
import trimesh
from PIL import Image

from reconstruction.artifacts import export_mesh, inspect_obj


def textured_triangle(tmp_path):
    texture = Image.new("RGB", (32, 32), (50, 120, 210))
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2]],
        visual=trimesh.visual.texture.TextureVisuals(
            uv=np.array([[0, 0], [1, 0], [0, 1]]),
            image=texture,
        ),
        process=False,
    )
    path = tmp_path / "textured.obj"
    mesh.export(path)
    return path


def test_textured_obj_and_glb_round_trip(tmp_path):
    obj = textured_triangle(tmp_path)
    output = tmp_path / "export"
    output.mkdir()
    result = export_mesh(obj, output)
    assert result["statistics"]["triangles"] == 1
    assert result["statistics"]["textures"][0]["size"] == [32, 32]
    glb = trimesh.load_scene(result["glb"], process=False)
    material = next(iter(glb.geometry.values())).visual.material
    assert material.baseColorTexture.size == (32, 32)


def test_missing_texture_fails(tmp_path):
    obj = textured_triangle(tmp_path)
    next(tmp_path.glob("*.png")).unlink()
    with pytest.raises(RuntimeError, match="asset"):
        inspect_obj(obj)
