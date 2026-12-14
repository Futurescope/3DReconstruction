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


@pytest.mark.parametrize(
    "damage", ["uv", "finite_uv", "material", "material_factor", "vertices", "texture_pixels"]
)
def test_glb_damage_with_unchanged_triangle_count_is_rejected(tmp_path, monkeypatch, damage):
    obj = textured_triangle(tmp_path)
    output = tmp_path / "export"
    output.mkdir()
    original_load = trimesh.load_scene

    def load(path, **kwargs):
        scene = original_load(path, **kwargs)
        if str(path).endswith(".glb"):
            mesh = next(iter(scene.geometry.values()))
            if damage == "uv":
                mesh.visual.uv[0] = np.nan
            elif damage == "finite_uv":
                mesh.visual.uv[:] = 0
            elif damage == "material":
                mesh.visual.material.baseColorTexture = None
            elif damage == "material_factor":
                mesh.visual.material.baseColorFactor = [0, 0, 0, 255]
            elif damage == "vertices":
                mesh.vertices[0] = np.nan
            elif damage == "texture_pixels":
                mesh.visual.material.baseColorTexture = Image.new("RGB", (32, 32), "red")
        return scene

    monkeypatch.setattr(trimesh, "load_scene", load)
    with pytest.raises(RuntimeError):
        export_mesh(obj, output)
    assert (output / "mesh-quality.json").exists() is False


@pytest.fixture
def multiple_obj(tmp_path):
    scene = trimesh.Scene()
    for index, color in enumerate([(210, 30, 40), (10, 80, 220)]):
        mesh = trimesh.Trimesh(
            vertices=[[index * 2, 0, 0], [index * 2 + 1, 0, 0], [index * 2, 1, 0]],
            faces=[[0, 1, 2]],
            visual=trimesh.visual.texture.TextureVisuals(
                uv=np.array([[0, 0], [1, 0], [0, 1]]),
                image=Image.new("RGB", (32, 32), color),
            ),
            process=False,
        )
        mesh.visual.material.name = f"surface_{index}"
        scene.add_geometry(mesh, geom_name=f"surface_{index}")
    obj = tmp_path / "multiple.obj"
    scene.export(obj)
    return obj


def test_multiple_materials_and_uvs_survive_export(tmp_path, multiple_obj):
    output = tmp_path / "export"
    output.mkdir()
    result = export_mesh(multiple_obj, output)
    loaded = trimesh.load_scene(result["glb"], process=False)
    colors = {
        mesh.visual.material.baseColorTexture.convert("RGB").getpixel((0, 0))
        for mesh in loaded.geometry.values()
    }
    assert result["statistics"]["triangles"] == 2
    assert colors == {(210, 30, 40), (10, 80, 220)}
    for mesh in loaded.geometry.values():
        np.testing.assert_allclose(mesh.visual.uv, [[0, 0], [1, 0], [0, 1]], atol=1e-6)


def test_swapped_material_textures_are_rejected(tmp_path, multiple_obj, monkeypatch):
    original_load = trimesh.load_scene

    def load(path, **kwargs):
        scene = original_load(path, **kwargs)
        if str(path).endswith(".glb"):
            first, second = [mesh.visual.material for mesh in scene.geometry.values()]
            first.baseColorTexture, second.baseColorTexture = (
                second.baseColorTexture,
                first.baseColorTexture,
            )
        return scene

    monkeypatch.setattr(trimesh, "load_scene", load)
    output = tmp_path / "export"
    output.mkdir()
    with pytest.raises(RuntimeError, match="diffuse textures"):
        export_mesh(multiple_obj, output)
