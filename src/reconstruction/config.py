from dataclasses import asdict, dataclass
from pathlib import Path

from reconstruction.pairing import PAIRING_MODES


@dataclass(frozen=True)
class Quality:
    feature_size: int
    max_features: int
    dense_size: int
    views: int
    iterations: int
    geometric_iterations: int
    texture_size: int
    virtual_face_images: int


PRESETS = {
    "preview": Quality(1600, 4096, 1000, 5, 3, 2, 4096, 0),
    "high": Quality(3200, 8192, 3200, 8, 5, 3, 8192, 3),
    "ultra": Quality(6000, 16384, 6000, 12, 6, 4, 16384, 3),
}


@dataclass(frozen=True)
class Config:
    images: Path
    output: Path
    backend: str = "auto"
    quality: str = "high"
    openmvs_bin: Path | None = None
    dense_backend: str = "auto"
    gpu_index: int = 0
    threads: int = 0
    tile_size: int = 256
    descriptor_cache_mb: int = 128
    ratio: float = 0.8
    max_distance: float = 0.7
    min_registered_fraction: float = 0.8
    camera_model: str = "SIMPLE_RADIAL"
    single_camera: bool = False
    camera_params: str = ""
    pairing: str = "auto"
    overlap: int = 15
    ring_size: int = 0
    dense_size: int | None = None
    max_features: int | None = None
    resume: bool = False
    restart_from: str | None = None

    def validate(self):
        if self.restart_from is not None:
            if not self.resume or self.restart_from not in {"depth", "refine", "texture", "export"}:
                raise ValueError("restart_from requires --resume and a supported stage")
        if self.backend not in {"auto", "cuda", "vulkan", "cpu"}:
            raise ValueError("backend must be auto, cuda, vulkan or cpu")
        if self.quality not in PRESETS:
            raise ValueError(f"Unknown quality preset: {self.quality}")
        if self.dense_backend not in {"auto", "cuda", "cpu"}:
            raise ValueError("dense_backend must be auto, cuda or cpu")
        if self.backend in {"vulkan", "cpu"} and self.dense_backend == "cuda":
            raise ValueError("CUDA dense reconstruction requires --backend cuda or auto")
        if self.gpu_index < 0 or self.threads < 0:
            raise ValueError("gpu_index and threads must be >= 0")
        if self.tile_size < 16 or self.tile_size > 1024:
            raise ValueError("tile_size must be in [16, 1024]")
        if self.descriptor_cache_mb < 0:
            raise ValueError("descriptor_cache_mb must be >= 0")
        if not 0 < self.ratio < 1 or not 0 < self.max_distance <= 2:
            raise ValueError("ratio must be in (0, 1); max_distance must be in (0, 2]")
        if not 0 < self.min_registered_fraction <= 1:
            raise ValueError("min_registered_fraction must be in (0, 1]")
        if self.pairing not in PAIRING_MODES or self.overlap < 1:
            raise ValueError("Choose a supported pairing mode with overlap >= 1")
        if self.ring_size and (self.ring_size < 3 or self.pairing not in {"auto", "hybrid"}):
            raise ValueError("--ring-size requires auto or hybrid pairing and at least 3 images")
        if self.dense_size is not None and self.dense_size < 320:
            raise ValueError("dense_size must be >= 320")
        if self.max_features is not None and self.max_features < 128:
            raise ValueError("max_features must be >= 128")
        images, output = self.images.resolve(), self.output.resolve()
        if not images.is_dir():
            raise ValueError(f"Image folder does not exist: {images}")
        if images == output or images in output.parents or output in images.parents:
            raise ValueError("Image and output folders must be separate, non-nested folders")

    def settings(self):
        settings = asdict(PRESETS[self.quality])
        for key in ("dense_size", "max_features"):
            if getattr(self, key) is not None:
                settings[key] = getattr(self, key)
        return settings

    def signature(self):
        result = asdict(self)
        result.pop("resume")
        result.pop("restart_from")
        result.pop("descriptor_cache_mb")
        if self.ring_size == 0:
            result.pop("ring_size")
        for key in ("images", "output", "openmvs_bin"):
            value = getattr(self, key)
            result[key] = str(value.resolve()) if value else None
        return result

    def stage_settings(self, backend, dense_backend, engines):
        settings = self.settings()
        dense_device = self.gpu_index if dense_backend == "cuda" else None
        return {
            "01_images": {
                "images": str(self.images.resolve()),
                "output": str(self.output.resolve()),
                "single_camera": self.single_camera,
            },
            "02_features": {
                "feature_size": settings["feature_size"],
                "max_features": settings["max_features"],
                "affine_features": self.quality in {"high", "ultra"},
                "camera_model": self.camera_model,
                "camera_params": self.camera_params,
                "single_camera": self.single_camera,
            },
            "03_matching": {
                "backend": backend,
                "gpu_index": self.gpu_index if backend in {"cuda", "vulkan"} else None,
                "ratio": self.ratio,
                "max_distance": self.max_distance,
                "pairing": self.pairing,
                "overlap": self.overlap if self.pairing != "exhaustive" else None,
                **({"ring_size": self.ring_size} if self.ring_size else {}),
            },
            "04_verification": {},
            "05_sfm": {"min_registered_fraction": self.min_registered_fraction},
            "06_undistort": {},
            "07_mvs_import": {"engine": engines["InterfaceCOLMAP"]},
            "08_depth": {
                "engine": engines["DensifyPointCloud"],
                "backend": dense_backend,
                "gpu_index": dense_device,
                **{
                    key: settings[key]
                    for key in ("dense_size", "views", "iterations", "geometric_iterations")
                },
            },
            "09_mesh": {"engine": engines["ReconstructMesh"]},
            "10_refine": {
                "engine": engines["RefineMesh"],
                "backend": dense_backend,
                "gpu_index": dense_device,
                "views": settings["views"],
            },
            "11_texture": {
                "engine": engines["TextureMesh"],
                "texture_size": settings["texture_size"],
                "virtual_face_images": settings["virtual_face_images"],
            },
            "12_export": {},
        }
