from dataclasses import asdict, dataclass
from pathlib import Path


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
    ratio: float = 0.8
    max_distance: float = 0.7
    min_registered_fraction: float = 0.8
    camera_model: str = "SIMPLE_RADIAL"
    single_camera: bool = False
    camera_params: str = ""
    pairing: str = "exhaustive"
    overlap: int = 15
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
        if not 0 < self.ratio < 1 or not 0 < self.max_distance <= 2:
            raise ValueError("ratio must be in (0, 1); max_distance must be in (0, 2]")
        if not 0 < self.min_registered_fraction <= 1:
            raise ValueError("min_registered_fraction must be in (0, 1]")
        if self.pairing not in {"exhaustive", "sequential"} or self.overlap < 1:
            raise ValueError("Choose exhaustive or sequential pairing with overlap >= 1")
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
        for key in ("images", "output", "openmvs_bin"):
            value = getattr(self, key)
            result[key] = str(value.resolve()) if value else None
        return result
