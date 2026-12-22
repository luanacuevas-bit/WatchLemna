"""Carga, fusión y validación tipada de configuraciones YAML en dataclasses inmutables."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

from lemna.constants import (
    S2_BANDS,
    S2_BASELINE_0400_DATE,
    S2_BASELINE_0400_OFFSET,
    S2_REFLECTANCE_SCALE,
    SCL_INVALID_CLASSES,
    TARGET_CRS,
    TARGET_RESOLUTION_M,
)

ConfigT = TypeVar("ConfigT")


@dataclass(frozen=True)
class ProjectSettings:
    """Parámetros globales del proyecto."""

    name: str = "lemna-titicaca"
    target_crs: str = TARGET_CRS
    target_resolution_m: int = TARGET_RESOLUTION_M
    aoi_filename: str = "puno_bay.geojson"
    colab_drive_root: str = "/content/drive/MyDrive/lemna-titicaca"


@dataclass(frozen=True)
class DateRangeConfig:
    """Ventana temporal de búsqueda en formato ISO 8601."""

    start_date: str = "2024-01-01"
    end_date: str = "2026-12-31"


@dataclass(frozen=True)
class DownloadConfig:
    """Parámetros de búsqueda y descarga Sentinel-2 L2A."""

    stac_api_url: str = "https://planetarycomputer.microsoft.com/api/stac/v1"
    collection: str = "sentinel-2-l2a"
    cloud_cover_max_pct: float = 25.0
    bands: tuple[str, ...] = S2_BANDS
    include_scl: bool = True
    timeout_s: int = 60
    max_retries: int = 3
    max_workers: int = 8


@dataclass(frozen=True)
class PreprocessConfig:
    """Parámetros de reflectancia BOA y generación de máscaras."""

    scl_invalid_classes: tuple[int, ...] = SCL_INVALID_CLASSES
    cloud_dilation_px: int = 1
    water_mask_source: str = "jrc_gsw"
    jrc_occurrence_min_pct: float = 20.0
    mndwi_water_threshold: float = 0.0
    shore_buffer_m: float = 30.0
    min_valid_water_fraction: float = 0.70
    baseline_0400_date: str = S2_BASELINE_0400_DATE
    baseline_0400_offset: float = S2_BASELINE_0400_OFFSET
    reflectance_scale: float = S2_REFLECTANCE_SCALE


@dataclass(frozen=True)
class ThresholdConfig:
    """Parámetros del Nivel 1 (línea base por umbral espectral)."""

    calibration_mode: str = "visual"
    fai_min: float = 0.02
    ndvi_min: float = 0.20
    ndvi_max: float = 0.85
    use_ndavi: bool = False
    ndavi_min: float = 0.15
    fai_grid: tuple[float, ...] = (0.005, 0.01, 0.02, 0.03, 0.04, 0.05)
    ndvi_grid: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)


@dataclass(frozen=True)
class DatasetConfig:
    """Parámetros de construcción de dataset etiquetado y split espacial."""

    label_column: str = "class_id"
    block_size_m: float = 1000.0
    val_ratio: float = 0.15
    test_ratio: float = 0.20
    holdout_test_dates: tuple[str, ...] = ()
    texture_window_px: int = 3
    texture_layers: tuple[str, ...] = ("B08", "fai")
    patch_size_px: int = 64
    patch_stride_px: int = 32
    min_labeled_fraction: float = 0.05
    patch_bands: tuple[str, ...] = ("B03", "B04", "B08", "B11")


@dataclass(frozen=True)
class PixelModelConfig:
    """Parámetros del Nivel 2 (Random Forest o XGBoost por píxel)."""

    algorithm: str = "random_forest"
    features: tuple[str, ...] = (*S2_BANDS, "ndvi", "fai", "ndavi")
    n_estimators: int = 300
    max_depth: int = 20
    min_samples_leaf: int = 5
    class_weight: str | None = "balanced"
    learning_rate: float = 0.05
    subsample: float = 0.80
    colsample_bytree: float = 0.80
    probability_threshold: float = 0.50
    cv_folds: int = 5


@dataclass(frozen=True)
class UnetConfig:
    """Parámetros del Nivel 3 (U-Net ligera por parches 64x64)."""

    enabled: bool = False
    encoder_name: str = "resnet18"
    encoder_weights: str | None = "imagenet"
    input_bands: tuple[str, ...] = ("B03", "B04", "B08", "B11")
    patch_size_px: int = 64
    num_classes: int = 4
    batch_size: int = 16
    epochs: int = 40
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    early_stopping_patience: int = 8


@dataclass(frozen=True)
class PostprocessConfig:
    """Parámetros de limpieza morfológica y vectorización a polígonos."""

    opening_radius_px: int = 1
    closing_radius_px: int = 1
    min_object_area_m2: float = 400.0
    connectivity: int = 8
    fai_dense_min: float = 0.08


@dataclass(frozen=True)
class ProjectConfig:
    """Configuración completa y validada del proyecto."""

    project_root: Path
    experiment_name: str = "base"
    random_seed: int = 42
    project: ProjectSettings = field(default_factory=ProjectSettings)
    dates: DateRangeConfig = field(default_factory=DateRangeConfig)
    download: DownloadConfig = field(default_factory=DownloadConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    pixel_model: PixelModelConfig = field(default_factory=PixelModelConfig)
    unet: UnetConfig = field(default_factory=UnetConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serializa la configuración tipada a un diccionario listo para YAML."""
        raw_dict = asdict(self)
        raw_dict["project_root"] = str(self.project_root)
        return _tuples_to_lists(raw_dict)


def _tuples_to_lists(obj: Any) -> Any:
    """Convierte tuplas recursivamente en listas para una salida YAML limpia."""
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_tuples_to_lists(v) for v in obj]
    return obj


def _deep_merge(base_dict: dict[str, Any], override_dict: dict[str, Any]) -> dict[str, Any]:
    """Fusiona dos diccionarios de configuración sin mutar las entradas."""
    merged = deepcopy(base_dict)
    for key, value in override_dict.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _build_section(cls: type[ConfigT], section_dict: dict[str, Any] | None) -> ConfigT:
    """Construye una dataclass validando estrictamente que no existan claves desconocidas."""
    if not section_dict:
        return cls()
    valid_names = {f.name for f in fields(cls)}
    unknown = sorted(set(section_dict.keys()) - valid_names)
    if unknown:
        raise ValueError(
            f"Claves desconocidas en {cls.__name__}: {unknown}. "
            f"Claves permitidas: {sorted(valid_names)}"
        )
    normalized: dict[str, Any] = {}
    for key, value in section_dict.items():
        normalized[key] = tuple(value) if isinstance(value, list) else value
    return cls(**normalized)


def find_project_root(start_dir: Path | None = None) -> Path:
    """Localiza la raíz del repositorio buscando ``pyproject.toml`` o ``configs/base.yaml``.

    Parameters
    ----------
    start_dir : Path or None, optional
        Carpeta inicial de búsqueda (por defecto el directorio actual).

    Returns
    -------
    Path
        Ruta absoluta a la raíz del proyecto.
    """
    current_dir = (start_dir or Path.cwd()).resolve()
    for candidate_dir in (current_dir, *current_dir.parents):
        if (candidate_dir / "pyproject.toml").exists() or (
            candidate_dir / "configs" / "base.yaml"
        ).exists():
            return candidate_dir
    return current_dir


def load_config(*config_paths: str | Path, root_dir: Path | None = None) -> ProjectConfig:
    """Carga uno o varios archivos YAML, los fusiona y valida en ``ProjectConfig``.

    Parameters
    ----------
    *config_paths : str or Path
        Rutas de archivos YAML a fusionar en orden (p. ej. ``base.yaml`` y experimento).
    root_dir : Path or None, optional
        Raíz del proyecto; si es ``None`` se detecta automáticamente.

    Returns
    -------
    ProjectConfig
        Configuración inmutable y validada.

    Raises
    ------
    ValueError
        Si existe alguna clave desconocida o un YAML mal formado.
    """
    project_root = (root_dir or find_project_root()).resolve()
    merged: dict[str, Any] = {}

    for raw_path in config_paths:
        path_obj = Path(raw_path)
        resolved_path = path_obj if path_obj.is_absolute() else (project_root / path_obj)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Archivo de configuración no encontrado: {resolved_path}")
        with resolved_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Se esperaba un mapeo YAML en {resolved_path}, recibido {type(loaded)}")
        merged = _deep_merge(merged, loaded)

    allowed_top_keys = {
        "experiment_name",
        "random_seed",
        "project",
        "dates",
        "download",
        "preprocess",
        "threshold",
        "dataset",
        "pixel_model",
        "unet",
        "postprocess",
    }
    unknown_top = sorted(set(merged.keys()) - allowed_top_keys)
    if unknown_top:
        raise ValueError(
            f"Claves de primer nivel desconocidas en YAML: {unknown_top}. "
            f"Permitidas: {sorted(allowed_top_keys)}"
        )

    return ProjectConfig(
        project_root=project_root,
        experiment_name=str(merged.get("experiment_name", "base")),
        random_seed=int(merged.get("random_seed", 42)),
        project=_build_section(ProjectSettings, merged.get("project")),
        dates=_build_section(DateRangeConfig, merged.get("dates")),
        download=_build_section(DownloadConfig, merged.get("download")),
        preprocess=_build_section(PreprocessConfig, merged.get("preprocess")),
        threshold=_build_section(ThresholdConfig, merged.get("threshold")),
        dataset=_build_section(DatasetConfig, merged.get("dataset")),
        pixel_model=_build_section(PixelModelConfig, merged.get("pixel_model")),
        unet=_build_section(UnetConfig, merged.get("unet")),
        postprocess=_build_section(PostprocessConfig, merged.get("postprocess")),
    )
