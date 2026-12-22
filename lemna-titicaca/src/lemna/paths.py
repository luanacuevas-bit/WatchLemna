"""Resolución centralizada de rutas del proyecto (entorno local vs Google Colab)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lemna.config import ProjectConfig


def is_colab() -> bool:
    """Indica si el código corre dentro de un entorno Google Colab.

    Returns
    -------
    bool
        ``True`` cuando existen variables de entorno propias de Colab.
    """
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def _format_scene_date(scene_date: date | str) -> str:
    """Normaliza una fecha a formato ISO 8601 ``YYYY-MM-DD``."""
    return scene_date.isoformat() if isinstance(scene_date, date) else str(scene_date)


@dataclass(frozen=True)
class ProjectPaths:
    """Rutas canónicas del repositorio y de almacenamiento de datos/runs.

    Parameters
    ----------
    repo_root : Path
        Raíz del repositorio Git (código, configs, etiquetas, resultados finales).
    storage_root : Path
        Raíz para datos pesados, modelos y runs (igual a ``repo_root`` en local;
        carpeta de Google Drive en Colab).
    aoi_filename : str
        Nombre del archivo GeoJSON del AOI dentro de ``data/aoi/``.
    """

    repo_root: Path
    storage_root: Path
    aoi_filename: str = "puno_bay.geojson"

    @classmethod
    def from_config(
        cls,
        config: ProjectConfig,
        force_colab: bool | None = None,
    ) -> ProjectPaths:
        """Construye ``ProjectPaths`` resolviendo automáticamente local vs Colab.

        Parameters
        ----------
        config : ProjectConfig
            Configuración tipada cargada desde YAML.
        force_colab : bool or None, optional
            Sobrescribe la detección automática de Colab (útil en pruebas).

        Returns
        -------
        ProjectPaths
            Instancia inmutable con todas las rutas resueltas.
        """
        in_colab = is_colab() if force_colab is None else force_colab
        storage_root = Path(config.project.colab_drive_root) if in_colab else config.project_root
        return cls(
            repo_root=config.project_root,
            storage_root=storage_root,
            aoi_filename=config.project.aoi_filename,
        )

    @property
    def configs_dir(self) -> Path:
        """Carpeta de archivos YAML en el repositorio."""
        return self.repo_root / "configs"

    @property
    def aoi_dir(self) -> Path:
        """Carpeta con el polígono del área de estudio (en Git)."""
        return self.repo_root / "data" / "aoi"

    @property
    def aoi_file(self) -> Path:
        """Ruta al GeoJSON del área de estudio."""
        return self.aoi_dir / self.aoi_filename

    @property
    def labels_dir(self) -> Path:
        """Carpeta de etiquetas GeoJSON creadas en QGIS (en Git)."""
        return self.repo_root / "data" / "labels"

    @property
    def reference_dir(self) -> Path:
        """Carpeta de puntos de campo y polígonos de dron (en Git)."""
        return self.repo_root / "data" / "reference"

    @property
    def raw_s2_dir(self) -> Path:
        """Carpeta de escenas Sentinel-2 L2A sin procesar."""
        return self.storage_root / "data" / "raw" / "s2"

    @property
    def raw_s1_dir(self) -> Path:
        """Carpeta opcional para escenas Sentinel-1."""
        return self.storage_root / "data" / "raw" / "s1"

    @property
    def s2_catalog_file(self) -> Path:
        """Inventario CSV de escenas Sentinel-2 descargadas."""
        return self.storage_root / "data" / "raw" / "s2_catalog.csv"

    @property
    def external_dir(self) -> Path:
        """Carpeta de datos externos (JRC GSW, ERA5-Land, CHIRPS, nivel del lago)."""
        return self.storage_root / "data" / "external"

    @property
    def interim_dir(self) -> Path:
        """Carpeta de productos intermedios por fecha."""
        return self.storage_root / "data" / "interim"

    @property
    def valid_scenes_file(self) -> Path:
        """Tabla CSV de escenas válidas tras el control de calidad."""
        return self.interim_dir / "valid_scenes.csv"

    @property
    def processed_dir(self) -> Path:
        """Carpeta de datasets procesados."""
        return self.storage_root / "data" / "processed"

    @property
    def pixels_dir(self) -> Path:
        """Carpeta de tablas GeoParquet por píxel etiquetado."""
        return self.processed_dir / "pixels"

    @property
    def patches_dir(self) -> Path:
        """Carpeta de parches ``.npz`` para el Nivel 3."""
        return self.processed_dir / "patches"

    @property
    def split_file(self) -> Path:
        """Archivo ``split.json`` congelado y versionado en Git."""
        return self.repo_root / "data" / "processed" / "split.json"

    @property
    def models_dir(self) -> Path:
        """Carpeta de artefactos entrenados fuera de Git."""
        return self.storage_root / "models"

    @property
    def results_dir(self) -> Path:
        """Carpeta raíz de resultados versionados en el repo."""
        return self.repo_root / "results"

    @property
    def experiments_file(self) -> Path:
        """Registro central ``results/experiments.csv`` en Git."""
        return self.results_dir / "experiments.csv"

    @property
    def runs_dir(self) -> Path:
        """Carpeta de ejecuciones individuales fuera de Git."""
        return self.storage_root / "results" / "runs"

    @property
    def final_dir(self) -> Path:
        """Carpeta de resultados promovidos a estado final (en Git)."""
        return self.results_dir / "final"

    def raw_s2_scene_dir(self, scene_date: date | str) -> Path:
        """Devuelve la carpeta raw de una escena Sentinel-2 por fecha ISO."""
        return self.raw_s2_dir / _format_scene_date(scene_date)

    def interim_scene_dir(self, scene_date: date | str) -> Path:
        """Devuelve la carpeta interim de una fecha ISO."""
        return self.interim_dir / _format_scene_date(scene_date)

    def reflectance_path(self, scene_date: date | str) -> Path:
        """Ruta a ``reflectance.tif`` de una fecha ISO."""
        return self.interim_scene_dir(scene_date) / "reflectance.tif"

    def water_mask_path(self, scene_date: date | str) -> Path:
        """Ruta a ``water_mask.tif`` de una fecha ISO."""
        return self.interim_scene_dir(scene_date) / "water_mask.tif"

    def cloud_mask_path(self, scene_date: date | str) -> Path:
        """Ruta a ``cloud_mask.tif`` de una fecha ISO."""
        return self.interim_scene_dir(scene_date) / "cloud_mask.tif"

    def indices_path(self, scene_date: date | str) -> Path:
        """Ruta a ``indices.tif`` de una fecha ISO."""
        return self.interim_scene_dir(scene_date) / "indices.tif"

    def labels_path(self, scene_date: date | str) -> Path:
        """Ruta al archivo GeoJSON de etiquetas de una fecha ISO."""
        return self.labels_dir / f"{_format_scene_date(scene_date)}_labels.geojson"
