"""Utilidades de diagnóstico del entorno, paquetes, disco y AOI para Notebook 00."""

from __future__ import annotations

from collections.abc import Sequence
import importlib
from pathlib import Path
import shutil
from typing import Any

import pandas as pd

from lemna.paths import ProjectPaths


def build_package_report(required_packages: Sequence[str]) -> pd.DataFrame:
    """Verifica la disponibilidad y versión de los paquetes requeridos."""
    rows: list[dict[str, Any]] = []
    for pkg in required_packages:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "ok")
            rows.append({"package": pkg, "version": str(version), "is_ok": True})
        except ImportError as exc:
            rows.append({"package": pkg, "version": f"MISSING ({exc})", "is_ok": False})
    return pd.DataFrame(rows)


def build_project_dirs(paths: ProjectPaths) -> None:
    """Crea la estructura de directorios requerida por el pipeline."""
    for d in (
        paths.raw_s2_dir,
        paths.interim_dir,
        paths.labels_dir,
        paths.processed_dir,
        paths.pixels_dir,
        paths.patches_dir,
        paths.runs_dir,
        paths.final_dir / "tables",
        paths.final_dir / "figures",
        paths.final_dir / "layers",
        paths.models_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)


def compute_aoi_summary(aoi_gdf: Any, target_crs: str) -> dict[str, Any]:
    """Calcula área en km² y caja delimitadora proyectada del AOI."""
    proj = aoi_gdf.to_crs(target_crs)
    area_km2 = float(proj.geometry.area.sum() / 1e6)
    bounds_wgs84 = [round(float(v), 5) for v in aoi_gdf.to_crs("EPSG:4326").total_bounds]
    return {
        "features": int(len(aoi_gdf)),
        "area_km2": round(area_km2, 2),
        "target_crs": target_crs,
        "bbox_wgs84": bounds_wgs84,
    }


def compute_free_disk_gb(path: Path) -> float:
    """Retorna el espacio libre en disco (GB) para la ruta dada."""
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    return float(usage.free / (1024**3))
