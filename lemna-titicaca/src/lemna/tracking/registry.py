"""Registro central de runs en results/experiments.csv y promoción a results/final/."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
from typing import TYPE_CHECKING

import pandas as pd

from lemna.logging_utils import get_logger
from lemna.paths import ProjectPaths

if TYPE_CHECKING:
    from lemna.tracking.run import Run

logger = get_logger(__name__)

REGISTRY_COLUMNS: tuple[str, ...] = (
    "run_id",
    "started_at",
    "author",
    "git_commit",
    "level",
    "experiment_name",
    "split_hash",
    "lemna_iou",
    "lemna_f1",
    "area_mae_ha",
    "status",
    "notes",
)


def append_to_registry(run: Run, registry_path: Path | None = None) -> Path:
    """Agrega una fila al registro central ``results/experiments.csv``.

    Parameters
    ----------
    run : Run
        Instancia de ejecución cerrada (exitosa o fallida).
    registry_path : Path or None, optional
        Ruta alternativa del CSV; por defecto ``run.paths.experiments_file``.

    Returns
    -------
    Path
        Ruta del archivo CSV actualizado.
    """
    target_path = registry_path or run.paths.experiments_file
    target_path.parent.mkdir(parents=True, exist_ok=True)
    should_write_header = not target_path.exists() or target_path.stat().st_size == 0

    lemna_metrics = run.metrics_payload.get("per_class", {}).get("lemna", {})
    area_error = run.metrics_payload.get("area_error_ha", {})

    row = {
        "run_id": run.run_id,
        "started_at": run.started_at,
        "author": run.author,
        "git_commit": run.git_commit,
        "level": run.level,
        "experiment_name": run.experiment_name,
        "split_hash": run.metrics_payload.get("split_hash", ""),
        "lemna_iou": lemna_metrics.get("iou", ""),
        "lemna_f1": lemna_metrics.get("f1", ""),
        "area_mae_ha": area_error.get("mae", ""),
        "status": run.status,
        "notes": run.notes,
    }

    with target_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REGISTRY_COLUMNS))
        if should_write_header:
            writer.writeheader()
        writer.writerow(row)
    logger.info("Run %s registrado en %s (status=%s)", run.run_id, target_path, run.status)
    return target_path


def load_registry(registry_path: Path) -> pd.DataFrame:
    """Carga ``results/experiments.csv`` como ``DataFrame``."""
    if not registry_path.exists():
        return pd.DataFrame(columns=list(REGISTRY_COLUMNS))
    return pd.read_csv(registry_path)


def promote_run(run_id: str, paths: ProjectPaths) -> Path:
    """Marca un run como ``status='final'`` y copia sus artefactos a ``results/final/``.

    Parameters
    ----------
    run_id : str
        Identificador exacto del run presente en ``experiments.csv``.
    paths : ProjectPaths
        Rutas resueltas del proyecto.

    Returns
    -------
    Path
        Carpeta ``results/final/`` actualizada.
    """
    registry_df = load_registry(paths.experiments_file)
    if run_id not in set(registry_df["run_id"]):
        raise ValueError(f"run_id '{run_id}' no encontrado en {paths.experiments_file}")

    registry_df.loc[registry_df["run_id"] == run_id, "status"] = "final"
    registry_df.to_csv(paths.experiments_file, index=False)

    run_dir = paths.runs_dir / run_id
    tables_dir = paths.final_dir / "tables"
    figures_dir = paths.final_dir / "figures"
    layers_dir = paths.final_dir / "layers"
    for out_dir in (tables_dir, figures_dir, layers_dir):
        out_dir.mkdir(parents=True, exist_ok=True)

    for table_name in ("metrics.json", "confusion_matrix.csv", "area_error.csv", "config.yaml"):
        src_file = run_dir / table_name
        if src_file.exists():
            shutil.copy2(src_file, tables_dir / f"{run_id}_{table_name}")

    polygons_src = run_dir / "polygons.gpkg"
    if polygons_src.exists():
        shutil.copy2(polygons_src, layers_dir / "lemna_polygons.gpkg")

    run_figures_dir = run_dir / "figures"
    if run_figures_dir.exists():
        for fig_file in run_figures_dir.glob("*"):
            if fig_file.is_file():
                shutil.copy2(fig_file, figures_dir / f"{run_id}_{fig_file.name}")

    logger.info("Run %s promovido a results/final/", run_id)
    return paths.final_dir
