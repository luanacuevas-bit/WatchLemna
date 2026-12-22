"""Ciclo de vida de cada ejecución (Run y start_run) conforme a la Sección 9."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import getpass
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import joblib
import pandas as pd
import yaml

from lemna.config import ProjectConfig
from lemna.evaluation.metrics import SegmentationMetrics
from lemna.logging_utils import get_logger
from lemna.paths import ProjectPaths
from lemna.tracking.registry import append_to_registry

logger = get_logger(__name__)


def get_git_commit(repo_root: Path) -> str:
    """Devuelve el hash corto del commit actual o ``'nogit'`` si no hay repositorio Git."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip()
    except (subprocess.SubprocessError, OSError):
        return "nogit"


def is_git_dirty(repo_root: Path) -> bool:
    """Indica si existen cambios sin commit en el árbol de trabajo Git."""
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(output.strip())
    except (subprocess.SubprocessError, OSError):
        return False


class Run:
    """Representa una ejecución aislada bajo ``results/runs/<run_id>/``."""

    def __init__(
        self,
        run_id: str,
        level: str,
        experiment_name: str,
        paths: ProjectPaths,
        author: str,
        notes: str = "",
    ) -> None:
        self.run_id = run_id
        self.level = level.lower()
        self.experiment_name = experiment_name
        self.paths = paths
        self.author = author
        self.notes = notes
        self.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.status = "ok"
        self.git_commit = "nogit"
        self.git_dirty = False
        self.model_path: str | None = None
        self.scene_dates: list[str] = []
        self.metrics_payload: dict[str, Any] = {}

        self.run_dir = paths.runs_dir / run_id
        self.figures_dir = self.run_dir / "figures"
        self.predictions_dir = self.run_dir / "predictions"
        self.polygons_path = self.run_dir / "polygons.gpkg"

    @classmethod
    def create(
        cls,
        level: str,
        experiment_name: str,
        paths: ProjectPaths,
        author: str | None = None,
        notes: str = "",
    ) -> Run:
        """Crea la carpeta única del run evitando colisiones en el mismo minuto."""
        clean_level = level.lower().strip()
        clean_name = experiment_name.strip().replace(" ", "_")
        base_id = f"{time.strftime('%Y%m%d-%H%M')}_{clean_level}_{clean_name}"

        run_id = base_id
        suffix = 1
        while (paths.runs_dir / run_id).exists():
            run_id = f"{base_id}_{suffix:02d}"
            suffix += 1

        instance = cls(
            run_id=run_id,
            level=clean_level,
            experiment_name=clean_name,
            paths=paths,
            author=author or getpass.getuser(),
            notes=notes,
        )
        instance.run_dir.mkdir(parents=True, exist_ok=False)
        instance.figures_dir.mkdir(parents=True, exist_ok=True)
        instance.predictions_dir.mkdir(parents=True, exist_ok=True)
        return instance

    def save_config(self, config: ProjectConfig) -> Path:
        """Guarda una copia exacta de la configuración fusionada en ``config.yaml``."""
        out_path = self.run_dir / "config.yaml"
        out_path.write_text(
            yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return out_path

    def log_metrics(self, metrics: SegmentationMetrics | dict[str, Any]) -> Path:
        """Guarda ``metrics.json`` y, si ``metrics`` es ``SegmentationMetrics``, ``confusion_matrix.csv``."""
        if isinstance(metrics, SegmentationMetrics):
            payload = metrics.to_json_dict()
            self.save_confusion_matrix(metrics.confusion_matrix)
        else:
            payload = dict(metrics)

        payload["run_id"] = self.run_id
        self.metrics_payload = payload
        out_path = self.run_dir / "metrics.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    def save_confusion_matrix(self, confusion_df: pd.DataFrame) -> Path:
        """Guarda ``confusion_matrix.csv`` dentro de la carpeta del run."""
        out_path = self.run_dir / "confusion_matrix.csv"
        confusion_df.to_csv(out_path, index=True)
        return out_path

    def save_area_error(self, area_error_df: pd.DataFrame) -> Path:
        """Guarda ``area_error.csv`` dentro de la carpeta del run."""
        out_path = self.run_dir / "area_error.csv"
        area_error_df.to_csv(out_path, index=False)
        return out_path

    def save_model(self, model: Any, suffix: str = ".joblib") -> Path:
        """Guarda el artefacto del modelo en ``models/<nivel>/<run_id>.<ext>``."""
        target_dir = self.paths.models_dir / self.level
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{self.run_id}{suffix}"
        if suffix == ".joblib":
            joblib.dump(model, out_path)
        else:
            import torch

            state = model.state_dict() if hasattr(model, "state_dict") else model
            torch.save(state, out_path)
        self.model_path = str(out_path)
        return out_path

    def save_figure(self, figure: Any, filename: str, dpi: int = 150) -> Path:
        """Guarda una figura matplotlib en ``figures/<filename>``."""
        out_path = self.figures_dir / filename
        figure.savefig(out_path, dpi=dpi, bbox_inches="tight")
        return out_path

    def save_meta(
        self,
        stage: str,
        git_commit: str,
        git_dirty: bool,
        duration_s: float,
    ) -> Path:
        """Escribe ``meta.json`` con toda la procedencia reproducible del run."""
        self.git_commit = git_commit
        self.git_dirty = git_dirty
        meta_payload = {
            "run_id": self.run_id,
            "stage": stage,
            "level": self.level,
            "experiment_name": self.experiment_name,
            "author": self.author,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "started_at": self.started_at,
            "duration_s": round(duration_s, 2),
            "scene_dates": self.scene_dates,
            "model_path": self.model_path,
            "status": self.status,
            "notes": self.notes,
        }
        out_path = self.run_dir / "meta.json"
        out_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path


@contextmanager
def start_run(
    stage: str,
    level: str,
    config: ProjectConfig,
    paths: ProjectPaths | None = None,
    author: str | None = None,
    notes: str = "",
) -> Iterator[Run]:
    """Crea la carpeta del run, guarda la config y registra el resultado al cerrar.

    Parameters
    ----------
    stage : str
        Nombre del notebook o etapa (p. ej. ``06_train_pixel_model``).
    level : str
        Nivel del modelo (``n1``, ``n2`` o ``n3``).
    config : ProjectConfig
        Configuración tipada fusionada del experimento.
    paths : ProjectPaths or None, optional
        Rutas del proyecto; si se omite se deriva desde ``config``.
    author : str or None, optional
        Autor del experimento (por defecto el usuario del sistema).
    notes : str, optional
        Observaciones breves registradas en ``experiments.csv``.

    Yields
    ------
    Run
        Manejador del run activo.
    """
    resolved_paths = paths or ProjectPaths.from_config(config)
    run = Run.create(
        level=level,
        experiment_name=config.experiment_name,
        paths=resolved_paths,
        author=author,
        notes=notes,
    )
    run.save_config(config)
    start_time = time.time()
    try:
        yield run
        if run.status not in {"final", "discarded"}:
            run.status = "ok"
    except Exception:
        run.status = "failed"
        raise
    finally:
        run.save_meta(
            stage=stage,
            git_commit=get_git_commit(resolved_paths.repo_root),
            git_dirty=is_git_dirty(resolved_paths.repo_root),
            duration_s=time.time() - start_time,
        )
        append_to_registry(run)
