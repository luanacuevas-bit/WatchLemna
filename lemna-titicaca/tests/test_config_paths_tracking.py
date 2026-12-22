"""Tests de config.py (dataclasses), paths.py (local vs Colab) y tracking (run ficticio)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lemna.config import load_config
from lemna.evaluation.metrics import compute_segmentation_metrics
from lemna.paths import ProjectPaths
from lemna.tracking.registry import load_registry, promote_run
from lemna.tracking.run import start_run


def test_load_config_validates_and_merges_yaml(project_root_dir: Path):
    cfg = load_config(
        "configs/base.yaml",
        "configs/pixel_model/rf_bands_indices.yaml",
        root_dir=project_root_dir,
    )
    assert cfg.experiment_name == "rf_bands_indices"
    assert cfg.random_seed == 42
    assert cfg.pixel_model.algorithm == "random_forest"
    assert "fai" in cfg.pixel_model.features


def test_load_config_rejects_unknown_yaml_key(tmp_path: Path, project_root_dir: Path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("threshold:\n  clave_inventada: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Claves desconocidas"):
        load_config("configs/base.yaml", bad_yaml, root_dir=project_root_dir)


def test_project_paths_local_vs_colab(project_root_dir: Path):
    cfg = load_config("configs/base.yaml", root_dir=project_root_dir)
    local_paths = ProjectPaths.from_config(cfg, force_colab=False)
    colab_paths = ProjectPaths.from_config(cfg, force_colab=True)

    assert local_paths.storage_root == project_root_dir
    assert str(colab_paths.runs_dir).replace("\\", "/").startswith("/content/drive/MyDrive/lemna-titicaca")
    # labels y experiments.csv siempre permanecen en el repositorio Git
    assert colab_paths.labels_dir == project_root_dir / "data" / "labels"
    assert colab_paths.experiments_file == project_root_dir / "results" / "experiments.csv"


def test_tracking_start_run_writes_artifacts_and_promotes(tmp_path: Path, project_root_dir: Path):
    cfg = load_config(
        "configs/base.yaml",
        "configs/pixel_model/rf_bands_indices.yaml",
        root_dir=project_root_dir,
    )
    isolated_paths = ProjectPaths(repo_root=tmp_path, storage_root=tmp_path)

    with start_run(
        stage="06_train_pixel_model",
        level="n2",
        config=cfg,
        paths=isolated_paths,
        author="tester",
        notes="run ficticio semana 1",
    ) as run:
        metrics = compute_segmentation_metrics(
            y_true=[0, 0, 1, 1, 2, 2, 3, 3],
            y_pred=[0, 0, 1, 1, 2, 2, 3, 3],
            run_id=run.run_id,
            evaluated_on="test",
            split_hash="a3f9c100",
        )
        run.log_metrics(metrics)
        run_id = run.run_id

    run_dir = isolated_paths.runs_dir / run_id
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "meta.json").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "confusion_matrix.csv").exists()

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "ok"
    assert "git_dirty" in meta

    registry_df = load_registry(isolated_paths.experiments_file)
    assert len(registry_df) == 1
    assert registry_df.loc[0, "run_id"] == run_id
    assert registry_df.loc[0, "lemna_iou"] == 1.0
    assert registry_df.loc[0, "status"] == "ok"

    promote_run(run_id, isolated_paths)
    promoted_df = load_registry(isolated_paths.experiments_file)
    assert promoted_df.loc[0, "status"] == "final"
    assert (isolated_paths.final_dir / "tables" / f"{run_id}_metrics.json").exists()
