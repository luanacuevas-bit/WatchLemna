"""Orquestador de punta a punta del pipeline Lemna Titicaca mediante papermill."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

STAGE_NOTEBOOKS: dict[str, list[str]] = {
    "data": [
        "notebooks/01_download_s2.ipynb",
        "notebooks/02_preprocess_scenes.ipynb",
        "notebooks/03_compute_indices.ipynb",
    ],
    "baseline": [
        "notebooks/04_threshold_baseline.ipynb",
    ],
    "dataset": [
        "notebooks/05_build_dataset.ipynb",
    ],
    "train": [
        "notebooks/06_train_pixel_model.ipynb",
    ],
    "evaluate": [
        "notebooks/08_postprocess_polygons.ipynb",
        "notebooks/09_evaluate_models.ipynb",
    ],
    "timeseries": [
        "notebooks/10_coverage_timeseries.ipynb",
    ],
}

UNET_NOTEBOOK = "notebooks/07_train_unet.ipynb"


def execute_stage_notebooks(
    notebook_paths: list[str],
    output_dir: Path,
    parameters: dict[str, object] | None = None,
    dry_run: bool = False,
) -> None:
    """Ejecuta en orden la lista de notebooks de una etapa usando papermill."""
    if dry_run:
        for nb_str in notebook_paths:
            print(f"[DRY-RUN] {nb_str} -> {output_dir / Path(nb_str).name}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    import papermill as pm

    for nb_str in notebook_paths:
        in_path = Path(nb_str)
        out_path = output_dir / in_path.name
        pm.execute_notebook(str(in_path), str(out_path), parameters=parameters or {})


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI para ejecutar etapas individuales o el flujo completo."""
    parser = argparse.ArgumentParser(description="Pipeline reproducible Lemna Titicaca")
    parser.add_argument(
        "--stage",
        choices=["data", "baseline", "dataset", "train", "evaluate", "timeseries", "all"],
        default="all",
    )
    parser.add_argument("--enable-unet", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/runs/_executed_notebooks"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    stages = (
        ["data", "baseline", "dataset", "train", "evaluate", "timeseries"]
        if args.stage == "all"
        else [args.stage]
    )
    selected: list[str] = []
    for stage_name in stages:
        selected.extend(STAGE_NOTEBOOKS[stage_name])
        if stage_name == "train" and args.enable_unet:
            selected.append(UNET_NOTEBOOK)

    execute_stage_notebooks(selected, args.output_dir, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
