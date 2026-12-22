# Lemna Titicaca — Arquitectura de Obtención de Datos y Entrenamiento

Proyecto reproducible 100% open source para detección y segmentación de *Lemna* en la Bahía de Puno y la desembocadura del río Coata (Lago Titicaca) con Sentinel-2 L2A, implementado estrictamente según `ARQUITECTURA_DESARROLLO.md`.

## Instalación

```bash
conda env create -f environment.yml
conda activate lemna-titicaca
make setup
```

## Ejecución del pipeline

```bash
make data        # 01_download_s2 -> 02_preprocess_scenes -> 03_compute_indices
make baseline    # 04_threshold_baseline (run n1)
make dataset     # 05_build_dataset (pixels, patches, split.json)
make train       # 06_train_pixel_model (run n2; añadir ENABLE_UNET=1 para 07_train_unet)
make evaluate    # 08_postprocess_polygons -> 09_evaluate_models -> results/final/
make timeseries  # 10_coverage_timeseries
make test        # pytest + ruff
```

## Convenciones clave
- Identificadores y archivos en inglés (`snake_case`); docstrings NumPy y Markdown en español.
- Configuración externa y tipada en `configs/*.yaml` → `src/lemna/config.py`.
- Todos los runs dejan carpeta propia en `results/runs/<run_id>/` y fila en `results/experiments.csv`.
