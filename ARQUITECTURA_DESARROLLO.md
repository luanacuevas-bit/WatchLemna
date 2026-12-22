# Arquitectura de desarrollo — Lemna Titicaca

**Proyecto:** Detección y segmentación de Lemna en la bahía de Puno con Sentinel-2
**Base:** *Plan de desarrollo* (18 nov 2026) — 6 semanas, 3 integrantes, niveles de segmentación 1 → 2 → 3
**Objetivo de este documento:** definir la estructura completa del proyecto para la **obtención de datos y el entrenamiento**, junto con la nomenclatura y las prácticas de código limpio que todo el equipo debe seguir.

### Alcance

| Incluido | Fuera de este documento |
|---|---|
| Descarga y preprocesamiento de Sentinel-2 L2A y variables externas | Mapa web (Leaflet/folium, GitHub Pages) |
| Índices espectrales y línea base por umbral (Nivel 1) | Maquetación del informe y del póster |
| Construcción del dataset etiquetado y partición | |
| Entrenamiento Random Forest/XGBoost (Nivel 2) y U-Net opcional (Nivel 3) | |
| Postproceso a polígonos, evaluación, validación y serie temporal | |
| Registro y colección de resultados de cada experimento | |

El producto final de esta arquitectura es la carpeta `results/final/`: tablas, figuras y capas que luego consumen el informe o cualquier visualización.

---

## 1. Principios de diseño

1. **Notebooks delgados, paquete `lemna` grueso.** Los notebooks orquestan y muestran; toda la lógica (descarga, máscaras, índices, features, modelos, métricas) vive en funciones de `src/lemna/`. El mismo código corre en Colab, en la laptop y en los tests.
2. **Una etapa = un notebook = un hito.** Cada notebook declara sus entradas y salidas y solo lee archivos producidos por la etapa anterior.
3. **Configuración fuera del código.** AOI, fechas, umbrales e hiperparámetros viven en `configs/*.yaml`. Un experimento nuevo es un YAML nuevo, no celdas editadas.
4. **Todo entrenamiento o evaluación es un *run*** con identificador único, carpeta propia y una fila en `results/experiments.csv`. Ningún número del informe sale de algo que no sea un run.
5. **Siempre hay un resultado entregable.** El Nivel 1 es la línea base contra la que se comparan los niveles 2 y 3.
6. **Reproducible con poco cómputo.** Recortes de la bahía en una grilla fija (10 m, EPSG:32719 – UTM 19S), semillas fijas y formatos ligeros (COG, GeoJSON, GeoParquet).
7. **El código se escribe para ser leído por los compañeros.** Las reglas de la sección 6 (nomenclatura) y la sección 7 (código limpio) son obligatorias y se verifican en cada pull request.

---

## 2. Vista general del flujo

```
                    configs/*.yaml  (parámetros de cada etapa)
                           │
 ┌─────────────── OBTENCIÓN DE DATOS ───────────────┐
 │                                                   │
 │ [01 download] → [02 preprocess] → [03 indices]    │
 │  data/raw         data/interim      data/interim  │
 └───────────────────────────────────────┬──────────┘
                                         │
                ┌────────────────────────┼──────────────── ENTRENAMIENTO ─┐
                │                        ▼                                 │
                │   [04 threshold_baseline] ─────────────► run N1          │
                │                                                          │
 data/labels ──►│   [05 build_dataset] → data/processed (+ split.json)     │
   (QGIS)       │          │                    │                          │
                │          ▼                    ▼                          │
                │   [06 train_pixel_model]  [07 train_unet] (opcional)     │
                │        run N2                run N3                      │
                └──────────┬────────────────────┬─────────────────────────┘
                           ▼                    ▼
                ┌──────────── RESULTADOS ─────────────────────────────────┐
                │ [08 postprocess_polygons]  máscara → polígonos (ha)      │
                │ [09 evaluate_models]       N1 vs N2 vs N3, validación    │
                │ [10 coverage_timeseries]   serie de cobertura + clima    │
                │                    ▼                                     │
                │            results/final/                                │
                └──────────────────────────────────────────────────────────┘
```

---

## 3. Estructura completa del repositorio

```
lemna-titicaca/
│
├── README.md                     # qué es, cómo instalar, cómo correr el pipeline
├── LICENSE                       # MIT o CC-BY-4.0
├── pyproject.toml                # paquete `lemna` + configuración de ruff, pytest
├── environment.yml               # entorno conda con versiones fijadas
├── Makefile                      # atajos: make data, make train, make evaluate, make test
├── .gitignore
├── .pre-commit-config.yaml       # ruff, ruff-format, nbstripout, check-yaml
│
├── configs/                      # ── PARÁMETROS (en Git) ──
│   ├── base.yaml                 # AOI, CRS, resolución, fechas, rutas raíz, semilla
│   ├── download.yaml             # catálogo STAC, colección, % nubes máx., bandas
│   ├── preprocess.yaml           # clases SCL a enmascarar, fuente de máscara de agua, buffer de orilla
│   ├── threshold.yaml            # N1: índices y umbrales
│   ├── dataset.yaml              # clases, tamaño de bloque espacial, fechas de test, tamaño de parche
│   ├── pixel_model/
│   │   ├── rf_bands.yaml         # N2: una config por experimento (ablación)
│   │   ├── rf_bands_indices.yaml
│   │   ├── rf_bands_indices_texture.yaml
│   │   └── xgb_bands_indices_texture.yaml
│   ├── unet/
│   │   └── unet_resnet18_4bands.yaml
│   └── postprocess.yaml          # área mínima, kernel morfológico, cortes de densidad FAI
│
├── data/                         # ── DATOS (solo aoi/, labels/ y reference/ en Git) ──
│   ├── aoi/
│   │   └── puno_bay.geojson      # polígono del área de estudio
│   ├── raw/
│   │   ├── s2/<YYYY-MM-DD>/      # bandas S2 L2A recortadas al AOI, tal como se descargan
│   │   ├── s1/<YYYY-MM-DD>/      # (opcional) Sentinel-1 para fechas nubladas
│   │   └── s2_catalog.csv        # inventario: fecha, id de escena, % nubes, procesamiento
│   ├── external/
│   │   ├── jrc_gsw/              # máscara de lago (JRC Global Surface Water)
│   │   ├── era5_land/            # viento, temperatura
│   │   ├── chirps/               # lluvia
│   │   └── lake_level/           # SENAMHI / ALT
│   ├── interim/
│   │   └── <YYYY-MM-DD>/
│   │       ├── reflectance.tif   # stack multibanda, reflectancia en [0, 1], float32
│   │       ├── water_mask.tif    # uint8 {0,1}
│   │       ├── cloud_mask.tif    # uint8 {0,1}
│   │       └── indices.tif       # NDVI, FAI, NDAVI (una banda cada uno, con descripción)
│   ├── labels/
│   │   └── <YYYY-MM-DD>_labels.geojson   # polígonos de QGIS (campo `class_id`)
│   ├── reference/
│   │   ├── field_points.geojson  # puntos de campo
│   │   └── drone/<YYYY-MM-DD>_drone.geojson
│   └── processed/
│       ├── split.json            # en Git: asignación de bloques y fechas a train/val/test
│       ├── pixels/
│       │   └── <YYYY-MM-DD>_pixels.parquet   # una fila por píxel etiquetado
│       └── patches/
│           └── <YYYY-MM-DD>_patches.npz      # arrays X (N,C,64,64), y (N,64,64)
│
├── notebooks/                    # ── ORQUESTACIÓN (en Git, sin outputs) ──
│   ├── 00_setup_environment.ipynb
│   ├── 01_download_s2.ipynb
│   ├── 02_preprocess_scenes.ipynb
│   ├── 03_compute_indices.ipynb
│   ├── 04_threshold_baseline.ipynb
│   ├── 05_build_dataset.ipynb
│   ├── 06_train_pixel_model.ipynb
│   ├── 07_train_unet.ipynb
│   ├── 08_postprocess_polygons.ipynb
│   ├── 09_evaluate_models.ipynb
│   ├── 10_coverage_timeseries.ipynb
│   └── sandbox/                  # exploración personal: <iniciales>_<tema>.ipynb
│
├── src/lemna/                    # ── CÓDIGO REUTILIZABLE (paquete instalable) ──
│   ├── __init__.py
│   ├── constants.py              # nombres de bandas, longitudes de onda, ids de clase, CRS
│   ├── config.py                 # carga y fusión de YAML → dataclasses
│   ├── paths.py                  # todas las rutas del proyecto; detecta Colab
│   ├── logging_utils.py          # logger común
│   ├── io/
│   │   ├── raster.py             # read_raster, write_cog
│   │   └── vector.py             # read_vector, write_geojson, write_gpkg
│   ├── acquisition/
│   │   ├── stac_search.py        # search_s2_items
│   │   ├── s2_download.py        # download_s2_scene
│   │   └── external_data.py      # download_era5, download_chirps
│   ├── preprocessing/
│   │   ├── reflectance.py        # scale_reflectance (incluye offset de baseline 04.00)
│   │   ├── cloud_mask.py         # build_cloud_mask desde SCL
│   │   ├── water_mask.py         # build_water_mask desde JRC + buffer de orilla
│   │   └── scene_quality.py      # compute_valid_fraction, select_valid_scenes
│   ├── features/
│   │   ├── spectral_indices.py   # compute_ndvi, compute_fai, compute_ndavi
│   │   ├── texture.py            # compute_local_mean, compute_local_std
│   │   └── feature_matrix.py     # build_feature_matrix
│   ├── dataset/
│   │   ├── labels.py             # rasterize_labels
│   │   ├── spatial_split.py      # assign_spatial_blocks, build_split
│   │   └── patches.py            # extract_patches
│   ├── models/
│   │   ├── threshold.py          # ThresholdClassifier (N1)
│   │   ├── pixel_classifier.py   # build_pixel_classifier, train_pixel_classifier (N2)
│   │   └── unet.py               # build_unet, train_unet (N3)
│   ├── postprocessing/
│   │   ├── morphology.py         # clean_mask, remove_small_objects
│   │   └── vectorize.py          # mask_to_polygons, add_polygon_attributes
│   ├── evaluation/
│   │   ├── metrics.py            # compute_segmentation_metrics, compute_area_error
│   │   └── validation.py         # compare_with_reference
│   ├── tracking/
│   │   ├── run.py                # clase Run, start_run
│   │   └── registry.py           # append_to_registry, load_registry, promote_run
│   └── visualization/
│       ├── composites.py         # plot_true_color, plot_false_color
│       └── evaluation_plots.py   # plot_confusion_matrix, plot_feature_importance
│
├── tests/                        # espejo de src/lemna/
│   ├── conftest.py               # fixtures: raster sintético 10×10, GeoDataFrame mínimo
│   ├── features/test_spectral_indices.py
│   ├── dataset/test_spatial_split.py
│   ├── evaluation/test_metrics.py
│   └── postprocessing/test_vectorize.py
│
├── models/                       # ── ARTEFACTOS (fuera de Git: Drive o Git LFS) ──
│   ├── n2/<run_id>.joblib
│   └── n3/<run_id>/{best.pt, last.pt}
│
├── results/
│   ├── experiments.csv           # en Git: registro central de runs
│   ├── runs/<run_id>/            # fuera de Git: una carpeta por ejecución
│   └── final/                    # en Git: resultados promovidos
│       ├── tables/
│       ├── figures/
│       └── layers/               # lemna_polygons.gpkg, coverage_timeseries.csv
│
└── docs/
    ├── ARQUITECTURA_DESARROLLO.md   # este documento
    ├── labeling_guide.md            # cómo etiquetar en QGIS (clases, ejemplos)
    └── meeting_notes/<YYYY-MM-DD>.md
```

### Qué entra en Git

| En Git | Fuera de Git (Drive compartido o Git LFS) |
|---|---|
| `src/`, `tests/`, `notebooks/` (sin outputs), `configs/` | `data/raw/`, `data/external/`, `data/interim/` |
| `data/aoi/`, `data/labels/`, `data/reference/`, `data/processed/split.json` | `data/processed/pixels/`, `data/processed/patches/` |
| `results/experiments.csv`, `results/final/` | `results/runs/`, `models/` |

---

## 4. Capas de datos y contratos

Cada capa tiene un contrato fijo. Las funciones que escriben una capa lo garantizan y las que la leen pueden asumirlo.

| Capa | Formato | CRS / grilla | Tipo y valores | Nodata | Produce |
|---|---|---|---|---|---|
| `raw/s2` | GeoTIFF por banda (`B02.tif`…) | original del tile, recortado al AOI | `uint16`, DN sin escalar | 0 | notebook 01 |
| `interim/reflectance.tif` | COG multibanda | EPSG:32719, 10 m, grilla del AOI | `float32`, reflectancia [0, 1] | `NaN` | notebook 02 |
| `interim/*_mask.tif` | COG | igual | `uint8`, {0, 1} | 255 | notebook 02 |
| `interim/indices.tif` | COG, una banda por índice | igual | `float32` | `NaN` | notebook 03 |
| `labels/*.geojson` | GeoJSON | EPSG:4326 (por QGIS) | campo `class_id: int` | — | equipo en QGIS |
| `processed/pixels` | GeoParquet | EPSG:32719 | columnas de features + `class_id`, `block_id`, `date`, `split` | filas sin NaN | notebook 05 |
| `processed/patches` | `.npz` | — | `X: float32 (N,C,64,64)`, `y: uint8 (N,64,64)` | `y = 255` se ignora | notebook 05 |

Reglas de los contratos:
- Las bandas del stack siguen siempre el orden de `constants.S2_BANDS`; cada banda del COG lleva su nombre como descripción.
- La conversión DN → reflectancia se hace **una sola vez**, en `preprocessing/reflectance.py`, aplicando el offset `-1000` en escenas con baseline de procesamiento ≥ 04.00 (desde enero de 2022).
- Toda función que lee un raster valida CRS y forma; si no coinciden con el contrato, lanza un error explícito (sección 7.5).

---

## 5. Notebooks por etapa

| # | Notebook | Rol responsable | Entradas | Salidas | Hito |
|---|---|---|---|---|---|
| 00 | `00_setup_environment` | Datos | `configs/base.yaml` | entorno verificado, Drive montado (Colab) | S1 |
| 01 | `01_download_s2` | Datos | `base.yaml`, `download.yaml`, `data/aoi/` | `data/raw/s2/`, `s2_catalog.csv` | S1 – Entorno listo |
| 02 | `02_preprocess_scenes` | Datos | `data/raw/`, `jrc_gsw/`, `preprocess.yaml` | `interim/<fecha>/{reflectance,water_mask,cloud_mask}.tif`, `valid_scenes.csv` | S2 – Datos preprocesados |
| 03 | `03_compute_indices` | Datos | `interim/<fecha>/reflectance.tif` | `interim/<fecha>/indices.tif` | S2–S3 |
| 04 | `04_threshold_baseline` | Datos | `indices.tif`, máscaras, `threshold.yaml` | **run N1** | S3 – Línea base |
| 05 | `05_build_dataset` | Segmentación (etiquetan los 3) | `labels/`, `interim/`, `dataset.yaml` | `processed/pixels/`, `processed/patches/`, `split.json` | S4 |
| 06 | `06_train_pixel_model` | Segmentación | `processed/pixels/`, `pixel_model/*.yaml` | **runs N2** + `models/n2/` | S5 – Modelo |
| 07 | `07_train_unet` (opcional) | Segmentación | `processed/patches/`, `unet/*.yaml` | **runs N3** + `models/n3/` | S5 |
| 08 | `08_postprocess_polygons` | Segmentación | predicciones de un run, `postprocess.yaml` | `polygons.gpkg` dentro del run | S5 |
| 09 | `09_evaluate_models` | Validación | runs N1/N2/N3, `data/reference/` | tabla comparativa, validación, runs promovidos a `final` | S6 |
| 10 | `10_coverage_timeseries` | Validación | polígonos del run final, `data/external/` | `coverage_timeseries.csv`, correlaciones con clima | S6 – Entrega |

### 5.1 Plantilla obligatoria

Todos los notebooks tienen las mismas secciones, con encabezados Markdown idénticos:

```markdown
# 06 · Entrenamiento del modelo por píxel (Nivel 2)
**Propósito:** entrenar RF/XGBoost sobre el dataset de píxeles y registrar el run.
**Entradas:** data/processed/pixels/, data/processed/split.json, configs/pixel_model/<exp>.yaml
**Salidas:** results/runs/<run_id>/, models/n2/<run_id>.joblib
**Responsable:** rol Segmentación
```

```python
# %% [1] Parámetros — ÚNICA celda que se edita entre experimentos
EXPERIMENT_CONFIG = "configs/pixel_model/rf_bands_indices.yaml"

# %% [2] Setup
from lemna.config import load_config
from lemna.paths import ProjectPaths
from lemna.tracking.run import start_run
from lemna.dataset.spatial_split import load_split
from lemna.models.pixel_classifier import train_pixel_classifier
from lemna.evaluation.metrics import compute_segmentation_metrics

config = load_config("configs/base.yaml", EXPERIMENT_CONFIG)
paths = ProjectPaths.from_config(config)

# %% [3] Entradas
pixels_df = load_pixel_dataset(paths.pixels_dir)
split = load_split(paths.split_file)
train_df, test_df = split.apply(pixels_df)

# %% [4] Proceso + registro
with start_run(stage="06_train_pixel_model", level="n2", config=config) as run:
    classifier = train_pixel_classifier(train_df, config.pixel_model)
    metrics = compute_segmentation_metrics(test_df.class_id, classifier.predict(test_df))
    run.log_metrics(metrics)
    run.save_model(classifier)

# %% [5] Diagnóstico visual
plot_confusion_matrix(metrics.confusion_matrix)
```

### 5.2 Reglas de notebooks
- Sin definiciones de funciones de más de ~5 líneas: si hace falta una función, va a `src/lemna/`.
- Sin rutas escritas a mano: siempre `paths.<atributo>`.
- Sin números sueltos: todo valor ajustable va en la config.
- Antes de cada commit: *Restart & Run All* sin errores; `nbstripout` elimina los outputs.
- Los notebooks de `sandbox/` nunca se importan ni se citan en resultados.

---

## 6. Nomenclatura

### 6.1 Idioma
| Elemento | Idioma | Ejemplo |
|---|---|---|
| Identificadores de código (módulos, funciones, variables, clases) | **inglés** | `compute_fai`, `water_mask` |
| Nombres de archivos y carpetas | **inglés**, sin tildes ni espacios ni `ñ` | `02_preprocess_scenes.ipynb` |
| Docstrings, comentarios, Markdown de notebooks | español | `"""Calcula el Floating Algae Index."""` |
| Mensajes de commit, issues, pull requests | español | `feat(features): agrega cálculo de NDAVI` |

*Por qué:* las librerías (rasterio, scikit-learn) están en inglés y mezclar idiomas dentro de una misma línea de código dificulta la lectura; los caracteres especiales en rutas rompen scripts en Windows y Colab.

### 6.2 Estilos por tipo de elemento

| Elemento | Estilo | Ejemplo |
|---|---|---|
| Paquete / módulo | `snake_case`, sustantivo | `spectral_indices.py`, `cloud_mask.py` |
| Función | `snake_case`, **verbo + objeto** | `build_water_mask`, `train_pixel_classifier` |
| Variable | `snake_case`, sustantivo descriptivo | `valid_scene_dates` |
| Constante | `UPPER_SNAKE_CASE` en `constants.py` | `S2_BANDS`, `CLASS_IDS`, `TARGET_CRS` |
| Clase / dataclass | `PascalCase`, sustantivo | `ThresholdClassifier`, `PixelModelConfig` |
| Privado del módulo | prefijo `_` | `_read_scl_band` |
| Booleano | `is_`, `has_`, `should_` | `is_cloudy`, `has_reference` |
| Clave de YAML | `snake_case` | `min_object_area_m2` |
| Notebook | `NN_verbo_objeto.ipynb` | `06_train_pixel_model.ipynb` |
| Test | `test_<función>_<caso>` | `test_compute_fai_returns_nan_outside_water` |

### 6.3 Verbos estándar para funciones

Usar siempre el mismo verbo para el mismo tipo de acción permite adivinar qué hace una función sin abrirla.

| Verbo | Significado | Ejemplo |
|---|---|---|
| `search_` | consulta un catálogo remoto, no descarga | `search_s2_items` |
| `download_` | trae datos remotos a disco | `download_s2_scene` |
| `read_` / `write_` | E/S de un archivo, sin transformar | `read_raster`, `write_cog` |
| `load_` / `save_` | E/S de un objeto del dominio (dataset, modelo, split) | `load_split`, `save_model` |
| `compute_` | cálculo numérico puro | `compute_ndvi`, `compute_area_error` |
| `build_` | construye una estructura a partir de varias entradas | `build_feature_matrix`, `build_cloud_mask` |
| `extract_` | obtiene un subconjunto | `extract_patches` |
| `train_` / `predict_` / `evaluate_` | ciclo del modelo | `train_unet`, `evaluate_run` |
| `clean_` | corrige o filtra sin cambiar el tipo | `clean_mask` |
| `plot_` | genera una figura y la devuelve (no la guarda) | `plot_false_color` |

### 6.4 Sufijos de variables por tipo de dato

En geodatos el mismo concepto existe como array, raster, tabla o vector; el sufijo evita confusiones.

| Sufijo | Tipo | Ejemplo |
|---|---|---|
| `_path` / `_dir` | `pathlib.Path` a archivo / carpeta | `reflectance_path`, `labels_dir` |
| `_da` | `xarray.DataArray` | `reflectance_da` |
| `_arr` | `numpy.ndarray` | `nir_arr` |
| `_mask` | array booleano o {0,1} | `water_mask`, `cloud_mask` |
| `_df` | `pandas.DataFrame` | `pixels_df` |
| `_gdf` | `geopandas.GeoDataFrame` | `labels_gdf`, `polygons_gdf` |
| `_ha`, `_m2`, `_m`, `_nm` | unidades físicas | `area_ha`, `min_object_area_m2`, `shore_buffer_m`, `nir_wavelength_nm` |

Prohibido: `df`, `data`, `tmp`, `x2`, `final`, `aux`, `res`, `img` como nombres de variables que viven más de 3 líneas.

### 6.5 Nombres de bandas, índices y clases

Se definen **una sola vez** en `src/lemna/constants.py` y se importan en todo el proyecto:

```python
"""Constantes del dominio: bandas Sentinel-2, clases de etiqueta y CRS."""

TARGET_CRS = "EPSG:32719"          # UTM 19S, cubre la bahía de Puno
TARGET_RESOLUTION_M = 10

S2_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")

S2_WAVELENGTHS_NM = {"B04": 665.0, "B08": 842.0, "B11": 1610.0}

SCL_INVALID_CLASSES = (3, 8, 9, 10)  # sombra de nube, nube media, nube alta, cirro

CLASS_IDS = {"water": 0, "lemna": 1, "totora": 2, "cloud_shadow": 3}
IGNORE_CLASS_ID = 255
```

- Bandas: siempre con el nombre oficial de dos dígitos (`B02`, no `B2` ni `blue`).
- Índices: en minúscula en código (`ndvi`, `fai`, `ndavi`) y en mayúscula en texto y figuras.
- Clases: `water`, `lemna`, `totora`, `cloud_shadow`. Los ids numéricos solo se usan a través de `CLASS_IDS`.

### 6.6 Archivos de datos
- Fechas siempre en **ISO 8601**: `YYYY-MM-DD` (se ordenan solas alfabéticamente).
- Patrón: `<fecha>_<contenido>.<ext>` → `2026-05-14_labels.geojson`, `2026-05-14_pixels.parquet`.
- Dentro de una carpeta de fecha, el nombre describe el contenido: `reflectance.tif`, `water_mask.tif`.
- Formatos: rasters en COG (`.tif`), vectores en GeoJSON (editables en QGIS) o GeoPackage (`.gpkg`, salidas), tablas en Parquet (datos grandes) o CSV (registros y tablas finales).

### 6.7 Configuraciones
- Un archivo por experimento, nombrado por su contenido: `<modelo>_<features>.yaml` → `rf_bands_indices_texture.yaml`.
- Cada clave lleva la unidad si es física: `shore_buffer_m: 30`, `min_object_area_m2: 400`.
- `base.yaml` contiene lo común y las configs de experimento solo sobrescriben lo que cambia.

```yaml
# configs/pixel_model/rf_bands_indices.yaml
experiment_name: rf_bands_indices
pixel_model:
  algorithm: random_forest
  features: [B02, B03, B04, B05, B08, B8A, B11, B12, ndvi, fai, ndavi]
  n_estimators: 300
  max_depth: 20
  class_weight: balanced
  probability_threshold: 0.5
```

### 6.8 Runs, ramas, commits y versiones

| Elemento | Patrón | Ejemplo |
|---|---|---|
| `run_id` | `<YYYYMMDD-HHMM>_<nivel>_<experiment_name>` | `20261210-1530_n2_rf_bands_indices` |
| Nivel | `n1`, `n2`, `n3` | — |
| Estado del run | `ok`, `failed`, `discarded`, `final` | — |
| Rama de etapa | `stage/<NN>-<nombre>` | `stage/06-train-pixel-model` |
| Rama de experimento | `exp/<experiment_name>` | `exp/xgb_bands_indices_texture` |
| Rama de corrección | `fix/<tema>` | `fix/cloud-mask-shadows` |
| Commit | Conventional Commits: `<tipo>(<ámbito>): <resumen en imperativo>` | `feat(preprocessing): agrega máscara de sombras desde SCL` |
| Tipos de commit | `feat`, `fix`, `refactor`, `test`, `docs`, `data`, `exp`, `chore` | `exp(n2): ablación con textura 5×5` |
| Tag de hito | `v0.<semana>-<hito>` | `v0.3-baseline` |

---

## 7. Prácticas de código limpio

### 7.1 Funciones pequeñas y con una sola responsabilidad
- Una función hace **una** cosa y su nombre la describe completa. Si el nombre necesita "and", son dos funciones.
- Objetivo ≤ 30 líneas y ≤ 4 parámetros; si hacen falta más, se agrupan en una dataclass de configuración.
- **Cálculo separado de E/S.** Las funciones `compute_` y `build_` reciben arrays y devuelven arrays; leer y escribir disco ocurre en el borde (notebook o funciones `read_`/`write_`). Así se pueden testear sin archivos.

```python
# ❌ Mal: lee, calcula, enmascara y escribe en una sola función; ruta y números fijos
def fai(fecha):
    src = rasterio.open(f"C:/Users/ana/data/{fecha}/stack.tif")
    b4, b8, b11 = src.read(3), src.read(7), src.read(9)
    r = b8 - (b4 + (b11 - b4) * (842 - 665) / (1610 - 665))
    r[r < 0.02] = 0
    rasterio.open(f"C:/Users/ana/out/{fecha}_fai.tif", "w", **src.profile).write(r, 1)

# ✅ Bien: función pura, constantes con nombre, tipos y docstring
def compute_fai(red: np.ndarray, nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """Calcula el Floating Algae Index (Hu, 2009) sobre reflectancia en [0, 1].

    Parameters
    ----------
    red, nir, swir : np.ndarray
        Bandas B04, B08 y B11 con la misma forma.

    Returns
    -------
    np.ndarray
        FAI en float32; NaN donde alguna entrada es NaN.
    """
    red_nm, nir_nm, swir_nm = (S2_WAVELENGTHS_NM[b] for b in ("B04", "B08", "B11"))
    baseline = red + (swir - red) * (nir_nm - red_nm) / (swir_nm - red_nm)
    return (nir - baseline).astype(np.float32)
```

### 7.2 Tipos y docstrings
- Toda función pública lleva **type hints** en parámetros y retorno.
- Docstring en estilo **NumPy**, en español, con unidades y forma de los arrays (`(H, W)`, `(N, C, 64, 64)`).
- Los comentarios explican el **porqué**, no el qué: `# offset de baseline 04.00, ver nota ESA` sí; `# resta 1000` no.

### 7.3 Nada de números mágicos ni rutas fijas
- Valores del dominio físico → `constants.py` (longitudes de onda, clases SCL, CRS).
- Valores ajustables → YAML (umbrales, hiperparámetros, tamaños mínimos).
- Rutas → `paths.py`, construidas con `pathlib` a partir de la raíz del proyecto. Nunca `C:/Users/...`, nunca `"../data"` dentro de `src/`.

```python
@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def interim_dir(self) -> Path:
        return self.root / "data" / "interim"

    def reflectance_path(self, scene_date: date) -> Path:
        return self.interim_dir / scene_date.isoformat() / "reflectance.tif"

    @classmethod
    def from_config(cls, config: ProjectConfig) -> "ProjectPaths":
        root = Path("/content/drive/MyDrive/lemna-titicaca") if _is_colab() else config.project_root
        return cls(root)
```

### 7.4 Configuración tipada
`config.py` convierte el YAML en **dataclasses** inmutables. Un error de escritura en una clave falla al cargar, no a mitad de un entrenamiento de 40 minutos.

```python
@dataclass(frozen=True)
class ThresholdConfig:
    fai_min: float
    ndvi_min: float
```

### 7.5 Validación y errores
- Validar entradas al inicio de la función (*guard clauses*) y fallar con mensajes que digan qué se esperaba y qué llegó:
  `raise ValueError(f"CRS esperado {TARGET_CRS}, recibido {raster_crs} en {reflectance_path}")`
- Prohibido `except:` o `except Exception: pass`. Solo se capturan excepciones que se saben manejar (p. ej. reintentar una descarga ante `requests.Timeout`).
- Las descargas son **idempotentes**: si el archivo ya existe y es válido, no se vuelve a descargar.

### 7.6 Logging en lugar de print
- En `src/` se usa `logger = logging.getLogger(__name__)`; nunca `print`.
- Niveles: `INFO` para progreso (`Escena 2026-05-14: 12 % de nubes, descartada`), `WARNING` para situaciones recuperables, `DEBUG` para detalles.
- En notebooks, `print` y `display` están permitidos solo para mostrar resultados.

### 7.7 Reproducibilidad
- Una semilla global en `base.yaml` (`random_seed: 42`) pasada explícitamente a scikit-learn, numpy y torch.
- `environment.yml` con versiones exactas; cualquier librería nueva se agrega ahí en el mismo PR que la usa.
- Cada run guarda el commit de Git y la config fusionada (sección 8.2); si hay cambios sin commit al iniciar un run, se registra `git_dirty: true`.

### 7.8 Inmutabilidad de los datos
- `data/raw/` nunca se modifica después de descargado.
- Ninguna etapa sobrescribe la salida de otra; si hay que regenerar, se borra la carpeta de salida completa y se vuelve a correr la etapa.
- Las etiquetas (`data/labels/`) solo se cambian mediante PR, porque alteran todos los runs posteriores.

### 7.9 Herramientas automáticas

| Herramienta | Qué hace | Cuándo corre |
|---|---|---|
| `ruff check` | estilo, imports, errores comunes | pre-commit y CI |
| `ruff format` | formato automático (línea de 100) | pre-commit |
| `nbstripout` | elimina outputs de notebooks | pre-commit |
| `pytest` | tests de `src/` | `make test` antes de cada PR |
| `check-yaml` | sintaxis de configs | pre-commit |

```toml
# pyproject.toml (extracto)
[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "UP", "B", "SIM", "D"]
pydocstyle.convention = "numpy"
```

### 7.10 Qué se testea
Los tests son pequeños y usan datos sintéticos de `conftest.py`, no escenas reales:
- **Índices:** valores conocidos a mano (p. ej. NDVI de un píxel con NIR=0.4, RED=0.1 es 0.6).
- **Máscaras:** que las clases SCL de nube queden en 1 y el resto en 0.
- **Split:** que ningún `block_id` ni ninguna fecha de test aparezca en train (el test más importante del proyecto).
- **Métricas:** IoU y F1 contra casos triviales (predicción perfecta = 1, predicción vacía = 0).
- **Vectorización:** que el área en hectáreas de un cuadrado de 10×10 píxeles sea 1 ha.

### 7.11 Checklist de revisión de pull request
- [ ] El notebook corre con *Restart & Run All*.
- [ ] No hay rutas absolutas, números mágicos ni funciones largas en notebooks.
- [ ] Las funciones nuevas siguen los verbos de la sección 6.3, tienen tipos y docstring.
- [ ] Hay un test para cada función `compute_`/`build_` nueva.
- [ ] `ruff` y `pytest` pasan.
- [ ] Si cambia una config o las etiquetas, el PR lo dice explícitamente.
- [ ] Si se produjo un run, aparece en `experiments.csv`.

---

## 8. Etapas de entrenamiento en detalle

### 8.1 Nivel 1 — Umbral (notebook 04)
- **Features:** FAI y NDVI (NDAVI como alternativa) sobre píxeles de agua sin nube.
- **Calibración:** en la semana 3, visual sobre falso color; cuando existan etiquetas, búsqueda en grilla usando **solo** el conjunto de entrenamiento del split. `config.yaml` del run indica cuál de los dos se usó.
- `ThresholdClassifier` expone `fit` y `predict` como un estimador de scikit-learn, para evaluarlo con el mismo código que N2.

### 8.2 Construcción del dataset (notebook 05)
- Etiquetado en QGIS sobre falso color B08-B04-B03, según `docs/labeling_guide.md`.
- `rasterize_labels` lleva los polígonos a la grilla del stack; los píxeles sin etiqueta quedan en `IGNORE_CLASS_ID`.
- **Partición anti-fuga** (`spatial_split.py`): bloques espaciales de 1×1 km asignados a train/val/test y al menos una fecha completa reservada para test. Se guarda en `split.json` con su hash y se versiona; **todos los niveles usan el mismo split**.
- Las escenas con referencia de campo o dron se etiquetan primero y van a test.

### 8.3 Nivel 2 — Por píxel (notebook 06)
- **Features:** bandas de `S2_BANDS` + `ndvi`, `fai`, `ndavi` + textura (media y desviación 3×3).
- **Modelos:** Random Forest (base) y XGBoost (variante), con clases balanceadas.
- **Ajuste:** `GroupKFold` por `block_id` dentro de train; val para el umbral de probabilidad; test una sola vez al final.
- **Ablaciones** (una config y un run por cada una): `rf_bands` · `rf_bands_indices` · `rf_bands_indices_texture` · `xgb_bands_indices_texture`. Responden a la pregunta de investigación 1.

### 8.4 Nivel 3 — U-Net (notebook 07, opcional)
- Parches 64×64 con 4–6 bandas, aumento de datos (rotaciones y flips), Colab con GPU.
- Checkpoints `best.pt` y `last.pt` en Drive (`models/n3/<run_id>/`) para reanudar tras una desconexión.
- Se inicia solo si el mejor run N2 está cerrado antes de terminar la semana 5.

### 8.5 Postproceso (notebook 08)
Parametrizado en `postprocess.yaml` y común a los tres niveles: `clean_mask` (apertura y cierre) → `remove_small_objects` → componentes conexos → `mask_to_polygons` → `add_polygon_attributes` (fecha, `area_ha`, compacidad, centroide, distancia a orilla, densidad por FAI). El GeoPackage se guarda dentro del run que generó la máscara.

---

## 9. Colección de resultados

### 9.1 Carpeta de un run — `results/runs/<run_id>/`

```
results/runs/20261210-1530_n2_rf_bands_indices/
├── config.yaml          # config fusionada exacta
├── meta.json            # autor, git_commit, git_dirty, notebook, inicio, duración, fechas usadas, ruta del modelo
├── metrics.json         # métricas globales y por clase
├── confusion_matrix.csv
├── area_error.csv       # área predicha vs referencia por fecha (ha)
├── figures/             # confusion_matrix.png, feature_importance.png, <fecha>_prediction.png
├── predictions/         # <fecha>_lemna_probability.tif, <fecha>_lemna_mask.tif
└── polygons.gpkg        # salida del notebook 08
```

### 9.2 Esquema de `metrics.json`

```json
{
  "run_id": "20261210-1530_n2_rf_bands_indices",
  "evaluated_on": "test",
  "split_hash": "a3f9c1",
  "overall": { "accuracy": 0.92, "macro_f1": 0.86 },
  "per_class": {
    "water":        { "iou": 0.94, "f1": 0.97, "precision": 0.96, "recall": 0.98 },
    "lemna":        { "iou": 0.71, "f1": 0.83, "precision": 0.86, "recall": 0.80 },
    "totora":       { "iou": 0.58, "f1": 0.73, "precision": 0.70, "recall": 0.77 },
    "cloud_shadow": { "iou": 0.88, "f1": 0.94, "precision": 0.93, "recall": 0.95 }
  },
  "area_error_ha": { "mae": 3.2, "bias": -1.1 }
}
```

`split_hash` asegura que solo se comparen runs evaluados sobre la misma partición; `09_evaluate_models` rechaza comparar runs con hashes distintos.

### 9.3 Registro central — `results/experiments.csv`

`tracking/registry.py` agrega una fila al cerrar cada run (también si falla):

| run_id | started_at | author | git_commit | level | experiment_name | split_hash | lemna_iou | lemna_f1 | area_mae_ha | status | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|

- `status`: `ok` · `failed` · `discarded` · `final` (uno por nivel).
- Va en Git: es la bitácora de experimentos y evidencia del trabajo de cada integrante.

### 9.4 Ciclo de vida del run

```python
@contextmanager
def start_run(stage: str, level: str, config: ProjectConfig) -> Iterator[Run]:
    """Crea la carpeta del run, guarda la config y registra el resultado al cerrar."""
    run = Run.create(level=level, experiment_name=config.experiment_name, paths=config.paths)
    run.save_config(config)
    try:
        yield run
        run.status = "ok"
    except Exception:
        run.status = "failed"
        raise
    finally:
        run.save_meta(stage=stage, git_commit=get_git_commit(), git_dirty=is_git_dirty())
        append_to_registry(run)
```

### 9.5 Promoción a `results/final/`
1. En `09_evaluate_models` se elige un run por nivel con `promote_run(run_id)`.
2. `promote_run` cambia su `status` a `final` y copia tablas, figuras y `polygons.gpkg` a `results/final/`.
3. `10_coverage_timeseries` y cualquier uso posterior (informe, póster) leen **solo** de `results/final/`.

---

## 10. Flujo de trabajo con Git

- `main` siempre ejecutable y protegida: solo entra código por pull request revisado por otro integrante.
- Una rama por etapa (`stage/…`) o experimento (`exp/…`), con los nombres de la sección 6.8.
- Un *milestone* de GitHub por hito y *issues* etiquetadas: `acquisition`, `preprocessing`, `dataset`, `model`, `evaluation`, `bug`.
- Tag de versión al cerrar cada hito (`v0.1-environment`, `v0.2-preprocessed`, `v0.3-baseline`, `v0.5-model`, `v1.0-final`).

---

## 11. Entorno y ejecución

- `environment.yml` (versiones exactas): python 3.11, numpy, pandas, xarray, rioxarray, rasterio, geopandas, pyarrow, shapely, scikit-image, scikit-learn, xgboost, pystac-client, planetary-computer, pyyaml, matplotlib, papermill, pytest, ruff, pre-commit, nbstripout. Extra opcional para N3: torch, segmentation-models-pytorch.
- `pip install -e .` instala `lemna` como paquete editable.
- **Colab:** `00_setup_environment` clona el repo, instala dependencias, monta Drive y verifica que `ProjectPaths` apunte a la carpeta compartida.
- **Pipeline de punta a punta** con `papermill` (criterio de reproducibilidad, 20 % de la rúbrica):

```bash
make setup       # entorno + pre-commit
make data        # 01 → 02 → 03
make baseline    # 04
make dataset     # 05
make train       # 06 (→ 07 si ENABLE_UNET=1)
make evaluate    # 08 → 09
make timeseries  # 10
make test        # pytest + ruff
```

---

## 12. Trazabilidad con el plan de trabajo

| Elemento del plan | Dónde queda en la arquitectura |
|---|---|
| Hito S1 – Entorno listo | `00_setup_environment`, `01_download_s2`, `environment.yml` |
| Hito S2 – Datos preprocesados | `02_preprocess_scenes`, `03_compute_indices` → `data/interim/` |
| Hito S3 – Línea base por umbral | `04_threshold_baseline` → run N1 |
| Hito S5 – Modelo de segmentación | `05`, `06` (`07` opcional), `08` → runs N2/N3 + `polygons.gpkg` |
| Hito S6 – Entrega (parte de datos y modelos) | `09`, `10` → `results/final/` |
| Pregunta 1 (mejor combinación de índices) | ablaciones de configs en `configs/pixel_model/` |
| Pregunta 2 (supervisado vs umbral, IoU/F1) | tabla N1 vs N2 vs N3 en `09`, mismo `split_hash` |
| Pregunta 3 (variación temporal) | `10_coverage_timeseries` sobre el run final |
| Riesgo: nubosidad dic–mar | `cloud_cover_max` y rango de fechas en configs; Sentinel-1 en `data/raw/s1/` |
| Riesgo: pocas etiquetas | RF antes de U-Net; aumento de datos solo en N3 |
| Riesgo: alcance excesivo | N3 tras la bandera `ENABLE_UNET`; N1 y N2 cubren los entregables |
| Rúbrica: trabajo en equipo y Git | PR revisados, commits convencionales, `experiments.csv` con autor |

---

## 13. Checklist de arranque (semana 1)

- [ ] Crear el repositorio con la estructura de la sección 3, `.gitignore`, `LICENSE` y `pyproject.toml`.
- [ ] Configurar pre-commit (`ruff`, `ruff-format`, `nbstripout`, `check-yaml`) y comprobar que corre.
- [ ] Escribir `constants.py`, `paths.py` y `config.py` con sus tests.
- [ ] Dibujar `data/aoi/puno_bay.geojson` (bahía interior + desembocadura del Coata).
- [ ] Escribir `configs/base.yaml` (EPSG:32719, 10 m, últimos 12 meses, `random_seed`).
- [ ] Implementar `tracking/` y probarlo con un run ficticio que aparezca en `experiments.csv`.
- [ ] Crear la carpeta compartida en Drive para `data/`, `models/` y `results/runs/`.
- [ ] `01_download_s2` descarga una escena y la muestra en color natural y falso color.
