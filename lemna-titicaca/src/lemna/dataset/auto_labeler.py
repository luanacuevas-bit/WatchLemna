"""Pre-etiquetado espectral-temporal automatizado y diagnóstico de separabilidad."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import shape

from lemna.constants import CLASS_IDS, ID_TO_CLASS_NAME, SQUARE_METERS_PER_HECTARE, TARGET_RESOLUTION_M
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def build_auto_label_masks(
    fai_arr: np.ndarray,
    ndvi_arr: np.ndarray,
    ndavi_arr: np.ndarray,
    mndwi_arr: np.ndarray,
    water_mask: np.ndarray,
    cloud_mask: np.ndarray,
    *,
    persistent_veg_mask: np.ndarray | None = None,
    fai_lemna_min: float = 0.02,
    ndvi_lemna_min: float = 0.20,
    ndvi_lemna_max: float = 0.85,
    mndwi_water_min: float = 0.10,
    ndvi_totora_min: float = 0.42,
    ndavi_totora_min: float = 0.28,
    edge_erosion_px: int = 1,
) -> dict[int, np.ndarray]:
    """Genera máscaras booleanas de núcleos de alta confianza para las 4 clases.

    Aplica erosión opcional de bordes para evitar píxeles mixtos en la frontera
    entre ``lemna``, ``water`` y ``totora``.

    Parameters
    ----------
    fai_arr, ndvi_arr, ndavi_arr, mndwi_arr : np.ndarray
        Índices espectrales 2D ``(H, W)`` en ``float32``.
    water_mask, cloud_mask : np.ndarray
        Máscaras binarias ``{0, 1}`` de agua y nubes/sombra.
    persistent_veg_mask : np.ndarray or None, optional
        Máscara booleana de vegetación emergente persistente (totora) en la serie.
    edge_erosion_px : int, optional
        Píxeles de erosión interna para muestrear solo núcleos puros de cada clase.

    Returns
    -------
    dict of int to np.ndarray
        Diccionario ``{class_id: mask_bool}`` con máscaras mutuamente excluyentes.
    """
    is_clear = cloud_mask == 0
    is_water_zone = water_mask == 1
    finite_idx = np.isfinite(ndvi_arr) & np.isfinite(ndavi_arr) & np.isfinite(mndwi_arr)

    # 3: Nube o sombra de nube (SCL)
    cloud_core = cloud_mask == 1

    # 2: Totora (vegetación emergente densa/persistente, fuera de nubes)
    emergent_cond = (
        is_clear
        & finite_idx
        & (ndvi_arr >= ndvi_totora_min)
        & (ndavi_arr >= ndavi_totora_min)
        & (~is_water_zone | (persistent_veg_mask if persistent_veg_mask is not None else False))
    )

    # 1: Lemna (vegetación flotante sobre cuerpo de agua despejado, sin totora persistente)
    lemna_cond = (
        is_clear
        & is_water_zone
        & np.isfinite(fai_arr)
        & np.isfinite(ndvi_arr)
        & (fai_arr >= fai_lemna_min)
        & (ndvi_arr >= ndvi_lemna_min)
        & (ndvi_arr <= ndvi_lemna_max)
        & (~emergent_cond)
    )

    # 0: Agua abierta clara/turbia sin vegetación
    water_cond = (
        is_clear
        & is_water_zone
        & finite_idx
        & (mndwi_arr >= mndwi_water_min)
        & (ndvi_arr < 0.05)
        & (~np.isfinite(fai_arr) | (fai_arr < 0.0))
        & (~lemna_cond)
        & (~emergent_cond)
    )

    raw_masks = {
        CLASS_IDS["water"]: water_cond,
        CLASS_IDS["lemna"]: lemna_cond,
        CLASS_IDS["totora"]: emergent_cond,
        CLASS_IDS["cloud_shadow"]: cloud_core,
    }

    if edge_erosion_px <= 0:
        return raw_masks

    structure = ndimage.generate_binary_structure(2, 1)
    eroded_masks: dict[int, np.ndarray] = {}
    for class_id, mask_arr in raw_masks.items():
        if np.any(mask_arr):
            eroded = ndimage.binary_erosion(mask_arr, structure=structure, iterations=edge_erosion_px)
            # Si una clase minoritaria desaparece por completo con erosión, conservar núcleo sin erosionar
            eroded_masks[class_id] = eroded if np.any(eroded) else mask_arr
        else:
            eroded_masks[class_id] = mask_arr
    return eroded_masks


def masks_to_label_geodataframe(
    class_masks: dict[int, np.ndarray],
    transform: Any,
    crs: str,
    scene_date: str,
    *,
    min_polygon_area_m2: float = 400.0,
    max_polygons_per_class: int = 40,
    label_source: str = "auto_spectral_v1",
) -> gpd.GeoDataFrame:
    """Vectoriza máscaras de clase a polígonos GeoJSON listos para QGIS y ``05_build_dataset``.

    Parameters
    ----------
    class_masks : dict of int to np.ndarray
        Diccionario ``{class_id: bool_mask}``.
    transform : affine.Affine
        Transformación afín del ráster.
    crs : str
        CRS del ráster (p. ej. ``EPSG:32719``).
    scene_date : str
        Fecha ISO de la escena.
    min_polygon_area_m2 : float, optional
        Área mínima por polígono en metros cuadrados.
    max_polygons_per_class : int, optional
        Máximo de polígonos retenidos por clase (priorizando los de mayor área).
    label_source : str, optional
        Etiqueta de procedencia registrada en el GeoJSON.

    Returns
    -------
    geopandas.GeoDataFrame
        Polígonos con ``class_id``, ``class_name``, ``date``, ``label_source`` y ``area_ha``.
    """
    records: list[dict[str, Any]] = []
    for class_id, mask_arr in sorted(class_masks.items()):
        binary = mask_arr.astype(np.uint8)
        if not np.any(binary):
            continue
        class_records: list[dict[str, Any]] = []
        for geom_mapping, value in shapes(binary, mask=(binary == 1), transform=transform):
            if int(value) != 1:
                continue
            geom = shape(geom_mapping)
            if geom.is_empty or geom.area < min_polygon_area_m2:
                continue
            class_records.append(
                {
                    "class_id": int(class_id),
                    "class_name": ID_TO_CLASS_NAME[int(class_id)],
                    "date": scene_date,
                    "label_source": label_source,
                    "confidence": "high_core",
                    "area_ha": round(float(geom.area / SQUARE_METERS_PER_HECTARE), 4),
                    "geometry": geom,
                }
            )
        class_records.sort(key=lambda r: r["area_ha"], reverse=True)
        records.extend(class_records[:max_polygons_per_class])

    if not records:
        return gpd.GeoDataFrame(
            columns=["class_id", "class_name", "date", "label_source", "confidence", "area_ha", "geometry"],
            geometry="geometry",
            crs=crs,
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs=crs)


def compute_persistent_vegetation_mask(
    indices_paths: Sequence[Path],
    cloud_mask_paths: Sequence[Path],
    *,
    ndvi_min: float = 0.42,
    ndavi_min: float = 0.28,
    min_persistence_ratio: float = 0.60,
    min_clear_observations: int = 2,
) -> np.ndarray | None:
    """Estima vegetación emergente persistente (totora) a partir de la serie temporal.

    Un píxel se considera vegetación emergente persistente si supera los umbrales
    de ``NDVI`` y ``NDAVI`` en al menos ``min_persistence_ratio`` de las escenas
    donde estuvo libre de nubes.
    """
    if not indices_paths or len(indices_paths) != len(cloud_mask_paths):
        return None

    from lemna.io.raster import read_raster

    clear_count: np.ndarray | None = None
    veg_count: np.ndarray | None = None

    for idx_path, cloud_path in zip(indices_paths, cloud_mask_paths, strict=True):
        if not idx_path.exists() or not cloud_path.exists():
            continue
        idx_arr, _, descs = read_raster(idx_path)
        cloud_arr, _, _ = read_raster(cloud_path)
        idx_map = {name: idx_arr[i] for i, name in enumerate(descs)}
        if "ndvi" not in idx_map or "ndavi" not in idx_map:
            continue

        is_clear = (cloud_arr[0] == 0) & np.isfinite(idx_map["ndvi"]) & np.isfinite(idx_map["ndavi"])
        is_veg = is_clear & (idx_map["ndvi"] >= ndvi_min) & (idx_map["ndavi"] >= ndavi_min)

        if clear_count is None:
            clear_count = np.zeros(is_clear.shape, dtype=np.int32)
            veg_count = np.zeros(is_clear.shape, dtype=np.int32)
        clear_count += is_clear.astype(np.int32)
        veg_count += is_veg.astype(np.int32)

    if clear_count is None or veg_count is None:
        return None

    valid_obs = clear_count >= min_clear_observations
    ratio = np.divide(
        veg_count,
        np.maximum(clear_count, 1),
        dtype=np.float32,
    )
    return valid_obs & (ratio >= min_persistence_ratio)


def save_auto_labels(
    labels_gdf: gpd.GeoDataFrame,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Guarda el GeoDataFrame de etiquetas en GeoJSON (EPSG:4326) sin sobrescribir manuales."""
    if output_path.exists() and not overwrite:
        logger.info("Se conservan etiquetas existentes en %s", output_path)
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_gdf = (
        labels_gdf.to_crs("EPSG:4326")
        if labels_gdf.crs is not None and str(labels_gdf.crs) != "EPSG:4326"
        else labels_gdf
    )
    out_gdf.to_file(output_path, driver="GeoJSON")
    logger.info("Pre-etiquetas guardadas en %s (%d polígonos)", output_path, len(out_gdf))
    return output_path


def compute_pairwise_separability(
    pixels_df: pd.DataFrame,
    features: Sequence[str],
    class_a: int,
    class_b: int,
    class_col: str = "class_id",
) -> pd.DataFrame:
    """Calcula separabilidad espectral (|Cohen's d| y distancia Bhattacharyya 1D) entre dos clases.

    Valores ``|d| > 1.5`` indican buena separabilidad lineal univariada.
    """
    df_a = pixels_df[pixels_df[class_col] == class_a]
    df_b = pixels_df[pixels_df[class_col] == class_b]
    rows: list[dict[str, Any]] = []
    eps = 1e-8

    for feat in features:
        if feat not in pixels_df.columns:
            continue
        vals_a = df_a[feat].dropna().to_numpy(dtype=np.float64)
        vals_b = df_b[feat].dropna().to_numpy(dtype=np.float64)
        if len(vals_a) < 2 or len(vals_b) < 2:
            continue
        mu_a, mu_b = float(np.mean(vals_a)), float(np.mean(vals_b))
        var_a, var_b = float(np.var(vals_a, ddof=1)), float(np.var(vals_b, ddof=1))
        pooled_std = float(np.sqrt(0.5 * (var_a + var_b) + eps))
        cohens_d = abs(mu_a - mu_b) / pooled_std
        bhatt = 0.25 * ((mu_a - mu_b) ** 2) / (var_a + var_b + eps) + 0.5 * np.log(
            (0.5 * (var_a + var_b) + eps) / (np.sqrt(var_a * var_b) + eps)
        )
        rows.append(
            {
                "feature": feat,
                f"mean_{ID_TO_CLASS_NAME.get(class_a, class_a)}": round(mu_a, 4),
                f"mean_{ID_TO_CLASS_NAME.get(class_b, class_b)}": round(mu_b, 4),
                "cohens_d_abs": round(cohens_d, 3),
                "bhattacharyya_1d": round(float(bhatt), 3),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["feature", "cohens_d_abs", "bhattacharyya_1d"])
    return pd.DataFrame(rows).sort_values("cohens_d_abs", ascending=False).reset_index(drop=True)
