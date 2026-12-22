"""Rasterización de polígonos de etiquetas QGIS sobre la grilla Sentinel-2 de 10 m."""

from __future__ import annotations

from typing import Any

import numpy as np

from lemna.constants import CLASS_IDS, IGNORE_CLASS_ID


def _coerce_class_id(raw_value: Any) -> int:
    """Convierte un valor de clase (int o str) al entero definido en ``CLASS_IDS``."""
    if isinstance(raw_value, (int, np.integer)) and int(raw_value) in CLASS_IDS.values():
        return int(raw_value)
    normalized = str(raw_value).strip().lower()
    if normalized in CLASS_IDS:
        return CLASS_IDS[normalized]
    raise ValueError(
        f"Valor de clase inválido: {raw_value!r}. Clases válidas: {CLASS_IDS}"
    )


def rasterize_labels(
    labels_gdf: Any,
    reference_profile: dict[str, Any],
    label_column: str = "class_id",
) -> np.ndarray:
    """Rasteriza polígonos etiquetados a la grilla del stack de reflectancia.

    Los píxeles sin etiqueta quedan marcados con ``IGNORE_CLASS_ID`` (255).

    Parameters
    ----------
    labels_gdf : geopandas.GeoDataFrame
        Polígonos etiquetados en QGIS con la columna ``label_column``.
    reference_profile : dict
        Perfil de ``rasterio`` del stack destino (``crs``, ``transform``, ``height``, ``width``).
    label_column : str, optional
        Nombre de la columna con el identificador de clase (por defecto ``class_id``).

    Returns
    -------
    np.ndarray
        Arreglo ``uint8`` de forma ``(H, W)`` con ids en ``{0, 1, 2, 3, 255}``.
    """
    from rasterio.features import rasterize

    height = int(reference_profile["height"])
    width = int(reference_profile["width"])
    if labels_gdf.empty:
        return np.full((height, width), IGNORE_CLASS_ID, dtype=np.uint8)

    if label_column not in labels_gdf.columns:
        raise ValueError(
            f"Columna '{label_column}' ausente en labels_gdf. Columnas: {list(labels_gdf.columns)}"
        )

    target_crs = reference_profile["crs"]
    aligned_gdf = (
        labels_gdf.to_crs(target_crs)
        if labels_gdf.crs is not None and str(labels_gdf.crs) != str(target_crs)
        else labels_gdf
    )

    shapes = [
        (geometry, _coerce_class_id(class_val))
        for geometry, class_val in zip(aligned_gdf.geometry, aligned_gdf[label_column], strict=True)
        if geometry is not None and not geometry.is_empty
    ]

    return rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=reference_profile["transform"],
        fill=IGNORE_CLASS_ID,
        dtype=np.uint8,
        all_touched=False,
    )
