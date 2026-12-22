"""Validación independiente frente a puntos de campo o polígonos de dron y control de split."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lemna.constants import CLASS_IDS
from lemna.evaluation.metrics import SegmentationMetrics, compute_segmentation_metrics


def validate_comparable_runs(registry_df: pd.DataFrame) -> str:
    """Verifica que todos los runs comparados compartan el mismo ``split_hash`` (Sección 9.2).

    Parameters
    ----------
    registry_df : pandas.DataFrame
        Subconjunto de ``experiments.csv`` seleccionado para comparar niveles N1/N2/N3.

    Returns
    -------
    str
        ``split_hash`` común validado.

    Raises
    ------
    ValueError
        Si existen hashes distintos o faltantes entre los runs a comparar.
    """
    hashes = sorted(
        {
            str(h).strip()
            for h in registry_df["split_hash"].dropna().tolist()
            if str(h).strip()
        }
    )
    if not hashes:
        raise ValueError("No hay split_hash registrado en los runs a comparar.")
    if len(hashes) > 1:
        raise ValueError(
            f"No se pueden comparar runs con split_hash distintos: {hashes}. "
            "Todos los niveles deben evaluarse sobre el mismo split.json."
        )
    return hashes[0]


def compare_with_reference(
    polygons_gdf: Any,
    reference_gdf: Any,
    label_column: str = "class_id",
    run_id: str = "",
    split_hash: str = "",
) -> SegmentationMetrics:
    """Evalúa polígonos predichos de Lemna contra puntos de campo independientes.

    Parameters
    ----------
    polygons_gdf : geopandas.GeoDataFrame
        Polígonos predichos de Lemna en CRS métrico.
    reference_gdf : geopandas.GeoDataFrame
        Puntos de referencia de campo con columna ``label_column`` (``class_id``).
    label_column : str, optional
        Columna con la clase real en ``reference_gdf``.
    run_id : str, optional
        Identificador del run evaluado.
    split_hash : str, optional
        Hash del split asociado.

    Returns
    -------
    SegmentationMetrics
        Métricas de validación frente a la referencia de campo.
    """
    if reference_gdf.empty:
        raise ValueError("reference_gdf está vacío; no es posible validar.")

    aligned_ref_gdf = (
        reference_gdf.to_crs(polygons_gdf.crs)
        if polygons_gdf.crs is not None and str(reference_gdf.crs) != str(polygons_gdf.crs)
        else reference_gdf
    )

    if polygons_gdf.empty:
        is_inside = np.zeros(len(aligned_ref_gdf), dtype=bool)
    else:
        lemna_union = polygons_gdf.geometry.unary_union
        is_inside = aligned_ref_gdf.geometry.intersects(lemna_union).to_numpy(dtype=bool)

    y_true = (aligned_ref_gdf[label_column].to_numpy() == CLASS_IDS["lemna"]).astype(np.uint8)
    y_pred = is_inside.astype(np.uint8)
    return compute_segmentation_metrics(
        y_true=y_true,
        y_pred=y_pred,
        run_id=run_id,
        evaluated_on="reference",
        split_hash=split_hash,
    )
