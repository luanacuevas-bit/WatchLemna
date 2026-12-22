"""Evaluación de fracción útil de agua despejada y selección de escenas válidas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def compute_valid_fraction(water_mask: np.ndarray, cloud_mask: np.ndarray) -> float:
    """Calcula la fracción de píxeles de agua libres de nubes en ``[0, 1]``.

    Parameters
    ----------
    water_mask : np.ndarray
        Máscara de agua ``(H, W)`` en ``{0, 1}``.
    cloud_mask : np.ndarray
        Máscara de nubes/sombras ``(H, W)`` en ``{0, 1}``.

    Returns
    -------
    float
        Proporción de agua despejada respecto al total de píxeles de agua.
    """
    if water_mask.shape != cloud_mask.shape:
        raise ValueError(
            f"Formas incompatibles: water_mask={water_mask.shape}, cloud_mask={cloud_mask.shape}"
        )

    is_water = water_mask.astype(bool)
    water_pixels = int(np.sum(is_water))
    if water_pixels == 0:
        return 0.0
    clear_water_pixels = int(np.sum(is_water & (~cloud_mask.astype(bool))))
    return float(clear_water_pixels / water_pixels)


def select_valid_scenes(
    quality_df: pd.DataFrame,
    min_valid_fraction: float = 0.70,
) -> pd.DataFrame:
    """Filtra y marca las escenas cuya fracción de agua despejada supera el umbral.

    Parameters
    ----------
    quality_df : pandas.DataFrame
        Tabla con columnas ``date`` y ``valid_water_fraction``.
    min_valid_fraction : float, optional
        Fracción mínima exigida en ``[0, 1]``.

    Returns
    -------
    pandas.DataFrame
        Copia de ``quality_df`` con columna booleana ``is_valid``.
    """
    required_cols = {"date", "valid_water_fraction"}
    missing = required_cols - set(quality_df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en quality_df: {sorted(missing)}")

    result_df = quality_df.copy()
    result_df["is_valid"] = result_df["valid_water_fraction"] >= min_valid_fraction
    n_valid = int(result_df["is_valid"].sum())
    logger.info(
        "Escenas válidas seleccionadas: %d / %d (umbral %.0f %%)",
        n_valid,
        len(result_df),
        min_valid_fraction * 100.0,
    )
    return result_df
