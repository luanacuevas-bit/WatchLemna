"""Construcción de máscara de cuerpo de agua (JRC GSW o MNDWI) y buffer de orilla."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from lemna.constants import TARGET_RESOLUTION_M


def build_water_mask(
    jrc_occurrence_arr: np.ndarray | None = None,
    mndwi_arr: np.ndarray | None = None,
    jrc_occurrence_min_pct: float = 20.0,
    mndwi_threshold: float = 0.0,
    shore_buffer_m: float = 0.0,
    resolution_m: float = TARGET_RESOLUTION_M,
) -> np.ndarray:
    """Construye máscara binaria de agua ``{0, 1}`` con erosión opcional de orilla.

    Parameters
    ----------
    jrc_occurrence_arr : np.ndarray or None, optional
        Capa de ocurrencia JRC Global Surface Water ``(H, W)`` en porcentaje [0, 100].
    mndwi_arr : np.ndarray or None, optional
        Índice MNDWI ``(H, W)`` usado cuando no se provee JRC GSW.
    jrc_occurrence_min_pct : float, optional
        Umbral mínimo de ocurrencia histórica JRC para considerar agua.
    mndwi_threshold : float, optional
        Umbral mínimo de MNDWI cuando se emplea máscara dinámica.
    shore_buffer_m : float, optional
        Distancia de erosión hacia adentro del lago en metros.
    resolution_m : float, optional
        Tamaño de píxel en metros.

    Returns
    -------
    np.ndarray
        Máscara binaria ``uint8`` en ``{0, 1}``.
    """
    if jrc_occurrence_arr is not None:
        water_mask = (jrc_occurrence_arr >= jrc_occurrence_min_pct) & (jrc_occurrence_arr <= 100)
    elif mndwi_arr is not None:
        water_mask = np.isfinite(mndwi_arr) & (mndwi_arr >= mndwi_threshold)
    else:
        raise ValueError("Debe suministrar al menos jrc_occurrence_arr o mndwi_arr.")

    if shore_buffer_m > 0:
        iterations = max(1, int(round(shore_buffer_m / resolution_m)))
        structure = ndimage.generate_binary_structure(2, 1)
        water_mask = ndimage.binary_erosion(water_mask, structure=structure, iterations=iterations)

    return water_mask.astype(np.uint8)
