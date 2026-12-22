"""Conversión única DN -> reflectancia BOA en [0, 1] con soporte Baseline >= 04.00."""

from __future__ import annotations

from datetime import date

import numpy as np

from lemna.constants import (
    S2_BASELINE_0400_DATE,
    S2_BASELINE_0400_OFFSET,
    S2_REFLECTANCE_SCALE,
)


def scale_reflectance(
    dn_arr: np.ndarray,
    scene_date: date | str,
    scale_factor: float = S2_REFLECTANCE_SCALE,
    baseline_0400_date: str = S2_BASELINE_0400_DATE,
    baseline_0400_offset: float = S2_BASELINE_0400_OFFSET,
) -> np.ndarray:
    """Convierte valores DN (uint16) de Sentinel-2 L2A a reflectancia float32 en [0, 1].

    Parameters
    ----------
    dn_arr : np.ndarray
        Arreglo DN con forma ``(H, W)`` o ``(C, H, W)`` donde ``0`` indica nodata.
    scene_date : date or str
        Fecha ISO 8601 de adquisición de la escena.
    scale_factor : float, optional
        Factor de escala radiométrica (10000.0 en Sentinel-2 L2A).
    baseline_0400_date : str, optional
        Fecha de activación del offset de baseline 04.00 (nota técnica ESA).
    baseline_0400_offset : float, optional
        Desplazamiento aditivo aplicado a DN en baseline >= 04.00 (-1000.0).

    Returns
    -------
    np.ndarray
        Reflectancia BOA en ``float32`` acotada a ``[0, 1]``, con ``NaN`` en nodata.
    """
    if scale_factor <= 0:
        raise ValueError(f"scale_factor debe ser positivo, recibido {scale_factor}")

    iso_date = scene_date.isoformat() if isinstance(scene_date, date) else str(scene_date)[:10]
    nodata_mask = dn_arr == 0
    scaled_arr = dn_arr.astype(np.float32)

    # Offset radiométrico introducido en Processing Baseline 04.00 (ESA, enero 2022)
    if iso_date >= baseline_0400_date:
        scaled_arr = scaled_arr + np.float32(baseline_0400_offset)

    scaled_arr = np.clip(scaled_arr / np.float32(scale_factor), 0.0, 1.0)
    scaled_arr[nodata_mask] = np.nan
    return scaled_arr.astype(np.float32)
