"""Estadísticas locales de textura (media y desviación estándar en ventana NxN)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def compute_local_mean_and_std(
    layer_arr: np.ndarray,
    window_px: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula media y desviación estándar local en una sola pasada en ``float32``."""
    if layer_arr.ndim != 2:
        raise ValueError(f"Se esperaba array 2D (H, W), recibido shape={layer_arr.shape}")
    arr_f = np.asarray(layer_arr, dtype=np.float32)
    is_finite = np.isfinite(arr_f)
    valid_weight = ndimage.uniform_filter(is_finite.astype(np.float32), size=window_px, mode="nearest")

    filled = np.where(is_finite, arr_f, np.float32(0.0))
    weighted_sum = ndimage.uniform_filter(filled, size=window_px, mode="nearest")
    sq_sum = ndimage.uniform_filter(filled * filled, size=window_px, mode="nearest")
    del filled, is_finite

    has_data = valid_weight > np.float32(1e-6)
    mean_arr = np.full(arr_f.shape, np.nan, dtype=np.float32)
    std_arr = np.full(arr_f.shape, np.nan, dtype=np.float32)

    mean_valid = weighted_sum[has_data] / valid_weight[has_data]
    mean_arr[has_data] = mean_valid
    variance = np.maximum(
        np.float32(0.0),
        (sq_sum[has_data] / valid_weight[has_data]) - mean_valid * mean_valid,
    )
    std_arr[has_data] = np.sqrt(variance)
    return mean_arr, std_arr


def compute_local_mean(layer_arr: np.ndarray, window_px: int = 3) -> np.ndarray:
    """Calcula la media local en ventana cuadrada ignorando valores ``NaN``.

    Parameters
    ----------
    layer_arr : np.ndarray
        Banda o índice 2D ``(H, W)``.
    window_px : int, optional
        Tamaño impar de la ventana en píxeles (por defecto 3).

    Returns
    -------
    np.ndarray
        Media local en ``float32`` con forma ``(H, W)``.
    """
    if layer_arr.ndim != 2:
        raise ValueError(f"Se esperaba array 2D (H, W), recibido shape={layer_arr.shape}")
    arr_f = np.asarray(layer_arr, dtype=np.float32)
    is_finite = np.isfinite(arr_f)
    valid_weight = ndimage.uniform_filter(is_finite.astype(np.float32), size=window_px, mode="nearest")
    filled = np.where(is_finite, arr_f, np.float32(0.0))
    weighted_sum = ndimage.uniform_filter(filled, size=window_px, mode="nearest")

    mean_arr = np.full(arr_f.shape, np.nan, dtype=np.float32)
    has_data = valid_weight > np.float32(1e-6)
    mean_arr[has_data] = weighted_sum[has_data] / valid_weight[has_data]
    return mean_arr


def compute_local_std(layer_arr: np.ndarray, window_px: int = 3) -> np.ndarray:
    """Calcula la desviación estándar local en ventana cuadrada ignorando ``NaN``.

    Parameters
    ----------
    layer_arr : np.ndarray
        Banda o índice 2D ``(H, W)``.
    window_px : int, optional
        Tamaño impar de la ventana en píxeles (por defecto 3).

    Returns
    -------
    np.ndarray
        Desviación estándar local en ``float32`` con forma ``(H, W)``.
    """
    _, std_arr = compute_local_mean_and_std(layer_arr, window_px=window_px)
    return std_arr
