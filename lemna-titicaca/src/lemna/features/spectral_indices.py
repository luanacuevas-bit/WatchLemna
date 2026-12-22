"""Cálculo puro de índices espectrales sobre reflectancia BOA en [0, 1]."""

from __future__ import annotations

import numpy as np

from lemna.constants import S2_WAVELENGTHS_NM

_EPSILON = 1e-6


def _compute_normalized_difference(num_a: np.ndarray, num_b: np.ndarray) -> np.ndarray:
    """Calcula ``(a - b) / (a + b)`` en float32 preservando NaN en entradas inválidas."""
    if num_a.shape != num_b.shape:
        raise ValueError(f"Formas incompatibles: {num_a.shape} vs {num_b.shape}")
    arr_a = num_a.astype(np.float32)
    arr_b = num_b.astype(np.float32)
    denom = arr_a + arr_b
    output_arr = np.full(denom.shape, np.nan, dtype=np.float32)
    is_valid = np.isfinite(denom) & (np.abs(denom) > _EPSILON)
    output_arr[is_valid] = (arr_a[is_valid] - arr_b[is_valid]) / denom[is_valid]
    return output_arr


def compute_ndvi(nir_arr: np.ndarray, red_arr: np.ndarray) -> np.ndarray:
    """Calcula el Normalized Difference Vegetation Index ``(B08 - B04) / (B08 + B04)``.

    Parameters
    ----------
    nir_arr : np.ndarray
        Banda B08 (NIR) en reflectancia ``[0, 1]`` con forma ``(H, W)``.
    red_arr : np.ndarray
        Banda B04 (Red) en reflectancia ``[0, 1]`` con forma ``(H, W)``.

    Returns
    -------
    np.ndarray
        NDVI en ``float32``; ``NaN`` donde alguna entrada es ``NaN`` o el denominador es cero.
    """
    return _compute_normalized_difference(nir_arr, red_arr)


def compute_ndavi(nir_arr: np.ndarray, blue_arr: np.ndarray) -> np.ndarray:
    """Calcula el Normalized Difference Aquatic Vegetation Index ``(B08 - B02) / (B08 + B02)``.

    Parameters
    ----------
    nir_arr : np.ndarray
        Banda B08 (NIR) con forma ``(H, W)``.
    blue_arr : np.ndarray
        Banda B02 (Blue) con forma ``(H, W)``.

    Returns
    -------
    np.ndarray
        NDAVI en ``float32``.
    """
    return _compute_normalized_difference(nir_arr, blue_arr)


def compute_mndwi(green_arr: np.ndarray, swir_arr: np.ndarray) -> np.ndarray:
    """Calcula el Modified Normalized Difference Water Index ``(B03 - B11) / (B03 + B11)``.

    Parameters
    ----------
    green_arr : np.ndarray
        Banda B03 (Green) con forma ``(H, W)``.
    swir_arr : np.ndarray
        Banda B11 (SWIR1) con forma ``(H, W)``.

    Returns
    -------
    np.ndarray
        MNDWI en ``float32``.
    """
    return _compute_normalized_difference(green_arr, swir_arr)


def compute_fai(
    red_arr: np.ndarray,
    nir_arr: np.ndarray,
    swir_arr: np.ndarray,
    water_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Calcula el Floating Algae Index (Hu, 2009) sobre reflectancia en ``[0, 1]``.

    Parameters
    ----------
    red_arr, nir_arr, swir_arr : np.ndarray
        Bandas B04, B08 y B11 con la misma forma ``(H, W)``.
    water_mask : np.ndarray or None, optional
        Máscara booleana o ``{0, 1}``; los píxeles fuera de agua se devuelven como ``NaN``.

    Returns
    -------
    np.ndarray
        FAI en ``float32``; ``NaN`` donde alguna entrada es ``NaN`` o fuera de ``water_mask``.
    """
    if not (red_arr.shape == nir_arr.shape == swir_arr.shape):
        raise ValueError(
            f"Formas incompatibles para FAI: red={red_arr.shape}, "
            f"nir={nir_arr.shape}, swir={swir_arr.shape}"
        )
    red_nm, nir_nm, swir_nm = (S2_WAVELENGTHS_NM[band] for band in ("B04", "B08", "B11"))
    red_f = red_arr.astype(np.float32)
    nir_f = nir_arr.astype(np.float32)
    swir_f = swir_arr.astype(np.float32)

    baseline = red_f + (swir_f - red_f) * ((nir_nm - red_nm) / (swir_nm - red_nm))
    fai_arr = (nir_f - baseline).astype(np.float32)
    if water_mask is not None:
        fai_arr = np.where(water_mask.astype(bool), fai_arr, np.nan).astype(np.float32)
    return fai_arr
