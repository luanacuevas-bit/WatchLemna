"""Composiciones en color natural (B04-B03-B02) y falso color vegetación (B08-B04-B03)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def _stretch_channel(band_arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """Escala una banda 2D a ``[0, 1]`` mediante recorte por percentiles."""
    valid_vals = band_arr[np.isfinite(band_arr)]
    if valid_vals.size == 0:
        return np.zeros(band_arr.shape, dtype=np.float32)
    low_val, high_val = np.percentile(valid_vals, [p_low, p_high])
    if high_val <= low_val:
        return np.zeros(band_arr.shape, dtype=np.float32)
    stretched = np.clip((band_arr - low_val) / (high_val - low_val), 0.0, 1.0)
    return np.nan_to_num(stretched, nan=0.0).astype(np.float32)


def _stack_rgb(red_arr: np.ndarray, green_arr: np.ndarray, blue_arr: np.ndarray) -> np.ndarray:
    """Combina tres bandas 2D normalizadas en un cubo ``(H, W, 3)``."""
    return np.stack(
        [_stretch_channel(red_arr), _stretch_channel(green_arr), _stretch_channel(blue_arr)],
        axis=-1,
    )


def plot_true_color(
    red_arr: np.ndarray,
    green_arr: np.ndarray,
    blue_arr: np.ndarray,
    title: str = "Color natural (B04-B03-B02)",
) -> plt.Figure:
    """Genera y devuelve una figura en color natural sin guardarla en disco.

    Parameters
    ----------
    red_arr, green_arr, blue_arr : np.ndarray
        Bandas B04, B03 y B02 ``(H, W)`` en reflectancia.
    title : str, optional
        Título de la figura.

    Returns
    -------
    matplotlib.figure.Figure
        Figura generada.
    """
    rgb_arr = _stack_rgb(red_arr, green_arr, blue_arr)
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(rgb_arr)
    axis.set_title(title)
    axis.axis("off")
    figure.tight_layout()
    return figure


def plot_false_color(
    nir_arr: np.ndarray,
    red_arr: np.ndarray,
    green_arr: np.ndarray,
    title: str = "Falso color vegetación (B08-B04-B03)",
) -> plt.Figure:
    """Genera y devuelve una figura en falso color (B08-B04-B03) sin guardarla en disco.

    Parameters
    ----------
    nir_arr, red_arr, green_arr : np.ndarray
        Bandas B08, B04 y B03 ``(H, W)`` en reflectancia.
    title : str, optional
        Título de la figura.

    Returns
    -------
    matplotlib.figure.Figure
        Figura generada.
    """
    fcc_arr = _stack_rgb(nir_arr, red_arr, green_arr)
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(fcc_arr)
    axis.set_title(title)
    axis.axis("off")
    figure.tight_layout()
    return figure
