"""Operaciones morfológicas (apertura/cierre) y filtrado de manchas pequeñas."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from lemna.constants import TARGET_RESOLUTION_M


def clean_mask(
    binary_mask: np.ndarray,
    opening_radius_px: int = 1,
    closing_radius_px: int = 1,
) -> np.ndarray:
    """Aplica apertura y cierre morfológico sobre una máscara binaria 2D ``(H, W)``.

    Parameters
    ----------
    binary_mask : np.ndarray
        Máscara booleana o ``{0, 1}`` de Lemna.
    opening_radius_px : int, optional
        Iteraciones de apertura para eliminar píxeles ruidosos aislados.
    closing_radius_px : int, optional
        Iteraciones de cierre para rellenar huecos internos pequeños.

    Returns
    -------
    np.ndarray
        Máscara limpia ``uint8`` en ``{0, 1}``.
    """
    if binary_mask.ndim != 2:
        raise ValueError(f"Se esperaba máscara 2D (H, W), recibido shape={binary_mask.shape}")

    cleaned = binary_mask.astype(bool)
    structure = ndimage.generate_binary_structure(2, 1)
    if opening_radius_px > 0:
        cleaned = ndimage.binary_opening(cleaned, structure=structure, iterations=opening_radius_px)
    if closing_radius_px > 0:
        cleaned = ndimage.binary_closing(cleaned, structure=structure, iterations=closing_radius_px)
    return cleaned.astype(np.uint8)


def remove_small_objects(
    binary_mask: np.ndarray,
    min_object_area_m2: float = 400.0,
    resolution_m: float = TARGET_RESOLUTION_M,
    connectivity: int = 8,
) -> np.ndarray:
    """Elimina componentes conexos cuya superficie sea menor a ``min_object_area_m2``.

    Parameters
    ----------
    binary_mask : np.ndarray
        Máscara binaria 2D ``(H, W)``.
    min_object_area_m2 : float, optional
        Superficie mínima en metros cuadrados (p. ej. 400 m2 = 4 píxeles a 10 m).
    resolution_m : float, optional
        Resolución espacial en metros.
    connectivity : int, optional
        Vecindad de componentes conexos (4 u 8).

    Returns
    -------
    np.ndarray
        Máscara filtrada ``uint8`` en ``{0, 1}``.
    """
    pixel_area_m2 = resolution_m * resolution_m
    min_pixels = max(1, int(np.ceil(min_object_area_m2 / pixel_area_m2)))
    structure = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    labeled_arr, n_objects = ndimage.label(binary_mask.astype(bool), structure=structure)
    if n_objects == 0:
        return np.zeros(binary_mask.shape, dtype=np.uint8)

    pixel_counts = np.bincount(labeled_arr.ravel())
    keep_label = pixel_counts >= min_pixels
    keep_label[0] = False
    return keep_label[labeled_arr].astype(np.uint8)
