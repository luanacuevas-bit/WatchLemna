"""Generación de máscara de nubes y sombras a partir de la banda SCL de Sen2Cor."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from lemna.constants import SCL_INVALID_CLASSES


def build_cloud_mask(
    scl_arr: np.ndarray,
    invalid_classes: Sequence[int] = SCL_INVALID_CLASSES,
    dilation_px: int = 1,
) -> np.ndarray:
    """Construye máscara binaria de nubes y sombras (1 = nube/sombra, 0 = despejado).

    Parameters
    ----------
    scl_arr : np.ndarray
        Banda Scene Classification Layer ``(H, W)`` en enteros.
    invalid_classes : Sequence of int, optional
        Códigos SCL considerados inválidos (por defecto 3, 8, 9, 10).
    dilation_px : int, optional
        Iteraciones de dilatación morfológica para cubrir bordes de nube.

    Returns
    -------
    np.ndarray
        Máscara ``uint8`` en ``{0, 1}`` con la misma forma que ``scl_arr``.
    """
    if scl_arr.ndim != 2:
        raise ValueError(f"Se esperaba scl_arr 2D (H, W), recibido shape={scl_arr.shape}")

    cloud_mask = np.isin(scl_arr, list(invalid_classes))
    if dilation_px > 0:
        structure = ndimage.generate_binary_structure(2, 2)
        cloud_mask = ndimage.binary_dilation(
            cloud_mask,
            structure=structure,
            iterations=dilation_px,
        )
    return cloud_mask.astype(np.uint8)
