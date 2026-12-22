"""Extracción de parches 64x64 (.npz) para el entrenamiento opcional Nivel 3 (U-Net)."""

from __future__ import annotations

from typing import Any

import numpy as np

from lemna.constants import IGNORE_CLASS_ID
from lemna.dataset.spatial_split import SpatialSplit, assign_spatial_blocks


def extract_patches(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    patch_size_px: int = 64,
    stride_px: int = 32,
    min_labeled_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrae ventanas deslizantes ``(N, C, P, P)`` y etiquetas ``(N, P, P)`` válidas.

    Parameters
    ----------
    image_chw : np.ndarray
        Imagen multibanda con forma ``(C, H, W)``.
    label_hw : np.ndarray
        Ráster de etiquetas ``uint8`` con forma ``(H, W)`` y ``255`` como ignorado.
    patch_size_px : int, optional
        Tamaño cuadrado del parche en píxeles (por defecto 64).
    stride_px : int, optional
        Paso de la ventana deslizante en píxeles (por defecto 32).
    min_labeled_fraction : float, optional
        Proporción mínima de píxeles etiquetados para conservar el parche.

    Returns
    -------
    tuple of np.ndarray
        Par ``(patches_x, patches_y)`` en ``float32`` y ``uint8`` respectivamente.
    """
    if image_chw.ndim != 3:
        raise ValueError(f"Se esperaba image_chw 3D (C, H, W), recibido shape={image_chw.shape}")
    if image_chw.shape[1:] != label_hw.shape:
        raise ValueError(
            f"Dimensiones espaciales incompatibles: {image_chw.shape[1:]} vs {label_hw.shape}"
        )

    channels, height, width = image_chw.shape
    selected_rc: list[tuple[int, int]] = []

    for row in range(0, height - patch_size_px + 1, stride_px):
        for col in range(0, width - patch_size_px + 1, stride_px):
            label_patch = label_hw[row : row + patch_size_px, col : col + patch_size_px]
            if float(np.mean(label_patch != IGNORE_CLASS_ID)) >= min_labeled_fraction:
                selected_rc.append((row, col))

    n_patches = len(selected_rc)
    if n_patches == 0:
        return (
            np.empty((0, channels, patch_size_px, patch_size_px), dtype=np.float32),
            np.empty((0, patch_size_px, patch_size_px), dtype=np.uint8),
        )

    patches_x = np.empty((n_patches, channels, patch_size_px, patch_size_px), dtype=np.float32)
    patches_y = np.empty((n_patches, patch_size_px, patch_size_px), dtype=np.uint8)
    for idx, (row, col) in enumerate(selected_rc):
        patches_y[idx] = label_hw[row : row + patch_size_px, col : col + patch_size_px]
        patch_view = image_chw[:, row : row + patch_size_px, col : col + patch_size_px]
        np.copyto(patches_x[idx], patch_view)
        if np.isnan(patches_x[idx]).any():
            np.nan_to_num(patches_x[idx], nan=0.0, copy=False)
    return patches_x, patches_y


_SPLIT_NAME_TO_ID: dict[str, int] = {"train": 0, "val": 1, "test": 2}
_SPLIT_ID_TO_NAME: tuple[str, ...] = ("train", "val", "test")


def _build_split_id_grid(
    height: int,
    width: int,
    transform: Any,
    spatial_split: SpatialSplit,
) -> np.ndarray:
    """Construye una grilla compacta ``uint8`` (0=train, 1=val, 2=test) sin strings por píxel."""
    block_to_split_id = {b: 0 for b in spatial_split.train_blocks}
    block_to_split_id.update({b: 1 for b in spatial_split.val_blocks})
    block_to_split_id.update({b: 2 for b in spatial_split.test_blocks})
    block_size_m = spatial_split.block_size_m

    cols_idx = np.arange(width, dtype=np.float64)
    rows_idx = np.arange(height, dtype=np.float64)

    if getattr(transform, "b", 0.0) == 0.0 and getattr(transform, "d", 0.0) == 0.0:
        x_coords = transform.c + (cols_idx + 0.5) * transform.a
        y_coords = transform.f + (rows_idx + 0.5) * transform.e
        bx_cols = np.floor(x_coords / block_size_m).astype(np.int64)
        by_rows = np.floor(y_coords / block_size_m).astype(np.int64)

        uniq_bx, col_inv = np.unique(bx_cols, return_inverse=True)
        uniq_by, row_inv = np.unique(by_rows, return_inverse=True)
        block_table = np.zeros((len(uniq_by), len(uniq_bx)), dtype=np.uint8)
        for iy, by in enumerate(uniq_by):
            for ix, bx in enumerate(uniq_bx):
                block_table[iy, ix] = block_to_split_id.get(f"{bx}_{by}", 0)
        return block_table[row_inv[:, None], col_inv[None, :]]

    grid_x, grid_y = np.meshgrid(
        transform.c + (cols_idx + 0.5) * transform.a,
        transform.f + (rows_idx + 0.5) * transform.e,
    )
    if getattr(transform, "b", 0.0) != 0.0 or getattr(transform, "d", 0.0) != 0.0:
        col_grid, row_grid = np.meshgrid(cols_idx, rows_idx)
        grid_x = transform.c + (col_grid + 0.5) * transform.a + (row_grid + 0.5) * transform.b
        grid_y = transform.f + (col_grid + 0.5) * transform.d + (row_grid + 0.5) * transform.e
    blocks_flat = assign_spatial_blocks(
        grid_x.ravel(), grid_y.ravel(), block_size_m=block_size_m
    )
    return np.fromiter(
        (block_to_split_id.get(b, 0) for b in blocks_flat),
        dtype=np.uint8,
        count=height * width,
    ).reshape(height, width)


def extract_patches_with_splits(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    transform: Any,
    spatial_split: SpatialSplit,
    scene_date: str,
    patch_size_px: int = 64,
    stride_px: int = 32,
    min_labeled_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrae parches asignando cada parche a ``train``, ``val`` o ``test`` sin fuga.

    Los parches que cruzan la frontera entre bloques espaciales de distintos splits
    se descartan para impedir solapamiento entre conjuntos.
    """
    if image_chw.ndim != 3:
        raise ValueError(f"Se esperaba image_chw 3D (C, H, W), recibido shape={image_chw.shape}")
    if image_chw.shape[1:] != label_hw.shape:
        raise ValueError(
            f"Dimensiones espaciales incompatibles: {image_chw.shape[1:]} vs {label_hw.shape}"
        )

    channels, height, width = image_chw.shape
    is_holdout = str(scene_date) in set(spatial_split.holdout_test_dates)
    split_grid_id = (
        None if is_holdout else _build_split_id_grid(height, width, transform, spatial_split)
    )

    selected_items: list[tuple[int, int, str]] = []

    for row in range(0, height - patch_size_px + 1, stride_px):
        for col in range(0, width - patch_size_px + 1, stride_px):
            label_patch = label_hw[row : row + patch_size_px, col : col + patch_size_px]
            if float(np.mean(label_patch != IGNORE_CLASS_ID)) < min_labeled_fraction:
                continue

            if is_holdout:
                patch_split = "test"
            else:
                assert split_grid_id is not None
                split_patch = split_grid_id[row : row + patch_size_px, col : col + patch_size_px]
                first_split_id = int(split_patch[0, 0])
                if not bool(np.all(split_patch == first_split_id)):
                    # Descartar parche de frontera para evitar fuga espacial entre splits
                    continue
                patch_split = _SPLIT_ID_TO_NAME[first_split_id]

            selected_items.append((row, col, patch_split))

    del split_grid_id
    n_patches = len(selected_items)
    if n_patches == 0:
        return (
            np.empty((0, channels, patch_size_px, patch_size_px), dtype=np.float32),
            np.empty((0, patch_size_px, patch_size_px), dtype=np.uint8),
            np.empty((0,), dtype=object),
        )

    patches_x = np.empty((n_patches, channels, patch_size_px, patch_size_px), dtype=np.float32)
    patches_y = np.empty((n_patches, patch_size_px, patch_size_px), dtype=np.uint8)
    splits_arr = np.empty((n_patches,), dtype=object)
    for idx, (row, col, patch_split) in enumerate(selected_items):
        patches_y[idx] = label_hw[row : row + patch_size_px, col : col + patch_size_px]
        patch_view = image_chw[:, row : row + patch_size_px, col : col + patch_size_px]
        np.copyto(patches_x[idx], patch_view)
        if np.isnan(patches_x[idx]).any():
            np.nan_to_num(patches_x[idx], nan=0.0, copy=False)
        splits_arr[idx] = patch_split

    return patches_x, patches_y, splits_arr
