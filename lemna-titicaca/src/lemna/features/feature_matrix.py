"""Construcción de la matriz tabular de features a partir de bandas, índices y textura."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from lemna.features.texture import compute_local_mean_and_std


def build_feature_matrix(
    bands_map: Mapping[str, np.ndarray],
    indices_map: Mapping[str, np.ndarray],
    valid_mask: np.ndarray,
    texture_layers: Sequence[str] = ("B08", "fai"),
    texture_window_px: int = 3,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Construye una tabla de features por píxel para los puntos dentro de ``valid_mask``.

    Parameters
    ----------
    bands_map : Mapping of str to np.ndarray
        Diccionario nombre de banda -> array 2D ``(H, W)``.
    indices_map : Mapping of str to np.ndarray
        Diccionario nombre de índice en minúscula -> array 2D ``(H, W)``.
    valid_mask : np.ndarray
        Máscara booleana ``(H, W)`` de píxeles a extraer.
    texture_layers : Sequence of str, optional
        Capas sobre las cuales calcular media y desviación estándar local.
    texture_window_px : int, optional
        Tamaño de ventana de textura en píxeles.

    Returns
    -------
    tuple
        Tupla ``(features_df, row_indices, col_indices)``.
    """
    rows, cols = np.where(valid_mask.astype(bool))
    combined_layers: dict[str, np.ndarray] = {**bands_map, **indices_map}
    columns: dict[str, np.ndarray] = {}

    for layer_name, layer_arr in combined_layers.items():
        columns[layer_name] = layer_arr[rows, cols].astype(np.float32)

    for target_name in texture_layers:
        if target_name not in combined_layers:
            continue
        mean_arr, std_arr = compute_local_mean_and_std(
            combined_layers[target_name], window_px=texture_window_px
        )
        columns[f"{target_name}_mean_{texture_window_px}px"] = mean_arr[rows, cols]
        columns[f"{target_name}_std_{texture_window_px}px"] = std_arr[rows, cols]
        del mean_arr, std_arr

    features_df = pd.DataFrame(columns)
    return features_df, rows, cols
