"""Gráficos de evaluación de modelos: matriz de confusión e importancia de features."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_confusion_matrix(
    confusion_df: pd.DataFrame,
    title: str = "Matriz de confusión",
) -> plt.Figure:
    """Genera y devuelve la figura de la matriz de confusión sin escribir en disco.

    Parameters
    ----------
    confusion_df : pandas.DataFrame
        Matriz de confusión con clases reales en filas y predichas en columnas.
    title : str, optional
        Título del gráfico.

    Returns
    -------
    matplotlib.figure.Figure
        Figura generada.
    """
    values_arr = confusion_df.to_numpy()
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(values_arr, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    axis.set_xticks(range(len(confusion_df.columns)))
    axis.set_xticklabels(confusion_df.columns, rotation=30, ha="right")
    axis.set_yticks(range(len(confusion_df.index)))
    axis.set_yticklabels(confusion_df.index)
    axis.set_xlabel("Predicho")
    axis.set_ylabel("Real")
    axis.set_title(title)

    threshold = values_arr.max() / 2.0 if values_arr.size else 0.0
    for row_idx in range(values_arr.shape[0]):
        for col_idx in range(values_arr.shape[1]):
            text_color = "white" if values_arr[row_idx, col_idx] > threshold else "black"
            axis.text(
                col_idx,
                row_idx,
                f"{values_arr[row_idx, col_idx]:,}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )
    figure.tight_layout()
    return figure


def plot_feature_importance(
    feature_names: Sequence[str],
    importances: Sequence[float],
    top_k: int = 15,
    title: str = "Importancia de features",
) -> plt.Figure:
    """Genera un gráfico de barras horizontales con las features más relevantes.

    Parameters
    ----------
    feature_names : Sequence of str
        Nombres de las features del modelo.
    importances : Sequence of float
        Importancias numéricas asociadas (p. ej. ``feature_importances_``).
    top_k : int, optional
        Número máximo de features a mostrar.
    title : str, optional
        Título del gráfico.

    Returns
    -------
    matplotlib.figure.Figure
        Figura generada.
    """
    imp_df = (
        pd.DataFrame({"feature": list(feature_names), "importance": list(importances)})
        .sort_values("importance", ascending=False)
        .head(top_k)
        .sort_values("importance", ascending=True)
    )
    figure, axis = plt.subplots(figsize=(7, max(3.5, 0.32 * len(imp_df))))
    axis.barh(imp_df["feature"], imp_df["importance"], color="#1b9e77")
    axis.set_xlabel("Importancia")
    axis.set_title(title)
    figure.tight_layout()
    return figure
