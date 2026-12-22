"""Métricas de segmentación (IoU, F1, precisión, recall, matriz de confusión y error de área)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lemna.constants import CLASS_IDS, ID_TO_CLASS_NAME, SQUARE_METERS_PER_HECTARE, TARGET_RESOLUTION_M


@dataclass(frozen=True)
class SegmentationMetrics:
    """Contenedor tipado con el esquema exacto de ``metrics.json`` (Sección 9.2)."""

    run_id: str
    evaluated_on: str
    split_hash: str
    overall: dict[str, float]
    per_class: dict[str, dict[str, float]]
    area_error_ha: dict[str, float]
    confusion_matrix: pd.DataFrame

    def to_json_dict(self) -> dict[str, Any]:
        """Serializa las métricas al diccionario JSON estándar de la arquitectura."""
        return {
            "run_id": self.run_id,
            "evaluated_on": self.evaluated_on,
            "split_hash": self.split_hash,
            "overall": self.overall,
            "per_class": self.per_class,
            "area_error_ha": self.area_error_ha,
        }


def compute_area_error(
    predicted_ha: Sequence[float],
    reference_ha: Sequence[float],
    scene_dates: Sequence[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calcula MAE y sesgo (predicho - referencia) del área de Lemna en hectáreas.

    Parameters
    ----------
    predicted_ha : Sequence of float
        Superficie predicha por escena en hectáreas.
    reference_ha : Sequence of float
        Superficie de referencia por escena en hectáreas.
    scene_dates : Sequence of str or None, optional
        Fechas ISO asociadas a cada observación.

    Returns
    -------
    tuple
        Par ``(summary_dict, area_error_df)`` con claves ``mae`` y ``bias``.
    """
    pred_arr = np.asarray(predicted_ha, dtype=np.float64)
    ref_arr = np.asarray(reference_ha, dtype=np.float64)
    if pred_arr.shape != ref_arr.shape:
        raise ValueError(
            f"predicted_ha y reference_ha deben tener la misma longitud: "
            f"{len(pred_arr)} vs {len(ref_arr)}"
        )

    diff_arr = pred_arr - ref_arr
    mae_ha = float(np.mean(np.abs(diff_arr))) if len(diff_arr) > 0 else 0.0
    bias_ha = float(np.mean(diff_arr)) if len(diff_arr) > 0 else 0.0
    dates_col = list(scene_dates) if scene_dates is not None else [f"scene_{i}" for i in range(len(pred_arr))]

    area_error_df = pd.DataFrame(
        {
            "date": dates_col,
            "area_ref_ha": ref_arr,
            "area_pred_ha": pred_arr,
            "error_ha": diff_arr,
            "abs_error_ha": np.abs(diff_arr),
        }
    )
    return {"mae": round(mae_ha, 4), "bias": round(bias_ha, 4)}, area_error_df


def compute_segmentation_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    run_id: str = "",
    evaluated_on: str = "test",
    split_hash: str = "",
    predicted_ha: Sequence[float] | None = None,
    reference_ha: Sequence[float] | None = None,
    resolution_m: float = TARGET_RESOLUTION_M,
) -> SegmentationMetrics:
    """Calcula IoU, F1, precisión, recall por clase, matriz de confusión y error de área.

    Parameters
    ----------
    y_true : array-like of int
        Etiquetas verdaderas en ``CLASS_IDS``.
    y_pred : array-like of int
        Etiquetas predichas en ``CLASS_IDS``.
    run_id : str, optional
        Identificador del run evaluado.
    evaluated_on : str, optional
        Partición evaluada (``test`` o ``val``).
    split_hash : str, optional
        Hash del archivo ``split.json``.
    predicted_ha, reference_ha : Sequence of float or None, optional
        Áreas por escena en hectáreas; si se omiten, se estiman desde los píxeles de ``lemna``.
    resolution_m : float, optional
        Tamaño de píxel en metros para conversión de píxeles a hectáreas.

    Returns
    -------
    SegmentationMetrics
        Objeto con métricas globales, por clase, error de área y matriz de confusión.
    """
    true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"y_true y y_pred deben tener la misma longitud: {len(true_arr)} vs {len(pred_arr)}"
        )

    ordered_ids = sorted(ID_TO_CLASS_NAME.keys())
    class_names = [ID_TO_CLASS_NAME[cid] for cid in ordered_ids]
    id_to_pos = {cid: pos for pos, cid in enumerate(ordered_ids)}

    n_classes = len(ordered_ids)
    matrix_arr = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t_val, p_val in zip(true_arr, pred_arr, strict=True):
        if t_val in id_to_pos and p_val in id_to_pos:
            matrix_arr[id_to_pos[t_val], id_to_pos[p_val]] += 1

    confusion_df = pd.DataFrame(matrix_arr, index=class_names, columns=class_names)
    total_pixels = int(matrix_arr.sum())
    accuracy = float(np.trace(matrix_arr) / total_pixels) if total_pixels > 0 else 0.0

    per_class: dict[str, dict[str, float]] = {}
    present_f1s: list[float] = []
    for pos, name in enumerate(class_names):
        tp = int(matrix_arr[pos, pos])
        fp = int(matrix_arr[:, pos].sum() - tp)
        fn = int(matrix_arr[pos, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score_val = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        iou_val = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        per_class[name] = {
            "iou": round(float(iou_val), 4),
            "f1": round(float(f1_score_val), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
        }
        if (tp + fn) > 0:
            present_f1s.append(f1_score_val)

    macro_f1 = float(np.mean(present_f1s)) if present_f1s else 0.0
    if predicted_ha is not None and reference_ha is not None:
        area_summary, _ = compute_area_error(predicted_ha, reference_ha)
    else:
        pixel_area_ha = (resolution_m * resolution_m) / SQUARE_METERS_PER_HECTARE
        lemna_id = CLASS_IDS["lemna"]
        pred_lemna_ha = float(np.sum(pred_arr == lemna_id)) * pixel_area_ha
        ref_lemna_ha = float(np.sum(true_arr == lemna_id)) * pixel_area_ha
        area_summary, _ = compute_area_error([pred_lemna_ha], [ref_lemna_ha])

    return SegmentationMetrics(
        run_id=run_id,
        evaluated_on=evaluated_on,
        split_hash=split_hash,
        overall={"accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4)},
        per_class=per_class,
        area_error_ha=area_summary,
        confusion_matrix=confusion_df,
    )
