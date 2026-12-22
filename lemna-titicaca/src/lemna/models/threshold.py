"""Nivel 1 — Clasificador por umbrales espectrales compatible con la API fit/predict."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lemna.config import ThresholdConfig
from lemna.constants import CLASS_IDS


class ThresholdClassifier:
    """Estimador de línea base por umbrales de FAI y NDVI con interfaz ``fit``/``predict``.

    Parameters
    ----------
    threshold_cfg : ThresholdConfig or None, optional
        Configuración de umbrales y grilla de calibración.
    """

    def __init__(self, threshold_cfg: ThresholdConfig | None = None) -> None:
        cfg = threshold_cfg or ThresholdConfig()
        self.calibration_mode = cfg.calibration_mode
        self.fai_min = cfg.fai_min
        self.ndvi_min = cfg.ndvi_min
        self.ndvi_max = cfg.ndvi_max
        self.use_ndavi = cfg.use_ndavi
        self.ndavi_min = cfg.ndavi_min
        self.fai_grid = cfg.fai_grid
        self.ndvi_grid = cfg.ndvi_grid

    def fit(self, features_df: pd.DataFrame, class_ids: np.ndarray) -> ThresholdClassifier:
        """Calibra ``fai_min`` y ``ndvi_min`` en grilla sobre train si ``calibration_mode`` lo pide.

        Parameters
        ----------
        features_df : pandas.DataFrame
            Tabla con columnas ``fai`` y ``ndvi`` del conjunto de entrenamiento.
        class_ids : np.ndarray
            Etiquetas verdaderas de entrenamiento.

        Returns
        -------
        ThresholdClassifier
            Instancia calibrada.
        """
        if self.calibration_mode != "grid_search":
            return self

        fai_vals = features_df["fai"].to_numpy(dtype=np.float32)
        ndvi_vals = features_df["ndvi"].to_numpy(dtype=np.float32)
        is_lemna_true = np.asarray(class_ids) == CLASS_IDS["lemna"]

        best_f1 = -1.0
        best_pair = (self.fai_min, self.ndvi_min)
        for fai_cand in self.fai_grid:
            for ndvi_cand in self.ndvi_grid:
                is_pred = (
                    (fai_vals >= fai_cand)
                    & (ndvi_vals >= ndvi_cand)
                    & (ndvi_vals <= self.ndvi_max)
                )
                tp = int(np.sum(is_pred & is_lemna_true))
                fp = int(np.sum(is_pred & (~is_lemna_true)))
                fn = int(np.sum((~is_pred) & is_lemna_true))
                denom = 2 * tp + fp + fn
                f1_val = (2 * tp / denom) if denom > 0 else 0.0
                if f1_val > best_f1:
                    best_f1 = f1_val
                    best_pair = (float(fai_cand), float(ndvi_cand))

        self.fai_min, self.ndvi_min = best_pair
        return self

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """Predice ids de clase (``water``=0 o ``lemna``=1) sobre una tabla de píxeles.

        Parameters
        ----------
        features_df : pandas.DataFrame
            Tabla con columnas ``fai`` y ``ndvi`` (y ``ndavi`` si ``use_ndavi=True``).

        Returns
        -------
        np.ndarray
            Predicciones ``uint8`` en ``{0, 1}``.
        """
        fai_vals = features_df["fai"].to_numpy(dtype=np.float32)
        ndvi_vals = features_df["ndvi"].to_numpy(dtype=np.float32)
        is_lemna = (
            np.isfinite(fai_vals)
            & np.isfinite(ndvi_vals)
            & (fai_vals >= self.fai_min)
            & (ndvi_vals >= self.ndvi_min)
            & (ndvi_vals <= self.ndvi_max)
        )
        if self.use_ndavi and "ndavi" in features_df.columns:
            ndavi_vals = features_df["ndavi"].to_numpy(dtype=np.float32)
            is_lemna = is_lemna & np.isfinite(ndavi_vals) & (ndavi_vals >= self.ndavi_min)

        return np.where(is_lemna, CLASS_IDS["lemna"], CLASS_IDS["water"]).astype(np.uint8)

    def predict_mask(
        self,
        fai_arr: np.ndarray,
        ndvi_arr: np.ndarray,
        valid_water_mask: np.ndarray,
        ndavi_arr: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predice máscara 2D ``uint8`` en ``{0, 1}`` directamente sobre arrays espaciales."""
        is_lemna = (
            valid_water_mask.astype(bool)
            & np.isfinite(fai_arr)
            & np.isfinite(ndvi_arr)
            & (fai_arr >= self.fai_min)
            & (ndvi_arr >= self.ndvi_min)
            & (ndvi_arr <= self.ndvi_max)
        )
        if self.use_ndavi and ndavi_arr is not None:
            is_lemna = is_lemna & np.isfinite(ndavi_arr) & (ndavi_arr >= self.ndavi_min)
        return is_lemna.astype(np.uint8)
