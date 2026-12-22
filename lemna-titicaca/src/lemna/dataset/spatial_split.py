"""Partición anti-fuga por bloques espaciales (1x1 km) y fechas completas reservadas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SpatialSplit:
    """Especificación congelada e inmutable de la partición train/val/test."""

    block_size_m: float
    random_seed: int
    holdout_test_dates: tuple[str, ...]
    train_blocks: tuple[str, ...]
    val_blocks: tuple[str, ...]
    test_blocks: tuple[str, ...]
    split_hash: str

    def apply(self, pixels_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Aplica la partición y devuelve ``(train_df, test_df)`` sin fuga espacial ni temporal.

        Parameters
        ----------
        pixels_df : pandas.DataFrame
            Tabla de píxeles con columnas ``date`` y ``block_id``.

        Returns
        -------
        tuple of pandas.DataFrame
            Par ``(train_df, test_df)`` filtrado de forma determinista.
        """
        labeled_df = self.assign_labels(pixels_df)
        train_df = labeled_df[labeled_df["split"] == "train"].copy()
        test_df = labeled_df[labeled_df["split"] == "test"].copy()
        return train_df, test_df

    def split_frames(self, pixels_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Aplica la partición y devuelve ``(train_df, val_df, test_df)`` sin fuga espacial."""
        labeled_df = self.assign_labels(pixels_df)
        train_df = labeled_df[labeled_df["split"] == "train"].copy()
        val_df = labeled_df[labeled_df["split"] == "val"].copy()
        test_df = labeled_df[labeled_df["split"] == "test"].copy()
        return train_df, val_df, test_df

    def assign_labels(self, pixels_df: pd.DataFrame) -> pd.DataFrame:
        """Agrega ``block_id`` (si falta) y ``split`` (``train``, ``val``, ``test``) a ``pixels_df``."""
        output_df = pixels_df.copy()
        if "block_id" not in output_df.columns:
            output_df["block_id"] = assign_spatial_blocks(
                output_df["x"].to_numpy(),
                output_df["y"].to_numpy(),
                block_size_m=self.block_size_m,
            )
        block_to_split = {block_id: "train" for block_id in self.train_blocks}
        block_to_split.update({block_id: "val" for block_id in self.val_blocks})
        block_to_split.update({block_id: "test" for block_id in self.test_blocks})

        output_df["split"] = output_df["block_id"].map(block_to_split).fillna("train")
        if self.holdout_test_dates:
            is_holdout = output_df["date"].astype(str).isin(self.holdout_test_dates)
            output_df.loc[is_holdout, "split"] = "test"
        return output_df


def assign_spatial_blocks(
    x_coords_m: np.ndarray,
    y_coords_m: np.ndarray,
    block_size_m: float = 1000.0,
) -> np.ndarray:
    """Asigna un identificador ``bx_by`` por celda espacial métrica (EPSG:32719).

    Parameters
    ----------
    x_coords_m, y_coords_m : np.ndarray
        Coordenadas proyectadas en metros.
    block_size_m : float, optional
        Tamaño del lado de cada bloque espacial en metros (por defecto 1000 m).

    Returns
    -------
    np.ndarray
        Arreglo de cadenas ``bx_by`` con la misma longitud que ``x_coords_m``.
    """
    if block_size_m <= 0:
        raise ValueError(f"block_size_m debe ser positivo, recibido {block_size_m}")
    bx_arr = np.floor(np.asarray(x_coords_m, dtype=np.float64) / block_size_m).astype(np.int64)
    by_arr = np.floor(np.asarray(y_coords_m, dtype=np.float64) / block_size_m).astype(np.int64)
    return np.array([f"{bx}_{by}" for bx, by in zip(bx_arr, by_arr, strict=True)], dtype=object)


def compute_split_hash(split_payload: dict[str, object]) -> str:
    """Calcula un hash determinista corto (8 caracteres) sobre la especificación del split."""
    clean_payload = {k: v for k, v in split_payload.items() if k != "split_hash"}
    encoded = json.dumps(clean_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:8]


def build_split(
    pixels_df: pd.DataFrame,
    block_size_m: float = 1000.0,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    holdout_test_dates: Sequence[str] | None = None,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, SpatialSplit]:
    """Construye la partición por bloques espaciales + al menos una fecha completa en test.

    Parameters
    ----------
    pixels_df : pandas.DataFrame
        Tabla con columnas ``date``, ``x`` y ``y`` en EPSG:32719.
    block_size_m : float, optional
        Tamaño del bloque espacial en metros.
    val_ratio, test_ratio : float, optional
        Fracciones de bloques espaciales asignadas a validación y prueba.
    holdout_test_dates : Sequence of str or None, optional
        Fechas completas reservadas solo para test. Si está vacío y hay >1 fecha,
        se reserva automáticamente la fecha más reciente.
    random_seed : int, optional
        Semilla reproducible para barajar los bloques espaciales.

    Returns
    -------
    tuple
        Par ``(pixels_with_split_df, spatial_split)``.
    """
    required_cols = {"date", "x", "y"}
    missing = required_cols - set(pixels_df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en pixels_df: {sorted(missing)}")

    work_df = pixels_df.copy()
    work_df["block_id"] = assign_spatial_blocks(
        work_df["x"].to_numpy(),
        work_df["y"].to_numpy(),
        block_size_m=block_size_m,
    )

    unique_dates = sorted(work_df["date"].astype(str).unique().tolist())
    if holdout_test_dates:
        selected_test_dates = tuple(sorted(set(str(d) for d in holdout_test_dates)))
    else:
        selected_test_dates = (unique_dates[-1],) if len(unique_dates) > 1 else ()

    non_holdout_mask = ~work_df["date"].astype(str).isin(selected_test_dates)
    candidate_blocks = sorted(work_df.loc[non_holdout_mask, "block_id"].unique().tolist())

    rng = np.random.default_rng(random_seed)
    shuffled_blocks = list(candidate_blocks)
    rng.shuffle(shuffled_blocks)

    n_blocks = len(shuffled_blocks)
    effective_test_ratio = test_ratio if not selected_test_dates else test_ratio / 2.0
    n_test = int(round(n_blocks * effective_test_ratio))
    n_val = max(1, int(round(n_blocks * val_ratio))) if n_blocks >= 3 else 0
    if n_test + n_val >= n_blocks and n_blocks >= 2:
        n_test = min(n_test, max(0, n_blocks - 2))
        n_val = min(n_val, max(1, n_blocks - n_test - 1))

    test_blocks = tuple(sorted(shuffled_blocks[:n_test]))
    val_blocks = tuple(sorted(shuffled_blocks[n_test : n_test + n_val]))
    train_blocks = tuple(sorted(shuffled_blocks[n_test + n_val :]))

    payload: dict[str, object] = {
        "block_size_m": float(block_size_m),
        "random_seed": int(random_seed),
        "holdout_test_dates": list(selected_test_dates),
        "train_blocks": list(train_blocks),
        "val_blocks": list(val_blocks),
        "test_blocks": list(test_blocks),
    }
    split_obj = SpatialSplit(
        block_size_m=float(block_size_m),
        random_seed=int(random_seed),
        holdout_test_dates=selected_test_dates,
        train_blocks=train_blocks,
        val_blocks=val_blocks,
        test_blocks=test_blocks,
        split_hash=compute_split_hash(payload),
    )
    return split_obj.assign_labels(work_df), split_obj


def save_split(spatial_split: SpatialSplit, split_path: Path) -> Path:
    """Guarda ``split.json`` en disco."""
    split_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(spatial_split)
    for key in ("holdout_test_dates", "train_blocks", "val_blocks", "test_blocks"):
        payload[key] = list(payload[key])
    split_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return split_path


def sample_pixels_per_class(
    pixels_df: pd.DataFrame,
    max_per_class: int | None,
    *,
    class_col: str = "class_id",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Submuestrea deterministamente como máximo ``max_per_class`` píxeles por clase."""
    if max_per_class is None or max_per_class <= 0 or pixels_df.empty:
        return pixels_df
    class_vals = pixels_df[class_col].to_numpy()
    selected_idx_parts: list[np.ndarray] = []
    for class_val in np.unique(class_vals):
        cls_indices = np.flatnonzero(class_vals == class_val)
        if len(cls_indices) > max_per_class:
            rng = np.random.default_rng(random_seed + int(class_val))
            cls_indices = np.sort(rng.choice(cls_indices, size=max_per_class, replace=False))
        selected_idx_parts.append(cls_indices)
    if not selected_idx_parts:
        return pixels_df.iloc[0:0].copy()
    selected_idx = np.sort(np.concatenate(selected_idx_parts))
    return pixels_df.iloc[selected_idx].reset_index(drop=True)


def extract_unique_block_coords(
    pixels_df: pd.DataFrame,
    block_size_m: float = 1000.0,
) -> pd.DataFrame:
    """Reduce ``pixels_df`` a una fila representativa por ``(date, bx, by)`` para ``build_split``."""
    if block_size_m <= 0:
        raise ValueError(f"block_size_m debe ser positivo, recibido {block_size_m}")
    if pixels_df.empty:
        return pixels_df[["date", "x", "y"]].copy()
    bx_arr = np.floor(pixels_df["x"].to_numpy(dtype=np.float64) / block_size_m).astype(np.int64)
    by_arr = np.floor(pixels_df["y"].to_numpy(dtype=np.float64) / block_size_m).astype(np.int64)
    dedup_df = pd.DataFrame(
        {
            "date": pixels_df["date"].astype(str).to_numpy(),
            "x": pixels_df["x"].to_numpy(),
            "y": pixels_df["y"].to_numpy(),
            "_bx": bx_arr,
            "_by": by_arr,
        }
    ).drop_duplicates(subset=["date", "_bx", "_by"], keep="first")
    return dedup_df[["date", "x", "y"]].reset_index(drop=True)


def load_split(split_path: Path) -> SpatialSplit:
    """Carga ``split.json`` y devuelve una instancia ``SpatialSplit``."""
    raw_payload = json.loads(split_path.read_text(encoding="utf-8"))
    return SpatialSplit(
        block_size_m=float(raw_payload["block_size_m"]),
        random_seed=int(raw_payload["random_seed"]),
        holdout_test_dates=tuple(raw_payload["holdout_test_dates"]),
        train_blocks=tuple(raw_payload["train_blocks"]),
        val_blocks=tuple(raw_payload["val_blocks"]),
        test_blocks=tuple(raw_payload["test_blocks"]),
        split_hash=str(raw_payload["split_hash"]),
    )
