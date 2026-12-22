"""Tests de métricas de segmentación, casos límite y validación de split_hash."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lemna.evaluation.metrics import compute_area_error, compute_segmentation_metrics
from lemna.evaluation.validation import validate_comparable_runs


def test_compute_segmentation_metrics_perfect_and_empty_cases():
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    perfect = compute_segmentation_metrics(y_true, y_true, run_id="r_ok", split_hash="abc12345")
    assert perfect.overall["accuracy"] == 1.0
    assert perfect.per_class["lemna"]["iou"] == 1.0
    assert perfect.per_class["lemna"]["f1"] == 1.0

    empty_lemna = np.array([0, 0, 0, 0, 2, 2, 3, 3])
    missed = compute_segmentation_metrics(y_true, empty_lemna, run_id="r_zero", split_hash="abc12345")
    assert missed.per_class["lemna"]["iou"] == 0.0
    assert missed.per_class["lemna"]["f1"] == 0.0


def test_compute_area_error_mae_and_bias():
    summary, area_df = compute_area_error([12.0, 8.0], [10.0, 10.0], scene_dates=["2026-05-01", "2026-06-01"])
    assert summary["mae"] == 2.0
    assert summary["bias"] == 0.0
    assert len(area_df) == 2


def test_validate_comparable_runs_rejects_mismatched_split_hash():
    mismatched_df = pd.DataFrame(
        [
            {"run_id": "r1", "split_hash": "aaaa1111"},
            {"run_id": "r2", "split_hash": "bbbb2222"},
        ]
    )
    with pytest.raises(ValueError, match="split_hash distintos"):
        validate_comparable_runs(mismatched_df)
