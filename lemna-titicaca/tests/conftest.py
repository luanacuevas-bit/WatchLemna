"""Fixtures sintéticas ligeras para los tests del paquete lemna."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def project_root_dir() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def synthetic_bands_10x10() -> dict[str, np.ndarray]:
    """Raster sintético 10x10: mitad izquierda agua abierta, mitad derecha Lemna densa."""
    water_col = np.zeros((10, 5), dtype=np.float32)
    lemna_col = np.ones((10, 5), dtype=np.float32)
    return {
        "B02": np.hstack([water_col + 0.05, lemna_col * 0.04]),
        "B03": np.hstack([water_col + 0.06, lemna_col * 0.08]),
        "B04": np.hstack([water_col + 0.04, lemna_col * 0.10]),
        "B08": np.hstack([water_col + 0.02, lemna_col * 0.40]),
        "B11": np.hstack([water_col + 0.01, lemna_col * 0.14]),
    }


@pytest.fixture
def synthetic_pixels_df() -> pd.DataFrame:
    """Tabla mínima multi-fecha y multi-bloque en coordenadas UTM 19S."""
    rows = []
    for scene_date in ("2026-01-10", "2026-03-15", "2026-06-20"):
        for bx in range(5):
            for by in range(4):
                rows.append(
                    {
                        "date": scene_date,
                        "x": 390000.0 + bx * 1000.0 + 50.0,
                        "y": 8240000.0 + by * 1000.0 + 50.0,
                        "B04": 0.04 if (bx + by) % 2 == 0 else 0.10,
                        "B08": 0.02 if (bx + by) % 2 == 0 else 0.40,
                        "fai": -0.01 if (bx + by) % 2 == 0 else 0.30,
                        "ndvi": -0.33 if (bx + by) % 2 == 0 else 0.60,
                        "class_id": (bx + by) % 4,
                    }
                )
    return pd.DataFrame(rows)
