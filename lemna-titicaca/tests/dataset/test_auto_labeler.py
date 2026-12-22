"""Pruebas unitarias para el pre-etiquetado espectral automatizado."""

from __future__ import annotations

import numpy as np
import pandas as pd
from rasterio.transform import from_origin

from lemna.constants import CLASS_IDS
from lemna.dataset.auto_labeler import (
    build_auto_label_masks,
    compute_pairwise_separability,
    masks_to_label_geodataframe,
)


def test_auto_label_masks_separates_four_classes() -> None:
    shape_hw = (20, 20)
    fai = np.full(shape_hw, -0.05, dtype=np.float32)
    ndvi = np.full(shape_hw, -0.10, dtype=np.float32)
    ndavi = np.full(shape_hw, -0.05, dtype=np.float32)
    mndwi = np.full(shape_hw, 0.35, dtype=np.float32)
    water_mask = np.ones(shape_hw, dtype=np.uint8)
    cloud_mask = np.zeros(shape_hw, dtype=np.uint8)

    # Zona Lemna sobre agua: filas 2..7, cols 2..7
    fai[2:8, 2:8] = 0.08
    ndvi[2:8, 2:8] = 0.45
    ndavi[2:8, 2:8] = 0.40

    # Zona Totora emergente (fuera de water_mask): filas 12..17, cols 2..7
    water_mask[12:18, 2:8] = 0
    ndvi[12:18, 2:8] = 0.65
    ndavi[12:18, 2:8] = 0.55
    mndwi[12:18, 2:8] = -0.20

    # Zona Nube: filas 12..17, cols 12..17
    cloud_mask[12:18, 12:18] = 1

    masks = build_auto_label_masks(
        fai, ndvi, ndavi, mndwi, water_mask, cloud_mask, edge_erosion_px=1
    )

    assert masks[CLASS_IDS["lemna"]][4, 4]
    assert not masks[CLASS_IDS["water"]][4, 4]
    assert masks[CLASS_IDS["totora"]][14, 4]
    assert masks[CLASS_IDS["cloud_shadow"]][14, 14]
    assert masks[CLASS_IDS["water"]][1, 15]


def test_masks_to_label_geodataframe_and_separability() -> None:
    mask_lemna = np.zeros((20, 20), dtype=bool)
    mask_water = np.zeros((20, 20), dtype=bool)
    mask_lemna[2:8, 2:8] = True  # 36 px * 100 m2 = 3600 m2 >= 400 m2
    mask_water[10:18, 10:18] = True

    transform = from_origin(390000.0, 8250000.0, 10.0, 10.0)
    gdf = masks_to_label_geodataframe(
        {CLASS_IDS["water"]: mask_water, CLASS_IDS["lemna"]: mask_lemna},
        transform=transform,
        crs="EPSG:32719",
        scene_date="2026-06-01",
        min_polygon_area_m2=400.0,
    )
    assert len(gdf) == 2
    assert set(gdf["class_name"]) == {"water", "lemna"}

    df = pd.DataFrame({
        "class_id": [0, 0, 0, 1, 1, 1],
        "fai": [-0.05, -0.04, -0.06, 0.08, 0.09, 0.10],
        "ndvi": [-0.1, -0.15, -0.05, 0.45, 0.50, 0.48],
    })
    sep_df = compute_pairwise_separability(df, ["fai", "ndvi"], class_a=1, class_b=0)
    assert not sep_df.empty
    assert (sep_df["cohens_d_abs"] > 5.0).all()
