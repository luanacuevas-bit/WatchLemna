"""Tests de morfología y vectorización: un cuadrado 10x10 píxeles a 10 m = 1.0 ha exactas."""

from __future__ import annotations

import numpy as np
import pytest

from lemna.postprocessing.morphology import clean_mask, remove_small_objects
from lemna.postprocessing.vectorize import add_polygon_attributes, mask_to_polygons


def test_remove_small_objects_and_clean_mask():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0, 0] = 1  # 1 píxel = 100 m2 (< 400 m2)
    mask[4:7, 4:7] = 1  # 9 píxeles = 900 m2 (>= 400 m2)

    filtered = remove_small_objects(mask, min_object_area_m2=400.0, resolution_m=10.0)
    assert filtered[0, 0] == 0
    assert int(filtered.sum()) == 9

    cleaned = clean_mask(filtered, opening_radius_px=1, closing_radius_px=1)
    assert int(cleaned.sum()) >= 5


def test_mask_to_polygons_10x10_pixels_equals_one_hectare():
    affine = pytest.importorskip("affine")
    pytest.importorskip("rasterio")
    pytest.importorskip("geopandas")

    binary_mask = np.zeros((14, 14), dtype=np.uint8)
    binary_mask[2:12, 2:12] = 1  # exactamente 10x10 píxeles a 10 m = 10 000 m2 = 1.0 ha
    transform = affine.Affine(10.0, 0.0, 390000.0, 0.0, -10.0, 8250000.0)

    polygons_gdf = mask_to_polygons(binary_mask, transform=transform, crs="EPSG:32719")
    enriched_gdf = add_polygon_attributes(polygons_gdf, scene_date="2026-05-14")

    assert len(enriched_gdf) == 1
    assert np.isclose(enriched_gdf.loc[0, "area_ha"], 1.0, atol=1e-4)
    assert enriched_gdf.loc[0, "date"] == "2026-05-14"
