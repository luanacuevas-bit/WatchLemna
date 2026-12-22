"""Tests de índices espectrales, reflectancia Baseline 04.00 y máscaras SCL."""

from __future__ import annotations

import numpy as np

from lemna.features.spectral_indices import compute_fai, compute_ndavi, compute_ndvi
from lemna.features.texture import compute_local_mean, compute_local_mean_and_std, compute_local_std
from lemna.preprocessing.cloud_mask import build_cloud_mask
from lemna.preprocessing.reflectance import scale_reflectance


def test_compute_ndvi_known_manual_value():
    nir_arr = np.array([[0.4]], dtype=np.float32)
    red_arr = np.array([[0.1]], dtype=np.float32)
    ndvi_arr = compute_ndvi(nir_arr, red_arr)
    assert np.isclose(ndvi_arr[0, 0], 0.6, atol=1e-5)


def test_compute_fai_returns_nan_outside_water(synthetic_bands_10x10: dict[str, np.ndarray]):
    water_mask = np.ones((10, 10), dtype=np.uint8)
    water_mask[0, 0] = 0
    fai_arr = compute_fai(
        synthetic_bands_10x10["B04"],
        synthetic_bands_10x10["B08"],
        synthetic_bands_10x10["B11"],
        water_mask=water_mask,
    )
    assert np.isnan(fai_arr[0, 0])
    assert fai_arr[5, 8] > fai_arr[5, 1]


def test_compute_ndavi_separates_vegetation(synthetic_bands_10x10: dict[str, np.ndarray]):
    ndavi_arr = compute_ndavi(synthetic_bands_10x10["B08"], synthetic_bands_10x10["B02"])
    assert ndavi_arr[5, 8] > 0.7
    assert ndavi_arr[5, 1] < 0.0


def test_scale_reflectance_applies_baseline_0400_offset():
    dn_arr = np.array([[2000, 0]], dtype=np.uint16)
    pre_arr = scale_reflectance(dn_arr, "2021-05-10")
    post_arr = scale_reflectance(dn_arr, "2026-05-10")
    assert np.isclose(pre_arr[0, 0], 0.20, atol=1e-5)
    assert np.isclose(post_arr[0, 0], 0.10, atol=1e-5)
    assert np.isnan(post_arr[0, 1])


def test_build_cloud_mask_marks_scl_invalid_classes():
    scl_arr = np.full((5, 5), 6, dtype=np.uint8)
    scl_arr[2, 2] = 9  # nube alta
    cloud_mask = build_cloud_mask(scl_arr, dilation_px=0)
    assert cloud_mask[2, 2] == 1
    assert int(cloud_mask.sum()) == 1


def test_compute_local_mean_and_std_matches_separate_calls():
    arr = np.array(
        [[1.0, 2.0, np.nan], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
        dtype=np.float32,
    )
    mean_pair, std_pair = compute_local_mean_and_std(arr, window_px=3)
    mean_sep = compute_local_mean(arr, window_px=3)
    std_sep = compute_local_std(arr, window_px=3)
    assert mean_pair.dtype == np.float32
    assert std_pair.dtype == np.float32
    assert np.allclose(mean_pair, mean_sep, equal_nan=True)
    assert np.allclose(std_pair, std_sep, equal_nan=True)
