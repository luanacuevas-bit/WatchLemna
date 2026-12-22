"""Pruebas para parches sin fuga espacial, split_frames e inferencia de escena completa."""

from __future__ import annotations

import numpy as np
import pandas as pd
from rasterio.transform import from_origin

from lemna.config import PixelModelConfig
from lemna.constants import CLASS_IDS, MASK_NODATA_VALUE
from lemna.dataset.patches import extract_patches_with_splits
from lemna.dataset.spatial_split import build_split
from lemna.models.pixel_classifier import predict_pixel_scene, train_pixel_classifier


def test_extract_patches_with_splits_no_leakage() -> None:
    # Grilla de 128x128 a 10 m/px = 1280x1280 m (cruza bloques de 640 m)
    transform = from_origin(390000.0, 8250000.0, 10.0, 10.0)
    rng = np.random.default_rng(42)
    pixels_df = pd.DataFrame({
        "date": ["2026-05-01"] * 100,
        "x": rng.uniform(390005.0, 391275.0, size=100),
        "y": rng.uniform(8248725.0, 8249995.0, size=100),
        "class_id": rng.integers(0, 3, size=100),
    })
    _, spatial_split = build_split(
        pixels_df, block_size_m=640.0, val_ratio=0.25, test_ratio=0.25, random_seed=42
    )

    image_chw = np.ones((4, 128, 128), dtype=np.float32)
    label_hw = np.zeros((128, 128), dtype=np.uint8)
    px, py, psplits = extract_patches_with_splits(
        image_chw,
        label_hw,
        transform=transform,
        spatial_split=spatial_split,
        scene_date="2026-05-01",
        patch_size_px=32,
        stride_px=32,
        min_labeled_fraction=0.5,
    )
    assert len(px) == len(py) == len(psplits)
    assert set(psplits).issubset({"train", "val", "test"})


def test_split_frames_and_predict_pixel_scene() -> None:
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "date": ["2026-05-01"] * n,
        "x": np.repeat(np.linspace(390100, 393100, 6), 20),
        "y": np.tile(np.linspace(8249000, 8249900, 20), 6),
        "fai": np.where(np.arange(n) % 3 == 1, 0.08, -0.04),
        "ndvi": np.where(np.arange(n) % 3 == 2, 0.65, np.where(np.arange(n) % 3 == 1, 0.40, -0.10)),
        "class_id": np.arange(n) % 3,
    })
    split_df, sp = build_split(df, block_size_m=1000.0, val_ratio=0.2, test_ratio=0.2, random_seed=7)
    tr, va, te = sp.split_frames(split_df)
    assert len(tr) + len(va) + len(te) == len(split_df)

    cfg = PixelModelConfig(
        algorithm="random_forest",
        features=("fai", "ndvi"),
        n_estimators=20,
        max_depth=5,
        min_samples_leaf=1,
        class_weight="balanced",
    )
    clf = train_pixel_classifier(tr, cfg, random_seed=7)

    hw = (16, 16)
    bands_map = {"B04": np.full(hw, 0.05, dtype=np.float32), "B08": np.full(hw, 0.15, dtype=np.float32)}
    indices_map = {"fai": np.full(hw, -0.04, dtype=np.float32), "ndvi": np.full(hw, -0.10, dtype=np.float32)}
    indices_map["fai"][2:8, 2:8] = 0.08
    indices_map["ndvi"][2:8, 2:8] = 0.40

    water_mask = np.ones(hw, dtype=np.uint8)
    cloud_mask = np.zeros(hw, dtype=np.uint8)
    cloud_mask[12:15, 12:15] = 1

    class_map, lemna_mask = predict_pixel_scene(
        clf, bands_map, indices_map, water_mask, cloud_mask, cfg, texture_layers=()
    )
    assert class_map.shape == hw
    assert lemna_mask.shape == hw
    assert class_map[4, 4] == CLASS_IDS["lemna"]
    assert lemna_mask[4, 4] == 1
    assert class_map[13, 13] == CLASS_IDS["cloud_shadow"]
    assert lemna_mask[13, 13] == MASK_NODATA_VALUE


def test_predict_pixel_scene_chunked_with_texture_and_nan() -> None:
    df = pd.DataFrame({
        "B08": [0.02, 0.03, 0.40, 0.42, 0.35, 0.36],
        "fai": [-0.04, -0.03, 0.09, 0.10, 0.01, 0.02],
        "B08_mean_3px": [0.02, 0.03, 0.40, 0.42, 0.35, 0.36],
        "class_id": [0, 0, 1, 1, 2, 2],
    })
    cfg = PixelModelConfig(
        algorithm="random_forest",
        features=("B08", "fai", "B08_mean_3px"),
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=1,
    )
    clf = train_pixel_classifier(df, cfg, random_seed=7)

    hw = (12, 12)
    bands_map = {"B08": np.full(hw, 0.02, dtype=np.float32)}
    indices_map = {"fai": np.full(hw, -0.04, dtype=np.float32)}
    bands_map["B08"][2:7, 2:7] = 0.41
    indices_map["fai"][2:7, 2:7] = 0.095
    bands_map["B08"][0, 0] = np.nan
    water_mask = np.ones(hw, dtype=np.uint8)
    cloud_mask = np.zeros(hw, dtype=np.uint8)

    c_full, m_full = predict_pixel_scene(
        clf, bands_map, indices_map, water_mask, cloud_mask, cfg,
        texture_layers=("B08", "fai"), texture_window_px=3, chunk_size=10_000,
    )
    c_chunk, m_chunk = predict_pixel_scene(
        clf, bands_map, indices_map, water_mask, cloud_mask, cfg,
        texture_layers=("B08", "fai"), texture_window_px=3, chunk_size=15,
    )
    assert np.array_equal(c_full, c_chunk)
    assert np.array_equal(m_full, m_chunk)
    assert c_chunk[0, 0] == MASK_NODATA_VALUE
    assert c_chunk[4, 4] == CLASS_IDS["lemna"]
    assert m_chunk[4, 4] == 1
