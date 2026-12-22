"""Tests críticos de partición anti-fuga por bloques espaciales y fechas reservadas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lemna.dataset.spatial_split import (
    build_split,
    extract_unique_block_coords,
    load_split,
    sample_pixels_per_class,
    save_split,
)


def test_build_split_has_zero_block_or_date_leakage(
    synthetic_pixels_df: pd.DataFrame,
    tmp_path: Path,
):
    split_df, spatial_split = build_split(
        synthetic_pixels_df,
        block_size_m=1000.0,
        holdout_test_dates=["2026-06-20"],
        random_seed=42,
    )

    # 1. Toda la fecha reservada va exclusivamente a test
    assert set(split_df.loc[split_df["date"] == "2026-06-20", "split"]) == {"test"}

    # 2. En las demás fechas, ningún block_id se repite entre train, val y test
    non_holdout = split_df[split_df["date"] != "2026-06-20"]
    train_blocks = set(non_holdout.loc[non_holdout["split"] == "train", "block_id"])
    val_blocks = set(non_holdout.loc[non_holdout["split"] == "val", "block_id"])
    test_blocks = set(non_holdout.loc[non_holdout["split"] == "test", "block_id"])
    assert train_blocks.isdisjoint(val_blocks)
    assert train_blocks.isdisjoint(test_blocks)
    assert val_blocks.isdisjoint(test_blocks)

    # 3. Persistencia y recarga de split.json con split_hash idéntico
    split_path = save_split(spatial_split, tmp_path / "split.json")
    reloaded = load_split(split_path)
    assert reloaded.split_hash == spatial_split.split_hash

    train_df, test_df = reloaded.apply(split_df)
    assert "2026-06-20" not in set(train_df["date"])
    assert "2026-06-20" in set(test_df["date"])


def test_extract_unique_block_coords_matches_full_build_split(
    synthetic_pixels_df: pd.DataFrame,
):
    duplicated_df = pd.concat([synthetic_pixels_df, synthetic_pixels_df], ignore_index=True)
    _, full_split = build_split(duplicated_df, block_size_m=1000.0, random_seed=42)
    coords_df = extract_unique_block_coords(duplicated_df, block_size_m=1000.0)
    assert len(coords_df) == len(synthetic_pixels_df)
    _, compact_split = build_split(coords_df, block_size_m=1000.0, random_seed=42)
    assert compact_split == full_split


def test_sample_pixels_per_class_caps_majority_classes(
    synthetic_pixels_df: pd.DataFrame,
):
    sampled_df = sample_pixels_per_class(synthetic_pixels_df, max_per_class=5, random_seed=42)
    counts = sampled_df["class_id"].value_counts()
    assert (counts <= 5).all()
    assert len(sampled_df) == 20


def test_assign_labels_computes_block_id_when_missing(
    synthetic_pixels_df: pd.DataFrame,
):
    _, compact_split = build_split(
        extract_unique_block_coords(synthetic_pixels_df, block_size_m=1000.0),
        block_size_m=1000.0,
        random_seed=42,
    )
    assigned_df = compact_split.assign_labels(synthetic_pixels_df)
    assert "block_id" in assigned_df.columns
    assert set(assigned_df["split"]).issubset({"train", "val", "test"})
