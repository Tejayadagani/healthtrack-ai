"""Tests for Kaggle dataset cleaning and preparation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.prepare_data import clean_dataset, prepare_and_save

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "sample_training.csv"


def test_clean_dataset_merges_duplicates_and_cleans_names() -> None:
    raw_df = pd.read_csv(FIXTURE_CSV)
    cleaned, stats = clean_dataset(raw_df)

    # Unnamed trailing column dropped.
    assert "Unnamed: 133" not in cleaned.columns
    assert "Unnamed: 133" in stats["dropped_unnamed_columns"]

    # Duplicate fluid_overload columns merged via logical OR.
    assert "fluid_overload" in cleaned.columns
    assert "fluid_overload.1" not in cleaned.columns
    assert stats["merged_duplicate_columns"] == ["fluid_overload.1"]

    # Typos and spacing fixed in symptom column names.
    assert "spotting_urination" in cleaned.columns
    assert "cold_hands_and_feet" in cleaned.columns

    # Exact duplicate Fungal infection row removed (5 -> 4 unique rows).
    assert stats["duplicate_rows_removed"] == 1
    assert stats["remaining_rows"] == 4
    assert len(cleaned) == 4

    # Disease names trimmed and typos fixed.
    diseases = set(cleaned["prognosis"].tolist())
    assert "Diabetes" in diseases
    assert "Peptic ulcer disease" in diseases

    # No NaN values and all feature values are strictly 0 or 1.
    assert not cleaned.isna().any().any()
    feature_cols = [col for col in cleaned.columns if col != "prognosis"]
    unique_vals = set(cleaned[feature_cols].to_numpy().ravel().tolist())
    assert unique_vals.issubset({0, 1})


def test_prepare_and_save_writes_processed_artifacts(tmp_path: Path) -> None:
    stats = prepare_and_save(raw_path=FIXTURE_CSV, output_dir=tmp_path)

    assert stats["remaining_rows"] == 4
    assert (tmp_path / "cleaned_training.csv").is_file()
    symptoms = json.loads((tmp_path / "symptoms.json").read_text(encoding="utf-8"))
    diseases = json.loads((tmp_path / "diseases.json").read_text(encoding="utf-8"))

    assert any(item["id"] == "cold_hands_and_feet" for item in symptoms)
    assert any(item["display_name"] == "Peptic ulcer disease" for item in diseases)
