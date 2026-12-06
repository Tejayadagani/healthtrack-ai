"""Clean and prepare the Kaggle Training.csv dataset for modeling."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_TRAINING_PATH = BACKEND_DIR / "data" / "raw" / "Training.csv"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

SYMPTOM_TYPO_MAP: dict[str, str] = {
    "cold_hands_and_feets": "cold_hands_and_feet",
    "swollen_extremeties": "swollen_extremities",
    "scurring": "scarring",
    "toxic_look_(typhos)": "toxic_look_typhos",
}

DISEASE_CLEAN_MAP: dict[str, str] = {
    "(vertigo) Paroymsal  Positional Vertigo": "(Vertigo) Paroxysmal Positional Vertigo",
    "Dimorphic hemmorhoids(piles)": "Dimorphic hemorrhoids (piles)",
    "Osteoarthristis": "Osteoarthritis",
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "hepatitis A": "Hepatitis A",
}


def normalize_symptom_column(raw_name: str) -> str:
    """Convert raw symptom column header into clean snake_case."""
    name = raw_name.strip().lower()
    # Strip pandas duplicate suffix like '.1', '.2' before typo normalization.
    name = re.sub(r"\.\d+$", "", name)
    name = re.sub(r"\s*_\s*", "_", name)
    name = re.sub(r"\s+", "_", name)
    name = SYMPTOM_TYPO_MAP.get(name, name)
    name = re.sub(r"[()]", "", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def symptom_display_name(symptom_key: str) -> str:
    """Convert snake_case symptom key into a human-readable label."""
    words = symptom_key.replace("_", " ").strip()
    if not words:
        return symptom_key
    return words[0].upper() + words[1:]


def clean_disease_name(raw_name: str) -> str:
    """Trim whitespace and fix known typos in raw prognosis labels."""
    trimmed = re.sub(r"\s+", " ", raw_name.strip())
    # Re-apply map against raw stripped first (for double-space original key), then trimmed.
    if raw_name.strip() in DISEASE_CLEAN_MAP:
        return DISEASE_CLEAN_MAP[raw_name.strip()]
    return DISEASE_CLEAN_MAP.get(trimmed, trimmed)


def disease_key(display_name: str) -> str:
    """Create a canonical snake_case key for a cleaned disease display name."""
    key = display_name.lower()
    key = re.sub(r"[()]", "", key)
    key = re.sub(r"[^a-z0-9]+", "_", key)
    return key.strip("_")


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw Training.csv DataFrame and return cleaned DataFrame plus summary stats."""
    raw_rows = len(df)

    # 1. Drop trailing unnamed/empty columns.
    unnamed_cols = [col for col in df.columns if col.startswith("Unnamed") or col.strip() == ""]
    working = df.drop(columns=unnamed_cols).copy()

    if "prognosis" not in working.columns:
        raise ValueError("Expected 'prognosis' target column in dataset")

    # 2. Separate symptom columns and merge duplicates via logical OR.
    raw_symptom_cols = [col for col in working.columns if col != "prognosis"]
    merged_symptoms: dict[str, pd.Series[int]] = {}
    duplicate_cols_merged: list[str] = []

    for col in raw_symptom_cols:
        clean_col = normalize_symptom_column(col)
        col_series = pd.to_numeric(working[col], errors="raise").fillna(0).astype(int)
        if not set(col_series.unique()).issubset({0, 1}):
            raise ValueError(f"Column '{col}' contains non-binary values")
        if clean_col in merged_symptoms:
            merged_symptoms[clean_col] = (merged_symptoms[clean_col] | col_series).astype(int)
            duplicate_cols_merged.append(col)
        else:
            merged_symptoms[clean_col] = col_series

    cleaned_features = pd.DataFrame(merged_symptoms)
    cleaned_prognosis = working["prognosis"].astype(str).map(clean_disease_name)

    cleaned = pd.concat([cleaned_features, cleaned_prognosis.rename("prognosis")], axis=1)

    # 3. Report and remove exact duplicate rows.
    duplicate_rows_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    symptom_cols = list(cleaned_features.columns)
    avg_symptoms = float(cleaned[symptom_cols].sum(axis=1).mean())
    class_counts = {
        str(k): int(v) for k, v in cleaned["prognosis"].value_counts().sort_index().items()
    }

    stats: dict[str, Any] = {
        "raw_rows": raw_rows,
        "dropped_unnamed_columns": unnamed_cols,
        "merged_duplicate_columns": duplicate_cols_merged,
        "duplicate_rows_removed": duplicate_rows_removed,
        "remaining_rows": len(cleaned),
        "symptom_count": len(symptom_cols),
        "disease_count": len(class_counts),
        "avg_symptoms_per_row": round(avg_symptoms, 2),
        "class_balance": class_counts,
    }
    return cleaned, stats


def prepare_and_save(
    raw_path: Path = RAW_TRAINING_PATH,
    output_dir: Path = PROCESSED_DIR,
) -> dict[str, Any]:
    """Load raw Training.csv, clean it, print summary statistics, and write processed artifacts."""
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Raw training file not found at {raw_path}. Run scripts/download_data.py first."
        )

    raw_df = pd.read_csv(raw_path)
    cleaned_df, stats = clean_dataset(raw_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_csv_path = output_dir / "cleaned_training.csv"
    cleaned_df.to_csv(cleaned_csv_path, index=False)

    symptom_cols = [col for col in cleaned_df.columns if col != "prognosis"]
    symptoms_payload = [
        {"id": col, "display_name": symptom_display_name(col)} for col in symptom_cols
    ]
    (output_dir / "symptoms.json").write_text(
        json.dumps(symptoms_payload, indent=2) + "\n", encoding="utf-8"
    )

    unique_diseases = sorted(cleaned_df["prognosis"].unique().tolist())
    diseases_payload = [{"id": disease_key(name), "display_name": name} for name in unique_diseases]
    (output_dir / "diseases.json").write_text(
        json.dumps(diseases_payload, indent=2) + "\n", encoding="utf-8"
    )

    print("=== Dataset Cleaning Summary ===")
    print(f"Raw rows:                 {stats['raw_rows']}")
    print(f"Dropped unnamed columns:  {stats['dropped_unnamed_columns']}")
    print(f"Merged duplicate columns: {stats['merged_duplicate_columns']}")
    print(f"Duplicate rows removed:   {stats['duplicate_rows_removed']}")
    print(f"Remaining unique rows:    {stats['remaining_rows']}")
    print(f"Symptom vocabulary size:  {stats['symptom_count']}")
    print(f"Disease count:            {stats['disease_count']}")
    print(f"Avg symptoms per row:     {stats['avg_symptoms_per_row']}")
    print(
        f"Class balance (min/max):  "
        f"{min(stats['class_balance'].values())} / {max(stats['class_balance'].values())}"
    )
    print("\nClass counts:")
    for disease, count in stats["class_balance"].items():
        print(f"  {disease}: {count}")
    print(f"\nSaved processed files to {output_dir}")
    return stats


if __name__ == "__main__":
    prepare_and_save()
