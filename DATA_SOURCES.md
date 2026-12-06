# Data Sources

## Primary Dataset

- **Name:** Disease Prediction Using Machine Learning
- **Author:** kaushil268
- **URL:** https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning
- **License:** <!-- TODO: Verify and fill in exact license from the Kaggle dataset page -->
- **Download Date:** 2026-12-06
- **Files Used:** `Training.csv` (and `Testing.csv` downloaded into `backend/data/raw/`, gitignored)

## Important Disclaimer

> **Learning dataset only — not clinical data.**
> This dataset is a small publicly uploaded educational Kaggle symptom-disease matrix (4,920 raw rows collapsing to 304 unique source records across 41 conditions) intended strictly for machine learning coursework and demonstration. Original data curation/generation provenance and license terms are not documented in the local dataset files; synthetic generation vs textbook curation must not be assumed without upstream verification, and it does **not** represent validated real-patient clinical records, disease prevalence, demographics, or medical diagnostic criteria.

## Known Issues Found During Cleaning

1. Trailing empty column (`Unnamed: 133`) containing only `NaN` values.
2. Duplicate symptom feature (`fluid_overload` with all zeros and `fluid_overload.1` with 114 positive rows), merged via logical OR.
3. Spacing and spelling inconsistencies in column headers (`spotting_ urination`, `foul_smell_of urine`, `dischromic _patches`, `cold_hands_and_feets`, `swollen_extremeties`, `scurring`, `toxic_look_(typhos)`).
4. Whitespace and spelling inconsistencies in target labels (`Diabetes `, `Hypertension `, `(vertigo) Paroymsal  Positional Vertigo`, `Dimorphic hemmorhoids(piles)`, `Osteoarthristis`, `Peptic ulcer diseae`, `hepatitis A`).
5. Massive exact row duplication: 4,616 of 4,920 raw rows are exact duplicates, leaving 304 unique profiles (5–10 per condition).
6. Independent test overlap: 41 of 42 rows (97.6%) in `Testing.csv` match `Training.csv` verbatim, so `Testing.csv` cannot serve as an independent evaluation set.
