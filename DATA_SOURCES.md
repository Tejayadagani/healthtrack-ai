# Data Sources & Licensing

## Primary Dataset

- **Name:** Disease Prediction Using Machine Learning
- **Author:** `kaushil268`
- **Source URL:** https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning
- **License (Kaggle Designation):** **Open Database License (`ODbL-1.0`) / Database Contents License (`DbCL-1.0`)** — designated on Kaggle as *Database: Open Database, Contents: Database Contents* ([ODbL v1.0 terms](https://opendatacommons.org/licenses/odbl/)).
  - *Verification note:* Direct unauthenticated HTTP calls to Kaggle's dataset JSON endpoint returned `HTTP 404`; this license designation was verified via search indexing of the public Kaggle dataset page. Maintainers should confirm the Kaggle dataset page directly before any commercial use or public redistribution.
- **Download Date:** 2026-12-06
- **Local Raw Files:** `Training.csv` and `Testing.csv` in `backend/data/raw/` (`.gitignore`d, never committed to Git history).

## Redistribution, Attribution & Model Artifact Terms

- **Raw & Derivative Dataset Exclusion:** Raw CSV files (`backend/data/raw/*.csv`) and the cleaned training matrix (`backend/data/processed/cleaned_training.csv`) are excluded via `.gitignore` and absent from Git history. Reproducible local acquisition is provided via `backend/scripts/download_data.py` and `backend/scripts/prepare_data.py`.
- **Trained Model & Reports (`Produced Works`):** Under ODbL v1.0, learned `BernoulliNB` parameters ([`backend/models/model.joblib`](backend/models/model.joblib)), evaluation metrics ([`backend/models/metrics.json`](backend/models/metrics.json)), and SVG reports (`backend/reports/*.svg`) created by training on the dataset without functioning as a substitute database are *Produced Works* exempt from ODbL Share-Alike obligations, provided proper attribution is given to `kaushil268` and the ODbL dataset source.
- **Attribution Notice:** Contains information derived from *Disease Prediction Using Machine Learning* by `kaushil268` on Kaggle, made available under the Open Database License (ODbL v1.0).
- **Upstream Provenance Caveat:** The Kaggle listing does not document the original upstream clinical or textbook origin of the underlying CSV rows. Upstream provenance beyond `kaushil268` on Kaggle remains unverified.

## Educational & Clinical Scope Disclaimer

> **Learning dataset only — not clinical data.**
> This dataset is a small publicly uploaded educational symptom-disease matrix (`4,920` raw rows collapsing to `304` unique source records across `41` conditions) intended strictly for machine learning coursework and prototype demonstration. Original generation vs. textbook curation provenance is not documented on Kaggle, and it does **not** represent validated real-patient clinical records, disease prevalence, demographics, or medical diagnostic criteria.

## Known Issues Found During Cleaning

1. Trailing empty column (`Unnamed: 133`) containing only `NaN` values.
2. Duplicate symptom feature (`fluid_overload` with all zeros and `fluid_overload.1` with 114 positive rows), merged via logical OR.
3. Spacing and spelling inconsistencies in column headers (`spotting_ urination`, `foul_smell_of urine`, `dischromic _patches`, `cold_hands_and_feets`, `swollen_extremeties`, `scurring`, `toxic_look_(typhos)`).
4. Whitespace and spelling inconsistencies in target labels (`Diabetes `, `Hypertension `, `(vertigo) Paroymsal  Positional Vertigo`, `Dimorphic hemmorhoids(piles)`, `Osteoarthristis`, `Peptic ulcer diseae`, `hepatitis A`).
5. Massive exact row duplication: `4,616` of `4,920` raw rows are exact duplicates, leaving `304` unique profiles (`5–10` per condition).
6. Independent test overlap: `41` of `42` rows (`97.6%`) in `Testing.csv` match `Training.csv` verbatim, so `Testing.csv` cannot serve as an independent evaluation set.
