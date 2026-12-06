# Model Card — HealthTrack AI Symptom Classifier

## Intended Use

- **Purpose:** Educational and portfolio prototype to rank possible conditions from user-entered symptoms before a medical appointment.
- **Intended Users:** Patients exploring general symptom information (demonstration use only).
- **Out-of-Scope / Prohibited Use:** **This model is NOT a medical device and must NOT be used for real diagnosis, triage, or clinical decision-making.** Always consult a qualified healthcare professional.

## Training Data

- **Dataset:** [Disease Prediction Using Machine Learning](https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning) by `kaushil268` (see [DATA_SOURCES.md](DATA_SOURCES.md)).
- **License:** Pending verification on Kaggle dataset page (see `DATA_SOURCES.md`).
- **Cleaning:**
  - Raw rows: 4,920 → **304 unique rows** after removing 4,616 exact duplicates.
  - Dropped empty `Unnamed: 133` column.
  - Merged duplicate `fluid_overload` / `fluid_overload.1` columns with logical OR → **131 binary symptom features**.
  - Cleaned 41 disease labels (5–10 unique rows per disease; average 7.65 symptoms/row).
- **Partial-Symptom Augmentation:** Added 6 random-subset copies per training row keeping 2–8 active symptoms (total 2,128 rows on full-data refit; 1,596 rows on the 228-row train split) so the classifier handles short 2–5 symptom user queries.

## Evaluation (Leak-Free)

- Exact duplicates were removed **before** splitting; zero identical feature rows exist between train (228) and test (76) splits.
- **Full-symptom mode:** All symptoms in each test row.
- **Partial-symptom mode:** Randomly keep 2–5 symptoms per test row, averaged across 10 fixed-seed repeats.

### Model Comparison (Holdout Split & 5-Fold Stratified CV)

| Variant | Model | Holdout Full Acc | Holdout Partial Acc | Holdout Partial Top-3 | Holdout Partial Macro F1 | CV Partial Top-3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| No Augmentation | BernoulliNB | 1.0000 | 0.7145 | 0.7737 | 0.6767 | 0.7414 |
| No Augmentation | LogisticRegression | 1.0000 | 0.7447 | 0.8540 | 0.7122 | 0.8407 |
| No Augmentation | RandomForest | 1.0000 | 0.7776 | 0.9119 | 0.7589 | 0.8782 |
| With Augmentation | **BernoulliNB** | **1.0000** | **0.9184** | **0.9895** | **0.9204** | **0.9829** |
| With Augmentation | LogisticRegression | 1.0000 | 0.8908 | 0.9816 | 0.8937 | 0.9723 |
| With Augmentation | RandomForest | 1.0000 | 0.8658 | 0.9645 | 0.8710 | 0.9618 |

- **Selected Winner:** `BernoulliNB` (highest partial-symptom top-3 accuracy: **0.9895** holdout, **0.9829** 5-fold CV). Partial-symptom augmentation improved `BernoulliNB` partial top-3 accuracy by **+21.58 percentage points** (0.7737 → 0.9895).

### Probability Calibration (`CalibratedClassifierCV`, Sigmoid, cv=3)

| Stage | Full Acc | Full Brier | Partial Acc | Partial Top-3 | Partial Macro F1 | Partial Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated BernoulliNB | 1.0000 | 0.0031 | 0.9184 | 0.9895 | 0.9204 | 0.1181 |
| Calibrated BernoulliNB (sigmoid) | 1.0000 | 0.0146 | 0.9197 | 0.9868 | 0.9223 | 0.1298 |

## Known Limitations & Risks

1. **Synthetic/Easy Dataset:** When given all ~8 symptoms, every model achieves ~100% accuracy because class profiles are cleanly separated. Real-world symptoms are noisier and overlap heavily.
2. **Heavy Row Duplication:** 4,616 of 4,920 raw rows are exact repeats, leaving only 304 distinct rows (5–10 per condition).
3. **Closed 41-Class Vocabulary:** Only 41 conditions and 131 binary symptoms exist; conditions outside those 41 cannot be predicted.
4. **No Patient Context:** Does not consider age, biological sex, duration, severity, medical history, vitals, or medications.
5. **False Reassurance / Alarm Risk:** Confidence scores reflect statistical similarity to the 41 training classes, not clinical probability of disease. A red-flag rule layer flags urgent symptoms separately, but cannot catch every emergency.
