# Model Card — HealthTrack AI Symptom Classifier

## Intended Use

- **Purpose:** Educational and portfolio prototype to rank possible conditions from user-entered symptoms before a medical appointment.
- **Intended Users:** Patients exploring general symptom information (demonstration use only).
- **Out-of-Scope / Prohibited Use:** **This model is NOT a medical device and must NOT be used for real diagnosis, triage, or clinical decision-making.** Confidence scores are statistical pattern-match scores on a small learning dataset, **not** clinically validated disease probabilities. Always consult a qualified healthcare professional.

## Training Data & Quality Findings

- **Source:** [Disease Prediction Using Machine Learning](https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning) by `kaushil268` (see [DATA_SOURCES.md](DATA_SOURCES.md)).
- **License Status:** Pending verification on the Kaggle dataset page (**unresolved submission blocker** in `DATA_SOURCES.md`).
- **Quality & Overlap Findings:**
  - `Training.csv`: `4,920` raw rows → `4,616` exact duplicates removed → **`304` unique symptom profiles** across `41` conditions (`5–10` unique profiles/condition, median `7`, mean `7.65` active symptoms/row).
  - `0` conflicting symptom vectors (no identical feature vector maps to multiple classes).
  - Dropped trailing all-`NaN` `Unnamed: 133`; merged duplicate `fluid_overload` (all 0s) + `fluid_overload.1` (114 ones) via logical OR → **`131` binary features**.
  - `Testing.csv`: `41` of `42` rows (`97.6%`) are exact matches to `Training.csv`, so `Testing.csv` is **not** an independent evaluation set and is excluded from model evaluation.

## Evaluation Methodology (Leak-Free)

- **Partitioning (`RANDOM_SEED = 42`):** Deduplicated `304` unique rows were stratified into **Development (`228` rows)** and **Held-out Test (`76` rows, `1–3` rows/class)**. `verify_no_leakage` asserts zero identical feature rows across train/val/test partitions.
- **Model Selection (Dev 4-Fold CV Only):** All candidates were compared strictly inside the `228`-row development set using 4-fold stratified CV (`min_class_count = 4`), selecting the winner by **CV partial-symptom macro F1**. Held-out test rows were never used for model selection, hyperparameter tuning, or calibration. *(Note: earlier project phases evaluated an earlier split of the same 304 rows, so the held-out partition is not claimed to be historically untouched across iterations.)*
- **Two Evaluation Modes:**
  1. **Full-symptom mode:** Complete symptom rows.
  2. **Partial-symptom mode:** Random `2–5` symptom subsamples (`5` repeats per CV fold; `10` repeats on held-out test) to reflect realistic patient queries.
- **Training Augmentation:** `6` random-subset copies (`2–8` active symptoms) per training row. Because rows within a condition are often 1-symptom-drop subsets of one canonical profile, random 2–8 subsampling of `x_dev` coincided with `8` held-out test vectors across `1,596` augmented rows (recorded in `metrics.json` without filtering on test data).

### Development 4-Fold CV Comparison (Mean ± SD, 228 Dev Rows)

| Augmentation | Model | Full Acc | Partial Acc | Partial Macro P | Partial Macro R | Partial Macro F1 (± SD) | Partial Top-3 | Partial Brier | Partial Log Loss | Mean Fit (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | BernoulliNB | 0.9912 | 0.6351 | 0.6299 | 0.7067 | 0.6268 ± 0.0240 | 0.7342 | 0.4995 | 2.5909 | 0.0013 |
| None | LogisticRegression | 1.0000 | 0.7070 | 0.6872 | 0.7640 | 0.6885 ± 0.0159 | 0.8184 | 0.6509 | 1.8959 | 0.0107 |
| None | RandomForest | 1.0000 | 0.7307 | 0.7191 | 0.7775 | 0.7126 ± 0.0335 | 0.8702 | 0.5460 | 1.5772 | 0.1776 |
| **2–8 Aug** | **BernoulliNB** | **1.0000** | **0.8860** | **0.8974** | **0.9054** | **0.8876 ± 0.0225** | **0.9781** | **0.1571** | **0.3233** | **0.0083** |
| 2–8 Aug | LogisticRegression | 1.0000 | 0.8544 | 0.8741 | 0.8805 | 0.8606 ± 0.0179 | 0.9570 | 0.2795 | 0.7052 | 0.0200 |
| 2–8 Aug | RandomForest | 1.0000 | 0.8167 | 0.8261 | 0.8445 | 0.8165 ± 0.0292 | 0.9439 | 0.3183 | 0.7890 | 0.2413 |

- **Selection Rationale:** `BernoulliNB` (with 2–8 symptom augmentation) achieved the highest dev CV partial macro F1 (**0.8876**), highest top-3 accuracy (**0.9781**), lowest Brier score (**0.1571**), and lowest log loss (**0.3233**). Naive Bayes models conditional log-likelihood ratios cleanly on sparse 131-bit binary symptom vectors once partial-symptom augmentation prevents absent symptoms from over-penalizing short inputs.

### Calibration Analysis (`StratifiedGroupKFold(n_splits=3)` on Dev CV)

Augmented copies of the same source profile share a group ID so no profile leaks between base-fitting and Platt sigmoid calibration folds:

| Stage (Dev CV Partial) | Acc | Macro P | Macro R | Macro F1 | Top-3 | Brier | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated BernoulliNB | 0.8860 | 0.8974 | 0.9054 | 0.8876 | 0.9781 | **0.1571** | **0.3233** |
| Sigmoid Calibrated BernoulliNB | **0.8912** | **0.9033** | **0.9110** | **0.8937** | 0.9702 | 0.1847 | 0.5481 |

Calibration slightly improved point-classification accuracy/macro F1 (`+0.0052` / `+0.0061`) while slightly degrading Brier (`+0.0276`) and log loss (`+0.2248`) because fitting 41 one-vs-rest Platt curves on small per-class counts softens already sharp BernoulliNB posteriors. Both results are reported transparently.

### Final Held-Out Test Evaluation (76 Unique Rows, Frozen Model)

| Mode | Accuracy | Macro P | Macro R | Macro F1 | Top-3 Acc | Brier Score | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-Symptom (76 rows) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0166 | 0.1326 |
| Partial-Symptom (2–5, 10 repeats) | 0.9211 | 0.9396 | 0.9309 | 0.9240 | 0.9908 | 0.1287 | 0.3867 |

- **Per-Class Support Limitation:** `8` conditions have only `5` unique rows total (`1` unique row in the `76`-row held-out set, `10` partial trials across 10 repeats). Lowest partial-mode F1 occurred among overlapping hepatobiliary/respiratory classes (`Chronic cholestasis`: `0.6222`, `Hepatitis D`: `0.7213`, `Hepatitis A`: `0.7879`).
- **Evaluation Charts:** Generated by `scripts/train.py` in [`backend/reports/`](backend/reports/): `model_comparison.svg`, `calibration_reliability.svg`, `per_class_summary.svg`, and `confusion_matrix.svg`.

## Explainability & Reproducibility

- **Explainability:** `extract_feature_weights` computes centered class-conditional log-probabilities (`feature_log_prob_ - mean(feature_log_prob_, axis=0)`) from the augmented `BernoulliNB` base distribution. `explainer.py` surfaces entered positive symptoms with positive lift (`weight > 0`), strictly excluding negated or unrecognised terms and making no causal claims.
- **Reproducibility:** Run `make train` (fixed `RANDOM_SEED = 42`; `Python 3.14.3`, `scikit-learn 1.9.1`, `pandas 2.3.3`, `numpy 2.5.5`, `joblib 1.6.0`). Current deployment artifact fingerprint: `BernoulliNB:a5c8d4fe706939af` (`43.0 KB`).

## Known Limitations & Risks

1. **Easy / Artificial Separation:** Full-symptom rows achieve `100%` accuracy because class profiles are cleanly separated; this does **not** reflect real-world clinical accuracy.
2. **Severe Row Duplication:** `4,616` of `4,920` raw rows are exact duplicates, leaving only `304` distinct rows (`5–10` per condition).
3. **Closed 41-Class Vocabulary:** Conditions outside the 41 classes or symptoms outside the 131 binary features cannot be predicted.
4. **No Patient Context:** Ignores age, biological sex, duration, severity, vitals, medications, and comorbidities.
5. **Emergency Safety:** Deterministic red-flag rules (`red_flags.py`) operate independently of ML confidence, but the absence of an urgent banner cannot rule out a medical emergency.
