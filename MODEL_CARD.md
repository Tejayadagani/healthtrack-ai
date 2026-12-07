# Model Card — HealthTrack AI Symptom Classifier

## Intended Use

- **Purpose:** Educational and portfolio prototype to rank possible conditions from user-entered symptoms before a medical appointment.
- **Intended Users:** Patients exploring general symptom information (demonstration use only).
- **Out-of-Scope / Prohibited Use:** **This model is NOT a medical device and must NOT be used for real diagnosis, triage, or clinical decision-making.** The evaluation does **not** establish clinical validity: high full-symptom accuracy reflects limited dataset diversity and strong pattern separation in this learning matrix, not real-world medical diagnostic performance. Always consult a qualified healthcare professional.

## Training Data & Quality Findings

- **Source:** [Disease Prediction Using Machine Learning](https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning) by `kaushil268` (see [DATA_SOURCES.md](DATA_SOURCES.md)).
- **Provenance & License Status:** Kaggle designates the dataset as **Open Database License (`ODbL-1.0`) / Database Contents License (`DbCL-1.0`)** (*Database: Open Database, Contents: Database Contents*). Raw CSVs and `cleaned_training.csv` are kept out of Git; the trained model artifact (`model.joblib`) and evaluation outputs are distributed as ODbL *Produced Works* with attribution to `kaushil268`. However, the original upstream clinical/textbook provenance prior to the Kaggle upload is undocumented (we do not assert synthetic vs. textbook origin without upstream evidence).
- **Quality & Overlap Findings:**
  - `Training.csv`: `4,920` raw rows → `4,616` exact duplicates removed → **only `304` unique source records** across `41` conditions (`5–10` unique profiles/condition, median `7`, mean `7.65` active symptoms/row).
  - `0` conflicting symptom vectors (no identical feature vector maps to multiple classes).
  - Dropped trailing all-`NaN` `Unnamed: 133`; merged duplicate `fluid_overload` (all 0s) + `fluid_overload.1` (114 ones) via logical OR → **`131` binary features**.
  - `Testing.csv`: `41` of `42` rows (`97.6%`) are exact matches to `Training.csv`, so `Testing.csv` is **not** an independent evaluation set and is excluded from model evaluation.

## Evaluation Methodology & Transparency

- **Partitioning (`RANDOM_SEED = 42`):** Deduplicated `304` unique source records were stratified into **Development (`228` unique source records)** and **Held-out Evaluation (`76` unique source records, `1–3` rows/class)**. Because earlier project iterations evaluated splits of the same 304-record dataset, the 76-record split should be understood as a **previously inspected evaluation partition** rather than a freshly acquired untouched external test set.
- **Model Selection (Dev 4-Fold CV Only):** All candidates were compared strictly inside the `228`-record development set using 4-fold stratified CV (`min_class_count = 4`), selecting the winner by **CV partial-symptom macro F1**. Held-out rows were never used for model selection or calibration choices.
- **Two Evaluation Modes:**
  1. **Full-symptom mode:** Complete symptom rows (`76` records in held-out evaluation).
  2. **Partial-symptom mode:** Random `2–5` symptom subsamples (`5` repeats per CV fold = `1,140` trials; `10` repeats on the `76` held-out records = **`760` repeated transformations of those 76 records, NOT 760 independent patients**).

### Source-Record Isolation vs Feature-Vector Overlap After Augmentation

We explicitly distinguish **source-record isolation** (`source_record_isolation_verified: true`, zero raw source records shared across dev/test or CV train/val folds, and `calibration_source_group_isolation_verified: true` via `StratifiedGroupKFold(n_splits=3)`) from **exact feature-vector isolation after augmentation** (`exact_feature_vector_isolation_after_augmentation: false`):

Because source profiles within the same condition frequently differ by only one symptom, taking `6` random `2–8` symptom subsets per training row naturally reproduces sub-profiles shared by other distinct source rows:

| Partition Pair | Matched Vectors / Total | Overlap % | Notes |
| --- | ---: | ---: | --- |
| Dev CV augmented fit vs validation (full) | 18 / 228 | 7.89% | Across 4 CV folds |
| Dev CV augmented fit vs validation (partial) | 216 / 1,140 | 18.95% | Across 4 CV folds × 5 repeats |
| Calibration internal fit vs validation (`StratifiedGroupKFold`) | 563 / 4,788 | 11.76% | Source groups 100% disjoint across 3 group folds |
| Augmented dev (`1,596`) vs held-out full (`76`) | 8 / 76 | 10.53% | Distinct source rows sharing sparse subset patterns |
| Augmented dev (`1,596`) vs held-out partial (`760`) | 198 / 760 | 26.05% | `138 / 604` unique partial vectors |

**Limitation & Unseen-Vector Sensitivity Analysis:** Complete exact feature-vector isolation after 2–8 symptom augmentation is impractical given only 304 unique source records without distorting the natural symptom distribution or filtering against validation/test vectors. Post-prediction sensitivity analysis (performed without inspecting labels or modifying training) confirms performance is **higher on unseen feature vectors than on colliding vectors** (because colliding vectors are sparser, more ambiguous 2-symptom patterns):

- **Dev CV Partial (`BernoulliNB`):** Unseen (`924` trials, `81.05%`) → `Acc 0.9004`, `Top-3 0.9859`, `Brier 0.1442`, `Log Loss 0.2908`; Seen (`216` trials, `18.95%`) → `Acc 0.8241`, `Top-3 0.9444`.
- **Held-out Partial (`BernoulliNB`):** Unseen (`562` trials, `73.95%`) → `Acc 0.9342`, `Top-3 0.9929`, `Brier 0.0966`, `Log Loss 0.1952`; Seen (`198` trials, `26.05%`) → `Acc 0.8737`, `Top-3 0.9798`.

### Development 4-Fold CV Comparison (Mean ± SD, 228 Dev Records)

| Augmentation | Model | Full Acc | Partial Acc | Partial Macro P | Partial Macro R | Partial Macro F1 (± SD) | Partial Top-3 | Partial Brier | Partial Log Loss | Mean Fit (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | BernoulliNB | 0.9912 | 0.6351 | 0.6299 | 0.7067 | 0.6268 ± 0.0240 | 0.7342 | 0.4995 | 2.5909 | 0.0013 |
| None | LogisticRegression | 1.0000 | 0.7070 | 0.6872 | 0.7640 | 0.6885 ± 0.0159 | 0.8184 | 0.6509 | 1.8959 | 0.0107 |
| None | RandomForest | 1.0000 | 0.7307 | 0.7191 | 0.7775 | 0.7126 ± 0.0335 | 0.8702 | 0.5460 | 1.5772 | 0.1776 |
| **2–8 Aug** | **BernoulliNB** | **1.0000** | **0.8860** | **0.8974** | **0.9054** | **0.8876 ± 0.0225** | **0.9781** | **0.1571** | **0.3233** | **0.0083** |
| 2–8 Aug | LogisticRegression | 1.0000 | 0.8544 | 0.8741 | 0.8805 | 0.8606 ± 0.0179 | 0.9570 | 0.2795 | 0.7052 | 0.0200 |
| 2–8 Aug | RandomForest | 1.0000 | 0.8167 | 0.8261 | 0.8445 | 0.8165 ± 0.0292 | 0.9439 | 0.3183 | 0.7890 | 0.2413 |

- **Selection Rationale:** `BernoulliNB` (with 2–8 symptom augmentation) achieved the highest dev CV partial macro F1 (**0.8876**), highest top-3 accuracy (**0.9781**), lowest Brier score (**0.1571**), and lowest log loss (**0.3233**).

### Calibration Decision (`StratifiedGroupKFold(n_splits=3)` on Identical Dev Folds & Inputs)

Both uncalibrated `BernoulliNB` and sigmoid-calibrated `BernoulliNB` were evaluated on the exact same 4 development folds, augmented training sets, and pre-generated partial validation batches (`identical_folds_and_inputs_verified: true`):

| Stage (Dev CV Partial) | Acc | Macro P | Macro R | Macro F1 | Top-3 | Brier | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Uncalibrated `BernoulliNB` (Selected)** | 0.8860 | 0.8974 | 0.9054 | 0.8876 | **0.9781** | **0.1571** | **0.3233** |
| Sigmoid Calibrated `BernoulliNB` | **0.8912** | **0.9033** | **0.9110** | **0.8937** | 0.9702 | 0.1847 | 0.5481 |

- **Decision Rule & Final Outcome (`calibration_method: "none"`):** Because the UI displays both top-3+ condition rankings and confidence percentages, calibration is adopted strictly on dev CV only if it improves probability quality (`log_loss` and `brier_score`) without materially degrading `top3_accuracy` (`>= uncal - 0.002`). On dev CV, sigmoid calibration **worsened** `log_loss` (`0.3233 -> 0.5481`), **worsened** `brier_score` (`0.1571 -> 0.1847`), and **worsened** `top3_accuracy` (`0.9781 -> 0.9702`) for only a `0.0061` F1 difference (within the `±0.0225` fold SD) because fitting 41 one-vs-rest Platt curves on 1–3 source groups per fold over-softens probabilities. **Uncalibrated `BernoulliNB` is therefore retained** for the deployed artifact, keeping predicted probabilities aligned with the exact `BernoulliNB` feature weights used for explanations.

### Held-Out Evaluation Results (76 Unique Source Records, Uncalibrated `BernoulliNB`)

| Mode | Accuracy | Macro P | Macro R | Macro F1 | Top-3 Acc | Brier Score | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-Symptom (76 source records) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0031 | 0.0083 |
| Partial-Symptom (2–5, 760 repeated trials) | 0.9184 | 0.9354 | 0.9289 | 0.9204 | 0.9895 | 0.1181 | 0.2407 |

- **Per-Class Support Limitation:** `8` conditions have only `5` unique source records total (`1` source record in the `76`-record held-out split, `10` repeated partial trials). Lowest partial-mode F1 occurred among overlapping hepatobiliary/respiratory classes (`Chronic cholestasis`: `0.5366`, `Hepatitis D`: `0.7119`, `Hepatitis C`: `0.7843`, `Hepatitis A`: `0.7879`, `Tuberculosis`: `0.8235`).
- **Evaluation Charts:** Generated by `scripts/train.py` in [`backend/reports/`](backend/reports/): `model_comparison.svg`, `calibration_reliability.svg`, `per_class_summary.svg`, and `confusion_matrix.svg`.

## Explainability & Reproducibility

- **Explainability:** `extract_feature_weights` computes centered class-conditional log-probabilities (`feature_log_prob_ - mean(feature_log_prob_, axis=0)`) directly from the deployed `BernoulliNB` estimator. `explainer.py` surfaces entered positive symptoms with positive lift (`weight > 0`), strictly excluding negated or unrecognised terms and making no causal claims.
- **Reproducibility:** Run `make train` (fixed `RANDOM_SEED = 42`; `Python 3.14.3`, `scikit-learn 1.9.1`, `pandas 2.3.3`, `numpy 2.5.5`, `joblib 1.6.0`). Current deployment artifact fingerprint: `BernoulliNB:aaeb0ae26ccd3b3e` (`16.8 KB`).

## Known Limitations & Risks

1. **Limited Dataset Diversity:** Full-symptom `100%` accuracy reflects strong separation across only `304` unique symptom profiles, **not** clinical validity or generalization to real patients.
2. **Severe Row Duplication:** `4,616` of `4,920` raw rows are exact duplicates, leaving only `304` distinct source records (`5–10` per condition).
3. **Closed 41-Class Vocabulary:** Conditions outside the 41 classes or symptoms outside the 131 binary features cannot be predicted.
4. **No Patient Context:** Ignores age, biological sex, duration, severity, vitals, medications, and comorbidities.
5. **Emergency Safety:** Deterministic red-flag rules (`red_flags.py`) operate independently of ML confidence, but the absence of an urgent banner cannot rule out a medical emergency.
