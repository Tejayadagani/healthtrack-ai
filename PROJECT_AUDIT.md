# HealthTrack AI — Technical Audit & Submission Readiness Report

**Audit Date:** 2026-12-07  
**Repository:** https://github.com/Tejayadagani/healthtrack-ai (`main`, verified against commit `25088b8`)  
**Verdict:** **READY FOR FINAL REVIEW & SUBMISSION** *(pending owner AI-usage confirmation & demo video)*

---

## 1. Executive Summary

HealthTrack AI is a full-stack educational patient symptom checker built with **FastAPI**, **scikit-learn (`BernoulliNB`)**, **SQLite / SQLAlchemy 2.0**, and **React 18 + TypeScript + Tailwind CSS**. All core requirements, security remediations, medical negation safeguards, API validation rules, ML evaluation completeness checks, frontend accessibility upgrades, documentation updates, and screenshots have been completed and verified across **`117` automated tests** (`91` backend pytest at `95%` coverage, `19` Vitest component/client tests, and `7` Playwright E2E specs).

All high- and medium-severity findings identified in the initial `23d05dd` audit snapshot were resolved across commits `e7d3434` through `25088b8`:

- **Security & Prediction Integrity (`e7d3434`):** Replaced unauthenticated `/api/results` access with HMAC-SHA256 signed anonymous session cookies (`HttpOnly`, `SameSite=Lax`, environment-aware `Secure`), CSRF Origin/Referer/`Sec-Fetch-Site` middleware on mutating `/api/*` endpoints, server-side recomputation on save (rejecting forged scores), and `409` `model_version_mismatch` enforcement.
- **Negation & Red-Flag Safety (`8832875`):** Implemented deterministic negation and ambiguity clause parsing prior to fuzzy matching so negated inputs (`"no chest pain"`, `"no high fever"`) are excluded from model inference and emergency red-flag rules (`red_flags.py`).
- **API Validation & Config (`201c1e3`):** Restricted `EMPTY_SYMPTOMS_MESSAGE` to genuinely empty/missing inputs so malformed JSON and invalid types return explicit `422` validation errors, wired configurable `RATE_LIMIT_PREDICT`, and enabled root `.env` loading.
- **ML Evaluation Completeness (`e8484a8`, `a5e7fc6`):** Moved model comparison (`4`-fold dev CV on `228` source records) and `StratifiedGroupKFold(n_splits=3)` calibration evaluation inside the development split, added macro precision/recall/log-loss and pure-Python SVG charts, documented exact feature-vector overlap vs. source-record isolation and unseen-vector sensitivity, and retained uncalibrated `BernoulliNB` (`BernoulliNB:aaeb0ae26ccd3b3e`) strictly on dev CV probability quality and top-3 accuracy.
- **Frontend Accessibility & Persistence (`ca9d016`, `25088b8`):** Upgraded `SymptomForm.tsx` to WAI-ARIA 1.2 combobox/listbox keyboard navigation, backed saved-state indicators with `GET /api/results` via TanStack Query (fixing `isSaved` resets across page reload), added `409` `"Refresh predictions"` recovery, fixed Recharts `<Bar>` SVG fill rendering (`fill="currentColor"`), and expanded Vitest & Playwright suites.
- **Documentation & Repository Hygiene (`25088b8`):** Verified Kaggle dataset license designation (`ODbL-1.0` / `DbCL-1.0`) in `DATA_SOURCES.md`, removed stale CI badge and TODOs, updated `README.md` with Mermaid architecture, API examples, and 6 live browser screenshots (`docs/screenshots/`), and pushed `main` to GitHub.

---

## 2. Requirement Traceability Matrix

| # | Requirement | Status | Implementation Highlights | Verification Evidence |
| --- | --- | --- | --- | --- |
| 1 | Valid symptom input accepted | **PASS** | `SymptomForm.tsx`, `normalizer.py`, `routes_predict.py` | `SymptomForm.test.tsx`, `test_api.py`, `app.spec.ts` |
| 2 | Exact empty-input error (`"Please enter at least one symptom"`) | **PASS** | `validation.ts`, `exceptions.py`, `main.py` | `test_normalizer.py`, `test_api.py`, `SymptomForm.test.tsx`, `app.spec.ts` |
| 3 | Whitespace-only & separator-only rejected | **PASS** | `parseSymptomTokens`, `_split_raw_input` | `test_normalizer.py`, `test_api.py`, `SymptomForm.test.tsx` |
| 4 | ML model trained on dataset | **PASS** | `prepare_data.py`, `train.py` (`4,920` raw → `304` unique, `131` features, `41` classes) | `test_data_prep.py`, `test_model.py`, `make train` |
| 5 | Predictions from trained model (not hardcoded) | **PASS** | `SymptomPredictor.predict` via `model.joblib` (`BernoulliNB:aaeb0ae26ccd3b3e`) | `test_predictor.py`, `test_model.py`, live `httpx` |
| 6 | At least 3 conditions with confidence scores | **PASS** | `top_k=5` (`>=3`), unrenormalized 41-class `predict_proba` | `test_model.py`, `Results.test.tsx`, `app.spec.ts` |
| 7 | Save results & refresh persistence | **PASS** | SQLite `SavedResult` scoped by signed session cookie; `Results.tsx` syncs via `useSavedResults()` | `test_results_db.py`, `Results.test.tsx`, `Saved.test.tsx`, `app.spec.ts` |
| 8 | Exact failure message (`"Unable to predict conditions at this time"`) | **PASS** | `NoPredictionError` (`422`), `ModelNotLoadedError` (`503`), `PredictionFailedError` (`500`) | `test_api.py`, `test_predictor.py`, `apiClient.test.ts`, `app.spec.ts` |
| 9 | Negation, ambiguity & red-flag safety | **PASS** | Negation/uncertainty parsed before fuzzy matching; `red_flags.py` inspects positive symptoms only | `test_normalizer.py`, `test_predictor.py`, `Results.test.tsx` |
| 10 | README setup, ML metrics, API examples & screenshots | **PASS** | `README.md`, `MODEL_CARD.md`, `DATA_SOURCES.md`, `docs/screenshots/*.png` | Verified link integrity (`Missing links: []`) & `metrics.json` match |
| 11 | Honest AI usage disclosure | **PASS** | `README.md` distinguishes AI assistance, automated checks, and 4 owner checkboxes | Ready for final owner check-off prior to submission |

---

## 3. Verified Execution & Coverage Summary

All checks below passed against the final implementation (`25088b8`):

- **Backend Lint, Format & Static Types:**
  - `ruff check .` → `All checks passed!`
  - `ruff format --check .` → `35 files already formatted`
  - `mypy healthtrack scripts` → `Success: no issues found in 26 source files`
- **Backend Test Suite (`pytest --cov=healthtrack`):**
  - **`91 passed`**, `0` failed, **`95%` coverage** (`867` statements, `44` missed)
- **Frontend Checks, Unit Tests & Production Build:**
  - `prettier --check .` → `All matched files use Prettier code style!`
  - `eslint .` & `tsc -b --noEmit` → passed with `0` errors
  - `vitest --run` → **`7` test files, `19 passed`**, `0` failed
  - `vite build` → `dist/index.html` (`0.48 kB`), CSS (`16.02 kB`), JS (`846.14 kB`)
- **Playwright E2E (`PLAYWRIGHT_BASE_URL=http://127.0.0.1:8000 npm run test:e2e`):**
  - **`7 passed`**, `0` failed (`3.1s`), covering empty validation, keyboard-only combobox autocomplete/submit/reload-persistent save/delete, `503` retry recovery, separate-context session isolation, and zero horizontal overflow + zero console errors across Mobile (`375×812`), Tablet (`768×1024`), and Desktop (`1280×800`).

---

## 4. Machine Learning Evaluation Snapshot (`BernoulliNB:aaeb0ae26ccd3b3e`)

- **Dataset Cleaning (`Training.csv`):** `4,920` raw rows → `4,616` exact duplicates dropped → `304` unique source records (`5–10`/class, `0` conflicting labels, `131` binary features). `Testing.csv` (`41 / 42` exact matches to `Training.csv`) was excluded.
- **Partition & Model Selection:** `228` dev (`4`-fold CV) / `76` held-out source records (`RANDOM_SEED = 42`). `BernoulliNB` (`2–8` augmentation) won dev CV partial macro F1 (**`0.8876 ± 0.0225`**) and top-3 accuracy (**`0.9781`**).
- **Calibration Decision (`calibration_method: "none"`):** Compared on identical dev CV folds and identical pre-generated partial batches using `StratifiedGroupKFold(n_splits=3)`. Sigmoid calibration worsened `log_loss` (`0.3233` → `0.5481`), `brier_score` (`0.1571` → `0.1847`), and `top3_accuracy` (`0.9781` → `0.9702`), so uncalibrated `BernoulliNB` was retained.
- **Held-Out Evaluation (`76` unique source records, `760` repeated `2–5` symptom trials):**
  - Partial-symptom: Accuracy **`91.84%`**, Macro Precision **`93.54%`**, Macro Recall **`92.89%`**, Macro F1 **`92.04%`**, Top-3 **`98.95%`**, Brier **`0.1181`**, Log Loss **`0.2407`**.
  - Unseen-vector sensitivity: Unseen partial vectors (`562` trials, `73.95%`) achieved `93.42%` accuracy / `99.29%` top-3 vs. colliding vectors (`198` trials, `26.05%`) at `87.37%` accuracy / `97.98%` top-3.
  - Full-symptom: `100.00%` across `76` records (reflects pattern separation on a small `304`-record educational dataset, **not** clinical validity).

---

## 5. Security, Licensing & Remaining Owner Tasks

- **Security Posture:** Signed `HttpOnly`/`SameSite=Lax` cookies (`SESSION_SECRET` required when `ENVIRONMENT=production`), CSRF origin validation, restricted credentialed CORS, strict Pydantic `StrictStr` + 500-char/20-symptom limits, process-local SlowAPI rate limiting, parameterized SQLAlchemy queries with safe startup migration, non-leaking JSON errors, and zero committed secrets/DBs.
- **Dataset Licensing (`DATA_SOURCES.md`):** Indexed Kaggle metadata designates `kaushil268/disease-prediction-using-machine-learning` as `ODbL-1.0` / `DbCL-1.0`. Raw/cleaned CSVs remain `.gitignore`d and uncommitted; `model.joblib`, `metrics.json`, and `backend/reports/*.svg` are distributed as ODbL *Produced Works* with attribution. Upstream clinical/textbook provenance prior to Kaggle remains undocumented.
- **Remaining Owner Submission Actions:**
  1. Confirm the Kaggle dataset page license directly in a browser if desired and check off the 4 personal confirmation items in `README.md` (**AI Usage Disclosure**).
  2. Verify remote GitHub Actions CI run status on `Tejayadagani/healthtrack-ai`.
  3. Record and submit the final demonstration video and handle final assessment submission.
