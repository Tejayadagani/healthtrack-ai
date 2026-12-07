# HealthTrack AI — Patient Symptom Checker

> **Medical Disclaimer:** HealthTrack AI is an educational machine learning prototype built on a public learning dataset. It is **not** a medical device, does **not** provide medical diagnoses, triage, or treatment advice, and cannot rule out medical emergencies. Always consult a qualified healthcare professional for medical decisions.

## Project Overview

Patients preparing for a doctor's visit often search their symptoms online and encounter overwhelming, unranked, or alarming information. HealthTrack AI provides a structured, transparent way to explore potential conditions from everyday symptoms before an appointment while keeping clear educational and safety boundaries visible at all times.

Users enter comma-separated symptoms (or select from autocomplete suggestions and quick-add chips). The FastAPI backend performs deterministic negation detection, uncertainty/ambiguity filtering, synonym mapping, and fuzzy spelling recovery; checks deterministic red-flag emergency rules independently of model confidence; encodes positively asserted symptoms into a 131-feature binary vector; runs a trained Bernoulli Naive Bayes classifier across 41 conditions; and returns ranked conditions alongside confidence scores and per-condition contributing symptoms.

This application is strictly an **educational and engineering demonstration**, not a clinically validated diagnostic system. Confidence scores reflect statistical patterns learned from a small educational matrix (`304` unique source records) rather than real-world clinical disease probabilities.

---

## Features

- **Symptom Input & Accessible Autocomplete:** Comma-separated symptom input with client/server validation, quick-add symptom chips without duplicates, and a WAI-ARIA 1.2 combobox/listbox (`ArrowDown`, `ArrowUp`, `Enter` selection without accidental submit, `Escape`, and `Tab` support).
- **Machine Learning Condition Predictions:** Multi-class inference via `BernoulliNB` (`model_version: BernoulliNB:aaeb0ae26ccd3b3e`) trained on `131` binary symptom features across `41` condition classes.
- **Top-3+ Potential Conditions:** Always surfaces at least 3 ranked conditions (top 5 by default) ordered by actual model confidence.
- **Model-Generated Confidence Scores:** Displays full-distribution probabilities from all 41 classes without renormalizing top-3 outputs to 100%.
- **Symptom Contribution Explanations:** Highlights positively asserted user symptoms with positive class-conditional log-probability lift (`feature_log_prob_ - mean`) for each condition, never attributing negated or unrecognised terms.
- **Negation & Ambiguity Handling:** Detects negations (`no`, `not`, `without`, `denies`, `not experiencing`, etc.) and uncertain phrases before fuzzy matching so negated terms are excluded cleanly and surfaced in UI parsing notes.
- **Urgent-Care Guidance:** Deterministic red-flag rules trigger an urgent medical care banner whenever critical positively asserted symptoms are present, completely independent of ML probabilities.
- **Saved Prediction History:** Persist checks to SQLite, review saved results sorted newest-first, delete individual records, and keep saved indicators synced across page reloads.
- **Anonymous Session Isolation:** Scopes saved records on the server using an HMAC-SHA256 signed `HttpOnly`, `SameSite=Lax` cookie without exposing session identifiers to JavaScript.
- **Responsive & Accessible Interface:** Mobile (`375×812`), tablet (`768×1024`), and desktop (`1280×800`) layouts with keyboard focus indicators and live-region error/status announcements.
- **Graceful Error Handling:** Uniform JSON error payloads (`403`, `404`, `409` with one-click prediction refresh, `422`, `429` with `Retry-After`, `500`, `503`), network-failure retries, and exact required messages (`"Please enter at least one symptom"` and `"Unable to predict conditions at this time"`).

---

## Application Screenshots

Captured directly from the live application serving the built React bundle and `BernoulliNB:aaeb0ae26ccd3b3e` artifact:

| Home Page | Accessible Autocomplete | Empty-Input Validation |
| :---: | :---: | :---: |
| ![Home Page](docs/screenshots/01-home.png) | ![Symptom Autocomplete](docs/screenshots/02-autocomplete.png) | ![Empty Validation](docs/screenshots/05-empty-validation.png) |

| Prediction Results | Saved Prediction History | Mobile Responsive Layout (`375×812`) |
| :---: | :---: | :---: |
| ![Prediction Results](docs/screenshots/03-results.png) | ![Saved Results](docs/screenshots/04-saved.png) | ![Mobile Results](docs/screenshots/06-mobile-results.png) |

---

## Technology Stack

- **Backend API & Validation:** FastAPI (`0.165.2`), Pydantic (`2.14.4`), `pydantic-settings` (`2.16.4`), Uvicorn (`0.55.0`), SlowAPI (`0.1.10`)
- **Database & Persistence:** SQLite + SQLAlchemy (`2.1.10`) with non-destructive startup column migration
- **Machine Learning & Data Processing:** scikit-learn (`1.9.1`), pandas (`2.3.3`), NumPy (`2.5.5`), joblib (`1.6.0`); optional `kagglehub` (`0.4.3`) for dataset download and optional `anthropic` (`0.49.0`, off by default) for plain-language summaries
- **Frontend UI:** React (`18.3.1`), TypeScript (`5.7.2`), Vite (`5.4.21`), Tailwind CSS (`3.4.17`), React Router (`7.1.1`), TanStack Query (`5.62.7`), React Hook Form (`7.54.2`) + Zod (`3.24.1`), Recharts (`2.15.0`), Framer Motion (`11.15.0`), Lucide React (`0.468.0`)
- **Testing & Quality Tooling:** Pytest (`8.4.2`), `pytest-cov`, HTTPX, Ruff, Mypy, ESLint, Prettier, Vitest (`2.1.8`), React Testing Library, Playwright (`1.49.1`)

---

## Architecture

```mermaid
flowchart LR
    U["React 18 SPA (SymptomForm, Zod, TanStack Query)"] -->|POST /api/predict| MW["FastAPI Middleware (CORS, CSRF Origin Check, SlowAPI)"]
    U -->|GET/POST/DELETE /api/results| MW
    U -->|GET /api/symptoms and /api/health| MW

    MW --> NORM["Deterministic Normalizer (Negation, Ambiguity, Synonyms, difflib)"]
    NORM --> RF["Red-Flag Evaluator (Positive Emergency Rules)"]
    NORM --> ENC["Multi-Hot Encoder (131 Binary Symptom Features)"]
    ENC --> NB["Bernoulli Naive Bayes (41 Classes, BernoulliNB)"]
    NB --> RANK["Top-K Ranking and Explanations (Centered feature_log_prob_ Lift)"]
    RF --> RESP["JSON PredictResponse and Disclaimer"]
    RANK --> RESP

    MW <-->|HMAC-SHA256 Cookie HttpOnly SameSite=Lax| SESS["Signed Session Validator"]
    MW -->|Recompute server-side and verify model_version| RECOMP["Server-Side Prediction"]
    RECOMP --> DB[("SQLite Database (SavedResult scoped by session_id)")]
```

---

## Project Structure

```text
.
├── .github/workflows/ci.yml         # Backend, frontend, and Playwright E2E CI pipeline
├── .env.example                     # Environment variable template (no real secrets)
├── DATA_SOURCES.md                  # Kaggle dataset attribution, ODbL/DbCL status & cleaning notes
├── MODEL_CARD.md                    # Model scope, dev CV vs held-out metrics & limitations
├── Makefile                         # Common setup, data, train, run, test, lint commands
├── README.md
├── backend/
│   ├── data/processed/              # Tracked cleaned metadata: symptoms.json & diseases.json
│   ├── healthtrack/
│   │   ├── api/                     # Routers (predict, results, symptoms, health) + session_cookie.py
│   │   ├── db/                      # SQLAlchemy models, engine/migration, session-scoped repository
│   │   ├── services/                # normalizer.py, red_flags.py, predictor.py, explainer.py, summary.py
│   │   ├── config.py                # pydantic-settings runtime config & production secret check
│   │   ├── exceptions.py            # Exact error strings & domain exception classes
│   │   ├── main.py                  # FastAPI app factory, CSRF middleware, exception handlers, SPA mount
│   │   └── schemas.py               # Pydantic v2 strict request/response schemas
│   ├── models/                      # Trained model.joblib (16.8 KB) & metrics.json
│   ├── reports/                     # Generated SVG charts (comparison, reliability, per-class, confusion matrix)
│   ├── scripts/                     # download_data.py, prepare_data.py, train.py, eval_charts.py
│   ├── tests/                       # Pytest API, DB/security, normalizer, predictor, ML & summary suites
│   └── pyproject.toml
├── docs/screenshots/                # Real Playwright screenshots of the running application
└── frontend/
    ├── e2e/app.spec.ts               # Playwright browser & responsive viewport specs
    ├── src/
    │   ├── api/                     # Typed fetch wrapper with status fallbacks & DTO interfaces
    │   ├── components/              # Accessible SymptomForm, ConditionCard, UrgentBanner, ErrorAlert
    │   ├── hooks/                   # TanStack Query hooks syncing saved state cleanly
    │   ├── lib/                     # Zod form validation & utilities
    │   └── pages/                   # Home, Results, Saved
    ├── tests/                       # Vitest + React Testing Library suites
    └── package.json
```

---

## Quick Start

### Prerequisites

- **Python** `3.11+` (verified on Python `3.14.3`; CI tests Python `3.12`)
- **Node.js** `22+` and `npm`

### 1. Clone and Configure Environment

```bash
git clone <repository-url>
cd <repository-directory>
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

### 2. Install Dependencies

Using `Makefile` (macOS / Linux):

```bash
make setup
```

Cross-platform / Windows PowerShell:

```powershell
python -m venv .venv
# macOS / Linux: .venv/bin/pip install --upgrade pip && .venv/bin/pip install -e "./backend[dev,data]"
# Windows PowerShell:
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -e "./backend[dev,data]"

cd frontend
npm install
cd ..
```

### 3. Dataset Acquisition & Model Training (Optional — Pre-Trained Artifact Included)

The repository already tracks `backend/models/model.joblib` and `backend/data/processed/symptoms.json`, so you can run the app immediately. To re-download the Kaggle dataset and retrain from scratch:

```bash
# Option A: Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY)
make data

# Option B: Public kagglehub download
.venv/bin/python backend/scripts/download_data.py --public
.venv/bin/python backend/scripts/prepare_data.py

# Option C: Manual download from:
# https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning
# Place Training.csv and Testing.csv in backend/data/raw/, then run:
.venv/bin/python backend/scripts/prepare_data.py

# Train, evaluate, and export model.joblib, metrics.json, and SVG reports:
make train
```

On Windows PowerShell, invoke `.venv\Scripts\python` in place of `.venv/bin/python` (running `prepare_data.py` and `train.py` from the `backend` folder or repository root).

### 4. Start the Application

#### Development Mode (Hot Reload)

Terminal 1 (FastAPI backend on port `8000`):

```bash
make run
# Or Windows: cd backend && ..\.venv\Scripts\uvicorn healthtrack.main:app --reload --port 8000
```

Terminal 2 (Vite dev server on port `5173`, proxying `/api/*` to port `8000`):

```bash
cd frontend && npm run dev
```

Open **`http://localhost:5173`**.

#### Single-Server Built Run

```bash
cd frontend && npm run build
cd ../backend && CORS_ORIGINS=http://127.0.0.1:8000 ../.venv/bin/uvicorn healthtrack.main:app --port 8000
```

Open **`http://127.0.0.1:8000`**.

---

## Environment Variables

All runtime settings are loaded by [`backend/healthtrack/config.py`](backend/healthtrack/config.py) from root `.env` or environment variables:

| Variable | Purpose | Default Value | Required | Production Considerations |
| --- | --- | --- | --- | --- |
| `APP_NAME` | FastAPI application title | `HealthTrack AI` | No | Display metadata only |
| `ENVIRONMENT` | Runtime mode (`development`, `test`, `production`) | `development` | No | Set `production` in deployment; enforces non-empty `SESSION_SECRET` at startup |
| `LOG_LEVEL` | JSON logger severity | `INFO` | No | Avoid `DEBUG` logs containing noisy operational traces |
| `CORS_ORIGINS` | Comma-separated trusted frontend origins | `http://localhost:5173` | No | Restrict strictly to your deployed HTTPS origin(s); `*` is ignored |
| `MODEL_PATH` | Path to serialized joblib model bundle | `models/model.joblib` | No | Resolved relative to `backend/` unless absolute |
| `METRICS_PATH` | Path to evaluation `metrics.json` | `models/metrics.json` | No | Resolved relative to `backend/` unless absolute |
| `SYMPTOMS_PATH` | Fallback path to `symptoms.json` | `data/processed/symptoms.json` | No | Keeps `/api/symptoms` responsive if `model.joblib` is absent |
| `DATABASE_URL` | SQLAlchemy DB connection string | `sqlite:///./healthtrack.db` | No | Use durable managed RDBMS or persistent volume path in production |
| `FRONTEND_DIST_DIR` | Built SPA directory served at `/` | `../frontend/dist` | No | Used when FastAPI serves static frontend assets directly |
| `RATE_LIMIT_PREDICT` | SlowAPI rate-limit string on `POST /api/predict` & `POST /api/results` | `30/minute` | No | Process-local memory counter; per-worker only (see Security section) |
| `SESSION_SECRET` | Key material (SHA-256 derived) for HMAC-SHA256 session cookies | `""` (empty) | **Yes in `production`** | **Mandatory persistent high-entropy secret** in production so cookies stay valid across restarts and workers; dev generates an ephemeral 32-byte key on startup |
| `SESSION_TTL_SECONDS` | Session cookie & HMAC expiration window in seconds | `604800` (7 days) | No | Controls cookie `Max-Age` and signed token `exp` validation |
| `COOKIE_SECURE` | Override `Secure` attribute on session cookie (`true`/`false`/empty) | `None` (auto-detect) | No | Auto-enables `Secure=True` on `https` / `X-Forwarded-Proto: https` or non-local `production` hosts; keep unset/false for local HTTP |
| `ENABLE_AI_SUMMARY` | Toggle optional LLM summary on predictions | `false` | No | Keep `false` unless intentionally enabling optional summaries |
| `ANTHROPIC_API_KEY` | API key for optional `anthropic` summary | `""` | Only if AI summary enabled | Never commit real keys to Git |
| `ANTHROPIC_MODEL` | Anthropic model ID for optional summaries | `claude-3-5-haiku-latest` | No | Applied only when `ENABLE_AI_SUMMARY=true` and key is set |

---

## Machine Learning Pipeline

Training and evaluation are implemented reproducibly in [`backend/scripts/prepare_data.py`](backend/scripts/prepare_data.py) and [`backend/scripts/train.py`](backend/scripts/train.py) (`RANDOM_SEED = 42`):

1. **Dataset Acquisition:** `download_data.py` retrieves `Training.csv` and `Testing.csv` into `.gitignore`d `backend/data/raw/` from `kaushil268/disease-prediction-using-machine-learning`.
2. **Feature & Label Cleaning:** Drops trailing all-`NaN` `Unnamed: 133`, merges duplicate `fluid_overload` (all 0s) and `fluid_overload.1` (114 ones) via logical OR into `131` binary features, and normalizes header/disease typos (`spotting_ urination`, `cold_hands_and_feets`, `swollen_extremeties`, `Osteoarthristis`, `Peptic ulcer diseae`, etc.).
3. **Duplicate Removal:** Removes `4,616` exact duplicate rows from `4,920` raw rows in `Training.csv`, yielding **`304` unique source records** across `41` conditions (`5–10` unique profiles/condition, `0` conflicting symptom vectors). `Testing.csv` (`42` rows) shares `41` exact matches (`97.6%`) with `Training.csv` and is excluded from evaluation.
4. **Development / Held-Out Split:** Stratifies the `304` unique source records into **`228` development source records** (4-fold stratified CV) and **`76` held-out source records** (`1–3`/class).
5. **Partial-Symptom Augmentation:** Generates `6` random-subset copies per training row keeping `2–8` active symptoms so models learn short patient inputs instead of only complete ~8-symptom rows.
6. **Candidate Model Comparison:** Compares `BernoulliNB(alpha=0.5)`, `LogisticRegression(C=1.5)`, and `RandomForestClassifier(n_estimators=300)` strictly on the `228`-record development CV (both unaugmented and with 2–8 augmentation).
7. **Calibration Evaluation:** Compares uncalibrated `BernoulliNB` vs. Platt `sigmoid` `CalibratedClassifierCV` using `StratifiedGroupKFold(n_splits=3)` grouped by source row ID on identical outer development folds and identical pre-generated partial validation batches.
8. **Final Selection:** Selects **`BernoulliNB` (uncalibrated, with 2–8 augmentation)** strictly by development CV metrics, then refits on all `304` unique records (`2,128` augmented rows) and validates before atomic write to `backend/models/model.joblib` (`16.8 KB`, `BernoulliNB:aaeb0ae26ccd3b3e`).
9. **Probability Prediction:** `SymptomPredictor.predict` maps positively asserted symptoms to a 131-bit binary vector and calls `predict_proba`, returning top 5 conditions ordered by confidence across all 41 classes.
10. **Symptom Explanations:** `explain_condition` extracts centered log-probability lift (`feature_log_prob_ - mean(feature_log_prob_, axis=0)`) and lists entered positive symptoms with positive lift (`weight > 0`) per condition.

**Why `BernoulliNB`?** Each input is a sparse 131-dimensional binary presence vector (`0/1`), and `BernoulliNB` models feature presence and absence log-likelihoods directly without overfitting tiny per-class sample counts (`5–10` source profiles/condition), winning development CV partial macro F1 (**`0.8876`**) and top-3 accuracy (**`0.9781`**) over Logistic Regression (`0.8606` / `0.9570`) and Random Forest (`0.8165` / `0.9439`).

**Why Sigmoid Calibration Was Not Retained:** On identical development CV partial inputs, 3-fold group sigmoid calibration nudged macro F1 slightly (`0.8876` → `0.8937`) while **degrading** probability quality and top-3 ranking across the metrics most critical to patient-facing confidence scores: `log_loss` worsened (`0.3233` → `0.5481`), `brier_score` worsened (`0.1571` → `0.1847`), and `top3_accuracy` dropped (`0.9781` → `0.9702`), because fitting 41 one-vs-rest Platt curves on 1–3 source groups per fold over-softens probabilities. Uncalibrated `BernoulliNB` was therefore retained strictly on development CV criteria.

---

## Model Evaluation

All metrics below come directly from [`backend/models/metrics.json`](backend/models/metrics.json) (`RANDOM_SEED = 42`). See [`MODEL_CARD.md`](MODEL_CARD.md) and generated SVG visualizations in `backend/reports/`: [model comparison](backend/reports/model_comparison.svg), [calibration reliability](backend/reports/calibration_reliability.svg), [per-class F1 summary](backend/reports/per_class_summary.svg), and [confusion matrix](backend/reports/confusion_matrix.svg).

### Dataset & Partition Summary

- **Raw `Training.csv` rows:** `4,920` (`4,616` exact duplicates removed)
- **Unique source records:** `304` across `41` conditions and `131` binary features
- **Development source records:** `228` (`4`-fold CV; `1,596` rows when augmented)
- **Held-out source records:** `76` (**previously inspected evaluation split** across earlier project iterations, not an untouched external test set)
- **Partial-symptom evaluation trials:** `760` (`10` repeated `2–5` symptom subsamples of the `76` held-out source records — **not 760 independent patient records**)

### Held-Out Evaluation Metrics (Uncalibrated `BernoulliNB`)

| Evaluation Mode | Accuracy | Macro Precision | Macro Recall | Macro F1 | Top-3 Accuracy | Brier Score | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Partial-Symptom (`2–5`, `760` trials)** | **91.84%** (`0.9184`) | **93.54%** (`0.9354`) | **92.89%** (`0.9289`) | **92.04%** (`0.9204`) | **98.95%** (`0.9895`) | **0.1181** | **0.2407** |
| **Full-Symptom (`76` source records)** | **100.00%** (`1.0000`) | **100.00%** (`1.0000`) | **100.00%** (`1.0000`) | **100.00%** (`1.0000`) | **100.00%** (`1.0000`) | **0.0031** | **0.0083** |

### Development 4-Fold CV Comparison (`228` Development Records)

| Augmentation | Model | Partial Acc | Partial Macro P | Partial Macro R | Partial Macro F1 (± SD) | Partial Top-3 | Partial Brier | Partial Log Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | `BernoulliNB` | 0.6351 | 0.6299 | 0.7067 | 0.6268 ± 0.0240 | 0.7342 | 0.4995 | 2.5909 |
| None | `LogisticRegression` | 0.7070 | 0.6872 | 0.7640 | 0.6885 ± 0.0159 | 0.8184 | 0.6509 | 1.8959 |
| None | `RandomForest` | 0.7307 | 0.7191 | 0.7775 | 0.7126 ± 0.0335 | 0.8702 | 0.5460 | 1.5772 |
| **2–8 Aug** | **`BernoulliNB`** | **0.8860** | **0.8974** | **0.9054** | **0.8876 ± 0.0225** | **0.9781** | **0.1571** | **0.3233** |
| 2–8 Aug | `LogisticRegression` | 0.8544 | 0.8741 | 0.8805 | 0.8606 ± 0.0179 | 0.9570 | 0.2795 | 0.7052 |
| 2–8 Aug | `RandomForest` | 0.8167 | 0.8261 | 0.8445 | 0.8165 ± 0.0292 | 0.9439 | 0.3183 | 0.7890 |

### Leakage, Augmentation Feature-Vector Overlap & Sensitivity Analysis

- **Kaggle `Testing.csv` overlap:** `41 / 42` rows (`97.6%`) match `Training.csv` verbatim and were excluded.
- **Source-record vs. feature-vector isolation:** Deduplicated source records have zero overlap across dev/test and CV/calibration group folds (`source_record_isolation_verified: true`, `calibration_source_group_isolation_verified: true`). However, **complete feature-vector isolation after 2–8 symptom augmentation does not hold** (`exact_feature_vector_isolation_after_augmentation: false`) because distinct source profiles within the same condition frequently differ by one symptom and share short sub-profiles:
  - Dev CV augmented fit vs. validation (full): `18 / 228` (`7.89%`)
  - Dev CV augmented fit vs. validation (partial): `216 / 1,140` (`18.95%`)
  - Calibration `StratifiedGroupKFold` fit vs. validation: `563 / 4,788` (`11.76%`)
  - Augmented dev vs. held-out full: `8 / 76` (`10.53%`)
  - Augmented dev vs. held-out partial: `198 / 760` (`26.05%`, `138 / 604` unique partial vectors)
- **Unseen-vector sensitivity analysis:** Breaking held-out partial trials down by whether the exact partial vector appeared in `x_dev_aug` shows accuracy is **higher on unseen vectors** (`562` trials, `73.95%`: **93.42% accuracy**, **99.29% top-3**, Brier `0.0966`, log loss `0.1952`) than on colliding vectors (`198` trials, `26.05%`: `87.37%` accuracy, `97.98%` top-3), because colliding sub-vectors are sparser, more ambiguous 2-symptom patterns.

---

## API Documentation

### Endpoint Summary

| Method | Endpoint | Purpose | Request Format | Success Status | Relevant Error Statuses |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/api/health` | Service & model readiness check | — | `200 OK` | `500` |
| `GET` | `/api/symptoms` | List 131 symptom IDs and display names | — | `200 OK` | `500` |
| `POST` | `/api/predict` | Normalize symptoms & return ranked conditions | `{"symptoms": "<string or list>"}` | `200 OK` | `403` (CSRF), `422` (empty/type/unrecognised/limit), `429` (rate limit), `500`, `503` (model missing) |
| `POST` | `/api/results` | Recompute server-side & save under signed session | `{"symptoms_input": "...", "model_version": "..."}` | `201 Created` | `403`, `409` (model mismatch), `422`, `429`, `500`, `503` |
| `GET` | `/api/results` | List current session's saved results | Cookie `healthtrack_session` | `200 OK` | `500` |
| `DELETE` | `/api/results/{result_id}` | Delete a saved result owned by current session | Cookie `healthtrack_session` | `204 No Content` | `403`, `404` (missing or foreign session), `500` |

### Captured Live API Examples

#### Health Check (`GET /api/health`)

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "BernoulliNB",
  "symptom_count": 131
}
```

#### Valid Prediction (`POST /api/predict`)

Request:

```json
{
  "symptoms": "itching, skin rash, nodal skin eruptions"
}
```

Response (`200 OK`):

```json
{
  "conditions": [
    {
      "name": "Fungal infection",
      "confidence": 0.9965,
      "explanation": ["Nodal skin eruptions", "Itching", "Skin rash"]
    },
    {
      "name": "Drug Reaction",
      "confidence": 0.0034,
      "explanation": ["Itching", "Skin rash", "Nodal skin eruptions"]
    },
    {
      "name": "Chicken pox",
      "confidence": 0.0001,
      "explanation": ["Skin rash", "Itching"]
    },
    {
      "name": "Acne",
      "confidence": 0.0,
      "explanation": ["Skin rash", "Nodal skin eruptions"]
    },
    {
      "name": "Impetigo",
      "confidence": 0.0,
      "explanation": ["Skin rash", "Nodal skin eruptions"]
    }
  ],
  "unrecognised": [],
  "negated": [],
  "ambiguous": [],
  "urgent": false,
  "disclaimer": "For educational purposes only — not medical advice. Always consult a qualified healthcare professional for diagnosis or treatment.",
  "model_version": "BernoulliNB:aaeb0ae26ccd3b3e",
  "ai_summary": null
}
```

#### Exact Required Error Responses

Empty / spaces-only / separator-only input (`POST /api/predict` with `{"symptoms": " , , "}` → `422`):

```json
{
  "detail": "Please enter at least one symptom",
  "error_code": "empty_symptoms"
}
```

Unrecognised or all-negated symptoms (`POST /api/predict` with `{"symptoms": "xyz_not_real"}` → `422`; also returned with `503` when the model is unavailable):

```json
{
  "detail": "Unable to predict conditions at this time",
  "error_code": "prediction_unavailable"
}
```

#### Save, Retrieve & Delete Results (`POST` / `GET` / `DELETE /api/results`)

`POST /api/results` request (`Origin` matching trusted origin):

```json
{
  "symptoms_input": "itching, skin rash, nodal skin eruptions",
  "model_version": "BernoulliNB:aaeb0ae26ccd3b3e"
}
```

Response (`201 Created`, sets `HttpOnly; SameSite=Lax; Path=/` cookie `healthtrack_session`):

```json
{
  "id": 1,
  "symptoms_input": "itching, skin rash, nodal skin eruptions",
  "conditions": [
    {
      "name": "Fungal infection",
      "confidence": 0.9965,
      "explanation": ["Nodal skin eruptions", "Itching", "Skin rash"]
    }
  ],
  "unrecognised": [],
  "urgent": false,
  "model_version": "BernoulliNB:aaeb0ae26ccd3b3e",
  "created_at": "2026-12-07T05:32:08.825306"
}
```

- `GET /api/results` returns `200 OK` with the session's JSON array (`[]` if no valid session cookie exists), newest first (`created_at DESC, id DESC`), without exposing `session_id`.
- `DELETE /api/results/1` returns `204 No Content` when owned by the caller's session, or `404 Not Found` (`{"detail": "Saved result not found"}`) if absent or owned by another session.

---

## Security and Privacy

> **Scope Caveat:** Security controls are designed for safe web-application hygiene in an educational prototype. HealthTrack AI is **not** HIPAA-compliant, GDPR-certified, or hardened for regulated clinical healthcare production workloads.

- **Signed Anonymous Session Cookies:** `healthtrack_session` stores `<session_id>.<expires_at>.<hmac_sha256>` validated via `hmac.compare_digest` in [`session_cookie.py`](backend/healthtrack/api/session_cookie.py).
- **Cookie Security Flags:** Issued with `HttpOnly=True`, `SameSite=Lax`, `Path=/`, and `Secure=True` when HTTPS (`X-Forwarded-Proto: https`) or non-local `ENVIRONMENT=production` is detected (or overridden via `COOKIE_SECURE`). Session identifiers and signing secrets are never returned in JSON payloads or logs.
- **Session Expiration:** Enforced both via cookie `Max-Age` and signed `expires_at` (`SESSION_TTL_SECONDS`, default 7 days). Tampered or expired tokens are rejected and replaced with a fresh session on read/write.
- **Session-Scoped Persistence & Duplicate-Save Separation:** All `GET` and `DELETE` queries filter by `SavedResult.session_id == session_id`, returning `404` for cross-session access. On the frontend, [`Results.tsx`](frontend/src/pages/Results.tsx) prevents accidental duplicate saves (via persisted server-state lookup, in-flight ref lock, and disabled states) while the backend database preserves an append-only history without a SQL uniqueness constraint so intentional direct API saves remain valid.
- **CSRF Origin Validation & Restricted CORS:** Mutating `/api/*` requests (`POST`, `PUT`, `PATCH`, `DELETE`) verify `Origin`, `Referer`, or `Sec-Fetch-Site` against trusted host/CORS origins (`403` on mismatch). `CORSMiddleware` allows credentials exclusively for configured `CORS_ORIGINS` (`*` stripped).
- **Server-Side Prediction Recomputation & Version Guard:** `SaveResultRequest` accepts only `symptoms_input` and optional `model_version`—never client condition names or confidence scores. The server recomputes predictions on save and returns `409 Conflict` (`model_version_mismatch`) if the model artifact has changed.
- **Strict Input Validation & Rate Limiting:** Uses Pydantic `StrictStr` (rejecting numeric/boolean/null coercion), enforces 500-character and 20-symptom caps, and applies SlowAPI limits (`RATE_LIMIT_PREDICT`, default `30/minute`, `429` + `Retry-After`). Note that SlowAPI's default memory storage is **process-local per worker**, so multi-worker deployments would require shared Redis storage to enforce global limits.
- **Safe Error Handling, Migrations & Logging:** Centralized exception handlers strip SQL traces and secrets (`500` database/internal errors return generic messages); startup `_migrate_saved_results_schema` alters legacy SQLite tables non-destructively; JSON logs omit symptom payloads and session tokens.

---

## Testing and Verification

### Verified Commands & Current Passing Results (`117` Total Tests)

| Suite / Tool | Command | Current Result |
| --- | --- | --- |
| **Backend Tests + Coverage** | `cd backend && ../.venv/bin/pytest` | **`91 passed`**, **`95%` coverage** (`867` stmts, `44` missed) |
| **Backend Lint & Format** | `cd backend && ../.venv/bin/ruff check . && ../.venv/bin/ruff format --check .` | Passed (`35` files) |
| **Backend Static Types** | `cd backend && ../.venv/bin/mypy healthtrack scripts` | Passed (`26` source files, strict mode) |
| **Frontend Unit & Component** | `cd frontend && npm test -- --run` | **`19 passed`** across `7` Vitest test files |
| **Frontend Lint, Format, Types** | `cd frontend && npm run lint && npm run format:check && npm run typecheck` | Passed (`0` errors) |
| **Frontend Production Build** | `cd frontend && npm run build` | Passed (`dist/assets/index-*.js` `846.14 kB`) |
| **Playwright E2E & Viewports** | `cd frontend && PLAYWRIGHT_BASE_URL=http://127.0.0.1:8000 npm run test:e2e` | **`7 passed`** (live Chromium against FastAPI + `frontend/dist`) |

**What These Tests Verify:**
- Backend `pytest` validates input normalization/negation/ambiguity/red-flag safety (`test_normalizer.py`, `test_predictor.py`), deterministic ML metrics/grouped calibration splits/unrenormalized probabilities (`test_model.py`, `test_data_prep.py`), HTTP validation/status/rate-limit/env config (`test_api.py`), signed-cookie IDOR/CSRF/409/migration integrity (`test_results_db.py`), and fail-silent optional AI summary (`test_summary.py`).
- Frontend `vitest` verifies WAI-ARIA combobox keyboard navigation, Enter/Escape handling, duplicate-chip prevention (`SymptomForm.test.tsx`), results ordering, disclaimer/urgent banners, persisted saved state across remount/session expiration, `409` refresh recovery (`Results.test.tsx`), saved-page loading/empty/delete/404/retry flows (`Saved.test.tsx`), and HTTP error fallback behavior (`apiClient.test.ts`).
- Playwright E2E verifies keyboard-only autocomplete submission, full-reload save/delete persistence, 503 failure recovery, separate-context session isolation, zero console errors, and zero horizontal overflow across `375×812`, `768×1024`, and `1280×800`.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) defines three CI jobs (`backend`, `frontend`, and `e2e`) matching these local checks cleanly (not yet run remotely in this local workspace). Docker configuration was intentionally excluded per project requirements.

---

## Engineering Decisions and Trade-Offs

- **`BernoulliNB` vs. Linear / Tree Ensembles:** Chosen for lowest dev CV partial Brier/log-loss, highest top-3 accuracy (`97.81%` CV), sub-millisecond inference, and transparent log-odds weights on binary symptom vectors, without deep/heavy model overhead.
- **Partial-Symptom Augmentation (`2–8` symptoms):** Training only on full ~8-symptom rows collapses short patient query accuracy (`63.5%` → `88.6%` dev CV partial accuracy once augmented), though random subsampling introduces feature-vector collisions across similar source profiles.
- **Removing Probability Calibration:** Evaluated Platt `sigmoid` scaling with `StratifiedGroupKFold(n_splits=3)` and removed it strictly on dev CV evidence because small per-class counts harmed `log_loss`, `brier_score`, and `top3_accuracy`.
- **SQLite + Repository Pattern vs. Distributed DB:** Eliminates external database setup for reviewers while keeping schema migrations non-destructive and `DATABASE_URL` portable to PostgreSQL.
- **Signed Anonymous Sessions vs. Full Auth:** Solves multi-user isolation (IDOR) and CSRF risks with zero login friction appropriate for a pre-visit symptom checker prototype.
- **Server-Side Recomputation vs. Trusting Client Scores:** Eliminates forged condition names/confidences and ties persisted history to verified `model_version` fingerprints.
- **Rule-Based Normalization vs. Always-On LLM:** Deterministic negation/uncertainty/synonym/`difflib` runs offline in microseconds with predictable clinical safety (`red_flags.py` never bypassed by LLM hallucination), leaving Anthropic summaries strictly optional and off by default.
- **React + FastAPI:** Clean separation between strict TypeScript/Zod UI validation and typed Python ML/API services, served cleanly together in single-process production builds (`_mount_frontend_spa`).
- **Scoped Complexity:** Avoided Docker, Redux, Redis, or external vector stores so the full stack installs and runs reliably in minutes.

---

## Known Limitations

1. **Limited Dataset Diversity & Unverified Provenance:** Only `304` unique source rows across `41` conditions exist after deduplication (`5–10` per condition); upstream data origin prior to Kaggle (`kaushil268`, ODbL/DbCL) is undocumented.
2. **No Clinical Validity:** Full-symptom `100%` accuracy reflects pattern separation within this small educational dataset, not real-world medical accuracy.
3. **Previously Inspected Held-Out Split:** The `76`-record held-out split has been inspected across earlier iterations and is not a freshly acquired external test cohort.
4. **Augmented Feature-Vector Overlap:** Partial subsampling causes `10.53%`–`26.05%` feature-vector overlap against evaluation splits (transparently analyzed in `MODEL_CARD.md`).
5. **Repeated Partial-Symptom Trials:** The `760` partial evaluation inputs are repeated transformations of the `76` held-out records, not `760` independent patients.
6. **Rule-Based NLP Boundaries:** Deterministic negation and phrasing rules handle common constructions (`no`, `without`, `denies`, `but`) and flag uncertainty conservatively, rather than full clinical sentence parsing.
7. **Closed 131-Symptom / 41-Condition Vocabulary:** Unmapped symptom terms or conditions outside the dataset cannot be predicted.
8. **Uncalibrated Model Confidences:** Raw `BernoulliNB` probabilities tend toward sharp extremes and are not calibrated clinical risks.
9. **Process-Local Rate Limiting:** SlowAPI's default memory backend enforces limits per worker process rather than across distributed replicas.
10. **Anonymous Session Expiration:** Clearing cookies or exceeding `SESSION_TTL_SECONDS` (or restarting the server without a persistent `SESSION_SECRET`) disconnects prior saved history.
11. **Bundle Size:** Frontend JS bundle is `846.14 kB` unsplit due to Recharts; left intact without extra lazy-loading complexity.

---

## Medical Disclaimer

- HealthTrack AI is strictly an **educational ML prototype**, not a licensed medical product.
- Predicted items represent statistical symptom-pattern similarities among **potential conditions**, **not** diagnoses or prescriptions.
- Confidence percentages are uncalibrated model outputs, **not** clinically validated probabilities of having a condition.
- Neither the model nor the urgent-care banner can rule out serious or life-threatening emergencies; seek emergency medical care immediately for severe symptoms such as chest pain, difficulty breathing, loss of consciousness, one-sided weakness, or severe headache with vomiting.
- Always consult a qualified physician or healthcare provider for diagnosis, testing, and treatment.

---

## AI Usage Disclosure

- **AI Tools Used:** Antigravity (Google DeepMind agentic coding assistant / Gemini) was used interactively for repository scaffolding, data-cleaning and ML evaluation scripts, FastAPI backend routes/security hardening, React/TypeScript UI components, automated test expansion, and documentation drafting.
- **Files / Areas Assisted by AI:**
  - Backend: [`healthtrack/`](backend/healthtrack/), [`scripts/`](backend/scripts/), [`tests/`](backend/tests/)
  - Frontend: [`src/`](frontend/src/), [`tests/`](frontend/tests/), [`e2e/`](frontend/e2e/)
  - Tooling & Docs: [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`Makefile`](Makefile), [`README.md`](README.md), [`MODEL_CARD.md`](MODEL_CARD.md), [`DATA_SOURCES.md`](DATA_SOURCES.md)
- **Automated Verification Run in Workspace:** Backend `pytest` (`91 passed`, `95%` coverage), `ruff`, `mypy`, frontend Prettier, ESLint, `tsc`, Vitest (`19 passed`), `vite build`, live `httpx` API checks, and Playwright Chromium E2E (`7 passed` including `375×812`, `768×1024`, `1280×800` viewports).
- **Owner Confirmation Required Before Final Submission:**
  - [ ] Manually confirmed the Kaggle dataset page license (`kaushil268/disease-prediction-using-machine-learning`) in browser and attribution appropriateness for your target repo.
  - [ ] Personally reviewed architecture, security controls, and ML evaluation outputs (`MODEL_CARD.md`, `metrics.json`, `backend/reports/`).
  - [ ] Personally executed final verification / manual UI walkthrough before recording the submission video and pushing to GitHub.
  - [ ] Added exact personal changes/notes here if any manual edits were made outside this workspace.
