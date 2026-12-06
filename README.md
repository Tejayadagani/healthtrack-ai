# HealthTrack AI — Patient Symptom Checker

[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)

> **Not Medical Advice:** HealthTrack AI is an educational prototype built on a public learning dataset. It does **not** provide medical diagnoses or clinical advice. Always consult a qualified healthcare professional.

HealthTrack AI helps patients organize and explore potential conditions from 2–5 everyday symptoms before seeing a doctor. Users enter symptoms (free text with typo/synonym tolerance, autocomplete, or quick-add chips), receive ranked conditions with calibrated confidence scores and per-condition explanations, see urgent red-flag warnings when applicable, and save checks to review later.

<!-- TODO: Replace with a screenshot or GIF of the running app -->
<!-- ![HealthTrack AI Screenshot](docs/screenshot.png) -->

---

## Quick Start

### 1. Local Development

**Prerequisites:** Python 3.11+ and Node.js 22+.

```bash
# 1. Set up Python venv + frontend packages
make setup

# 2. (Optional) Copy env file
cp .env.example .env

# 3. Start the backend API (terminal 1)
make run

# 4. Start the Vite frontend dev server (terminal 2)
cd frontend && npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api/*` requests to `http://localhost:8000`.

### 2. Single-Server Production Run (Local)

The repository includes the trained model (`backend/models/model.joblib`) and symptom vocabulary (`backend/data/processed/symptoms.json`), so the app runs out of the box without Kaggle credentials:

```bash
cd frontend && npm run build
cd ../backend && CORS_ORIGINS=http://127.0.0.1:8000 ../.venv/bin/uvicorn healthtrack.main:app --port 8000
```

Open `http://127.0.0.1:8000`.

### 3. Re-creating the Dataset & Retraining

Raw Kaggle CSVs are `.gitignore`d (`backend/data/raw/`), and `cleaned_training.csv` is excluded until license terms are verified. To recreate the processed dataset and retrain from scratch:

```bash
# Option A: With Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY)
make data

# Option B: Unauthenticated public kagglehub download
.venv/bin/python backend/scripts/download_data.py --public
.venv/bin/python backend/scripts/prepare_data.py

# Option C: Manual download
# Download Training.csv and Testing.csv from:
# https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning
# Place them in backend/data/raw/ and run:
.venv/bin/python backend/scripts/prepare_data.py

# Retrain, compare models, calibrate, and export model.joblib + metrics.json
make train
```

---

## How to Use (Example Input & Output)

1. On the home page, enter comma-separated symptoms (or click quick-add chips), e.g.:
   ```text
   itching, skin rash, nodal skin eruptions
   ```
2. Click **Check symptoms**.
3. View ranked conditions with confidence bars and contributing symptoms, then optionally click **Save results**.

### Example API Request & Output

```bash
curl -s -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": "itching, skin rash, nodal skin eruptions"}'
```

```json
{
  "conditions": [
    {
      "name": "Fungal infection",
      "confidence": 0.9096,
      "explanation": ["Nodal skin eruptions", "Itching", "Skin rash"]
    },
    {
      "name": "Hepatitis E",
      "confidence": 0.0063,
      "explanation": []
    },
    {
      "name": "Hepatitis D",
      "confidence": 0.0058,
      "explanation": []
    },
    {
      "name": "Tuberculosis",
      "confidence": 0.0043,
      "explanation": []
    },
    {
      "name": "Dengue",
      "confidence": 0.0041,
      "explanation": ["Skin rash"]
    }
  ],
  "unrecognised": [],
  "urgent": false,
  "disclaimer": "For educational purposes only — not medical advice. Always consult a qualified healthcare professional for diagnosis or treatment.",
  "ai_summary": null
}
```

### API Error Codes

- `422 Unprocessable Content`: Empty, whitespace-only, or comma-only input returns `{"detail": "Please enter at least one symptom", "error_code": "empty_symptoms"}`.
- `503 Service Unavailable`: Model missing, no symptoms recognised, or inference error returns `{"detail": "Unable to predict conditions at this time", "error_code": "prediction_unavailable"}`.

---

## Architecture

```mermaid
flowchart LR
    U["Patient Browser (React + Zod)"] -->|POST /api/predict| API["FastAPI Routes (thin)"]
    U -->|GET/POST/DELETE /api/results| API
    U -->|GET /api/symptoms| API
    API --> N["Normalizer (synonyms + difflib)"]
    N --> P["Predictor (Calibrated BernoulliNB)"]
    N --> R["Red-Flag Rules"]
    P --> E["Explainer (feature log-prob lift)"]
    API --> DB["SQLite (SQLAlchemy 2.0)"]
    API -.->|Optional, OFF by default| AI["Anthropic Summary (5s timeout)"]
```

```text
.
├── backend/
│   ├── healthtrack/
│   │   ├── api/           # Thin FastAPI routers (predict, results, symptoms, health)
│   │   ├── db/            # SQLAlchemy 2.0 ORM models, session, repository
│   │   ├── services/      # Normalizer, predictor, explainer, red_flags, optional summary
│   │   ├── config.py      # pydantic-settings configuration
│   │   ├── exceptions.py  # Domain exceptions & exact error constants
│   │   ├── schemas.py     # Pydantic v2 request/response schemas
│   │   └── main.py        # App factory, JSON logging, security headers, SPA mount
│   ├── scripts/           # download_data.py, prepare_data.py, train.py
│   ├── models/            # Committed model.joblib (29.4 KB) & metrics.json
│   ├── data/processed/    # Committed symptoms.json & diseases.json
│   └── tests/             # pytest unit, integration, sanity, and leakage tests
├── frontend/
│   ├── src/
│   │   ├── api/           # Typed API client & DTOs
│   │   ├── components/    # SymptomForm, ConditionCard, UrgentBanner, ErrorAlert, UI primitives
│   │   ├── hooks/         # TanStack Query hooks
│   │   ├── lib/           # Zod validation schema & utilities
│   │   └── pages/         # Home, Results, Saved
│   ├── tests/             # Vitest + React Testing Library tests
│   └── e2e/               # Playwright E2E specs
├── .github/workflows/ci.yml
├── Makefile
├── DATA_SOURCES.md
└── MODEL_CARD.md
```

---

## Data

- **Source:** [Disease Prediction Using Machine Learning](https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning) by `kaushil268` (see [DATA_SOURCES.md](DATA_SOURCES.md)).
- **License:** Pending confirmation from the Kaggle dataset page (see `DATA_SOURCES.md`).
- **Cleaning & Real Data Issues Found:**
  - Dropped trailing all-`NaN` column `Unnamed: 133`.
  - Merged duplicate symptom column (`fluid_overload` had all zeros while `fluid_overload.1` had 114 positive rows) with logical OR → **131 binary symptom features**.
  - Normalized whitespace and fixed spelling errors in symptom headers (`spotting_ urination`, `cold_hands_and_feets`, `swollen_extremeties`, `scurring`) and disease labels (`Diabetes `, `Hypertension `, `Peptic ulcer diseae`, `Osteoarthristis`, `Dimorphic hemmorhoids(piles)`, `hepatitis A`).
  - Removed **4,616 exact duplicate rows** out of 4,920 raw rows, leaving **304 unique rows** across **41 conditions** (5–10 unique rows/disease; average 7.65 symptoms/row).

---

## Model

See [MODEL_CARD.md](MODEL_CARD.md) for full details.

- **Leak-Free Evaluation:** Exact duplicates were removed *before* stratified splitting (228 train / 76 test) and 5-fold stratified CV. Zero identical feature rows exist in both train and test.
- **Two Evaluation Modes:**
  1. **Full-symptom test:** All symptoms in each test row (~100% across models because the dataset's full profiles are cleanly separated).
  2. **Partial-symptom test (key metric):** Randomly keep 2–5 symptoms per test row across 10 fixed-seed repeats to simulate realistic patient input.
- **Partial-Symptom Training Augmentation:** Added 6 random-subset copies per training row keeping 2–8 symptoms.

| Variant | Model | Holdout Full Acc | Holdout Partial Acc | Holdout Partial Top-3 | Holdout Partial Macro F1 | CV Partial Top-3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| No Augmentation | BernoulliNB | 1.0000 | 0.7145 | 0.7737 | 0.6767 | 0.7414 |
| No Augmentation | LogisticRegression | 1.0000 | 0.7447 | 0.8540 | 0.7122 | 0.8407 |
| No Augmentation | RandomForest | 1.0000 | 0.7776 | 0.9119 | 0.7589 | 0.8782 |
| **With Augmentation** | **BernoulliNB** | **1.0000** | **0.9184** | **0.9895** | **0.9204** | **0.9829** |
| With Augmentation | LogisticRegression | 1.0000 | 0.8908 | 0.9816 | 0.8937 | 0.9723 |
| With Augmentation | RandomForest | 1.0000 | 0.8658 | 0.9645 | 0.8710 | 0.9618 |

- **Why `BernoulliNB` Won:** Without augmentation, `BernoulliNB` struggled on short inputs (0.7737 partial top-3) because absent symptoms heavily penalize likelihood. Adding 2–8 symptom augmentation boosted partial top-3 accuracy by **+21.58 percentage points** to **0.9895** (and 0.9829 in 5-fold CV), outperforming both Logistic Regression and Random Forest while producing a tiny 29.4 KB artifact.
- **Calibration (`CalibratedClassifierCV`, sigmoid, `cv=3`):** Calibrated `BernoulliNB` achieves **0.9197** partial accuracy, **0.9868** partial top-3 accuracy, **0.9223** macro F1, and **0.1298** multiclass Brier score (vs 0.1181 uncalibrated).
- **Limitations:** Small closed 41-disease matrix, synthetic separation on full rows, no age/sex/duration/severity context, and not validated clinically.

---

## Key Decisions & Trade-Offs

- **FastAPI + Pydantic v2:** Clean schema validation, automatic OpenAPI docs, fast startup, and centralized exception handling so ML/DB errors never leak stack traces.
- **React 18 + TypeScript + Zod + TanStack Query:** Strict compile-time types, instant client-side form validation matching server rules, clean loading/retry states, and accessible UI primitives.
- **SQLite + SQLAlchemy 2.0:** Zero external database setup for local runs; repository pattern makes swapping to Postgres trivial via `DATABASE_URL`.
- **Leak-Free Evaluation & Partial-Symptom Testing:** Deduplicating the 4,920 → 304 rows *before* splitting prevents inflated 100% metrics caused by train/test duplicates, while 2–5 symptom subsampling measures real-world short-query performance.
- **Probability Calibration:** `CalibratedClassifierCV` converts raw classifier scores into smoother probability estimates; Brier score is tracked explicitly rather than assuming calibration always helps.
- **Optional LLM Summary (OFF by default):** Core predictions are deterministic, fast, sub-millisecond, and work offline. If `ENABLE_AI_SUMMARY=true` and `ANTHROPIC_API_KEY` are set, an optional 5-second-timeout summary restates model output without adding new diagnoses and fails silently if unavailable.

---

## AI Usage

- **Tools Used:** AI coding assistant (Antigravity / Gemini) for scaffolding project structure, data cleaning and evaluation scripts, FastAPI endpoints, React components, test cases, and documentation drafts.
- **Parts Touched:** Backend (`healthtrack/`, `scripts/`, `tests/`), Frontend (`src/`, `tests/`, `e2e/`), GitHub Actions CI config, and Markdown docs.
- **Verification & Manual Changes:**
  <!-- TODO: Fill in what you personally reviewed, tested, verified, and edited before submission -->
  - [ ] Verified Kaggle dataset license in `DATA_SOURCES.md`
  - [ ] Reviewed data cleaning output (4,920 → 304 unique rows, `fluid_overload` merge)
  - [ ] Verified partial-symptom evaluation metrics and red-flag urgent banner behavior
  - [ ] Recorded demo video and verified all manual test cases

---

## Testing

```bash
# Run backend + frontend unit tests
make test

# Backend lint, format, typecheck, and pytest with coverage
cd backend && ../.venv/bin/ruff check . && ../.venv/bin/mypy healthtrack scripts && ../.venv/bin/pytest

# Frontend lint, typecheck, prettier, and Vitest
cd frontend && npm run lint && npm run typecheck && npm run format:check && npm test -- --run

# Playwright E2E (against running app on http://localhost:8000)
cd frontend && PLAYWRIGHT_BASE_URL=http://localhost:8000 npm run test:e2e
```

- **Backend (`pytest`):** 35 tests passing, **93% code coverage**.
- **Frontend (`vitest`):** 4 test files, 5 tests passing.
- **E2E (`playwright`):** 3 end-to-end specs covering empty validation, prediction + save + saved page delete, and mocked 503 failure.

---

## Disclaimer

HealthTrack AI is **not medical advice**, not a medical device, and not intended for diagnosis, triage, or treatment. If you experience severe or emergency symptoms (such as chest pain, difficulty breathing, sudden one-sided weakness, loss of consciousness, or severe headache with vomiting), seek urgent medical care immediately.
