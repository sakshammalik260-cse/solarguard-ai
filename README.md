# SolarGuard AI

**SolarGuard AI** is an intelligent solar power prediction and performance monitoring platform built around **Simple and Multiple Linear Regression** for an academic Introduction to Problem Solving (IPS) engineering project.

> **Current Stage**:
> - **Phase 1**: Completed — `v0.1.0`
> - **Phase 2**: Completed — `v0.2.0`
> - **Phase 3**: Next — Linear Regression Model Development *(no models trained yet)*
>
> **Roadmap**: [docs/ROADMAP.md](docs/ROADMAP.md)  
> **Repository**: https://github.com/sakshammalik260-cse/solarguard-ai

---

## Problem Statement

Solar photovoltaic power generation depends on environmental conditions including solar irradiation, ambient temperature, and module temperature. Plant operators can experience reduced AC power output due to environmental variation, dust accumulation, shading, or equipment degradation. SolarGuard AI predicts expected power output from environmental measurements, compares it with observed inverter generation, flags **potential underperformance** via residual analysis, and estimates associated energy and financial losses.

---

## Technology Stack

- **Frontend**: React, TypeScript (strict), Vite, Tailwind CSS, Recharts, Lucide React, Framer Motion, ESLint
- **Backend**: Python 3.14, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings
- **Machine Learning (Phases 2–4)**: Pandas, NumPy, Scikit-learn, Joblib, Matplotlib, Seaborn
- **Testing & Linting**: Pytest, Ruff, ESLint

---

## Repository Structure

```text
solar panel/
├── frontend/               # React + TypeScript + Vite application
├── backend/                # FastAPI application and API tests
│   ├── app/
│   │   ├── api/v1/         # Versioned HTTP endpoints (/api/v1/health)
│   │   ├── core/           # Environment settings
│   │   ├── schemas/        # Pydantic v2 response contracts
│   │   ├── services/       # Domain services (Phases 4-5)
│   │   └── main.py         # FastAPI app entrypoint & CORS config
│   ├── tests/              # Backend smoke & unit tests
│   ├── requirements.txt    # Direct Python dependencies
│   └── requirements-lock.txt # Pinned environment lockfile
├── ml/                     # Preprocessing, training, evaluation, inference (Phases 2-4)
├── data/
│   ├── raw/                # Immutable Kaggle CSV files (untracked in Git)
│   └── processed/          # Derived intermediate datasets (Phase 2+)
├── models/                 # Trained model artifacts (Phase 3+)
├── notebooks/              # EDA & experimentation notebooks (Phase 2+)
├── reports/                # Generated evaluation figures & reports (Phase 2+)
├── scripts/                # Reproducible CLI scripts (Phase 2+)
├── tests/                  # Cross-module & ML tests (Phase 2+)
├── docs/                   # ARCHITECTURE.md, DATASET.md, ROADMAP.md
├── .env.example            # Backend environment template
├── AGENTS.md               # Engineering & ML integrity guidelines
└── pyproject.toml          # Ruff and Pytest configuration
```

---

## Local Setup (Windows PowerShell)

### 1. Prerequisites

- Python 3.14+ (or 3.12+)
- Node.js 20+ and npm
- Git

### 2. Python Virtual Environment & Backend Dependencies

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r backend\requirements.txt
```

Optional environment file (defaults work out of the box for local development):

```powershell
Copy-Item .env.example .env
```

### 3. Frontend Dependencies

From the repository root:

```powershell
Set-Location frontend
npm install
Copy-Item .env.example .env
Set-Location ..
```

> **Note**: Vite loads `VITE_*` variables from `frontend/.env`. Leave `VITE_API_BASE_URL` empty during local development so Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## Running Locally (Windows PowerShell)

Start the **FastAPI backend** in Terminal 1 (from repository root):

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Start the **Vite frontend** in Terminal 2 (from repository root):

```powershell
Set-Location frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser.

- Backend API docs: `http://127.0.0.1:8000/api/docs`
- Direct health endpoint: `http://127.0.0.1:8000/api/v1/health`
- Proxied health endpoint via Vite: `http://127.0.0.1:5173/api/v1/health`

---

## Verification Commands (Windows PowerShell)

Run from repository root:

```powershell
# Phase 2 data preprocessing & EDA generation
.\.venv\Scripts\python.exe scripts\run_phase2_preprocessing.py

# Backend + preprocessing lint & tests (fixture tests run even without raw Kaggle CSVs)
# Note: pyproject.toml uses a fixed --basetemp=.pytest_cache/basetemp; pass a unique --basetemp if running concurrent sessions
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe

# Frontend lint, TypeScript strict check & production build
Set-Location frontend
npm run lint
npm run typecheck
npm run build
Set-Location ..
```

---

## Dataset Provenance & Documentation

The project uses the Kaggle *Solar Power Generation Data* dataset placed unmodified under `data/raw/` (142,917 total raw rows; 136,472 matched modeling rows across 34 days).

- [docs/DATASET.md](docs/DATASET.md): Verified schemas, record counts, raw SHA-256 checksums, and Phase 2 audit summary.
- [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md): Column types, native units, scaling uncertainties, and leakage rules.
- [docs/PREPROCESSING.md](docs/PREPROCESSING.md): Timestamp normalization, merge audit, split strategy, and generated artifacts.
