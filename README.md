# SolarGuard AI

**SolarGuard AI** is an intelligent solar power prediction and performance monitoring platform built around **Simple and Multiple Linear Regression** for an academic Introduction to Problem Solving (IPS) engineering project.

> **Current Stage**:
> - **Phase 1**: Completed — `v0.1.0`
> - **Phase 2**: Completed — `v0.2.0`
> - **Phase 3**: Completed — `v0.3.0` *(validation complete; `test.csv` reserved)*
> - **Phase 4**: Completed — `v0.4.0` *(potential underperformance monitoring and financial scenarios)*
> - **Phase 5**: Completed — `v0.5.0`
> - **Phase 6**: Completed — `v0.6.0`
> - **Phase 7**: Completed — `v0.7.0`
> - **Phase 8**: Scientific protocol freeze and quality assurance in progress; reserved test evaluation awaiting separate approval
> - **Phase 9**: Independent public synthetic demo prepared for static Netlify deployment; owner publication and browser acceptance pending
>
> **Roadmap**: [docs/ROADMAP.md](docs/ROADMAP.md)  
> **Repository**: https://github.com/sakshammalik260-cse/solarguard-ai

The [deployment guide](docs/DEPLOYMENT.md) describes two editions: a static public demonstration built from independently generated fictional solar records and models, and a protected academic edition with the local Python backend. The public build serves all nine pages through a browser-side adapter for 24 existing API contracts, with a persistent **PUBLIC DEMO — SYNTHETIC DATA** banner. The Netlify build publishes only compiled frontend files and synthetic JSON assets; academic Kaggle records, production models, scientific reports and owner approval records remain local. The academic held-out evaluation remains pending owner approval. Netlify publication and visual browser acceptance are still pending.

---

## Problem Statement

Solar photovoltaic power generation depends on environmental conditions including solar irradiation, ambient temperature, and module temperature. Plant operators can experience reduced AC power output due to environmental variation, dust accumulation, shading, or equipment degradation. SolarGuard AI predicts expected power output from environmental measurements, compares it with observed inverter generation, flags **potential underperformance** via residual analysis, and reports modeled native deficits and explicit hypothetical financial scenarios.

---

## Technology Stack

- **Frontend**: React, TypeScript (strict), Vite, Tailwind CSS, Recharts, Lucide React, Framer Motion, ESLint
- **Backend**: Python 3.14, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings; 24 typed `/api/v1` routes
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
│   │   ├── services/       # Phase 5 read-only analytical orchestration
│   │   ├── repositories/   # Validated local artifact snapshot and caches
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
npm.cmd install
Copy-Item .env.example .env
Set-Location ..
```

> **Note**: Vite loads `VITE_*` variables from `frontend/.env`. Leave `VITE_API_BASE_URL` empty during local development so Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## Running Locally (Windows PowerShell)

Start the **FastAPI backend** in Terminal 1 (from repository root):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Start the **Vite frontend** in Terminal 2 (from repository root):

```powershell
Set-Location frontend
npm.cmd run dev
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

# Phase 3 linear regression training, validation evaluation & figures
.\.venv\Scripts\python.exe scripts\train_models.py
.\.venv\Scripts\python.exe scripts\evaluate_models.py

# Phase 4 validation monitoring, training-only calibration, and labeled scenarios
.\.venv\Scripts\python.exe scripts\run_phase4_monitoring.py

# Backend + preprocessing + ML lint & tests (fixture tests run even without raw Kaggle CSVs)
# Pytest uses isolated temporary directories; the optional cache provider is disabled.
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe

# Frontend lint, TypeScript strict check & production build
Set-Location frontend
npm.cmd run lint
npm.cmd run typecheck
npm.cmd run test
npm.cmd run contract
npm.cmd run build
Set-Location ..
```

---

## Phase 3 Verified Validation Summary (`clip_zero`, Dataset-Native Units)

| Plant | Selected Model | Equation | Overall MAE | Overall RMSE | Overall R² | Daytime (`>=0.01`) RMSE | Daytime (`>=0.01`) R² |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Plant 1 | `M1_plant_1_slr_observed` | `AC_POWER = 7.780675 + 1281.148977 * IRRADIATION` | 25.9861 | 42.3459 | 0.9869 | 58.7637 | 0.9700 |
| Plant 2 | `M3_plant_2_slr_observed` | `AC_POWER = 30.121150 + 911.228014 * IRRADIATION` | 113.0317 | 200.6332 | 0.5983 | 279.2767 | 0.2961 |

- **Scientific notes**: `R²` measures explained variance (not percentage accuracy); `M1` and `M3` have positive intercepts (producing positive predictions at zero irradiation); `R1–R4` operational-reference models carry target-conditioned selection bias; no verified fault labels exist; validation spans 5 days (`2020-06-08`–`2020-06-12`); anomaly detection and financial-loss analytics are deferred to Phase 4.

---

## Phase 4 Monitoring Summary (Validation Only)

The provisional policy uses minimum irradiation `0.05` in dataset-native units, a training-calibrated 5th-percentile reference-residual threshold, and three consecutive eligible observations for a persistent event. Plant 1 uses M1/R1; Plant 2 uses M3/R3. The five-day validation run has `10,010` eligible observations, `427` statistical deviations, `2,143` reference-gap indicators, and `493` zero-output indicators. These overlap: `2,143` unique observations carry at least one signal, `776` carry multiple signals, and `283` persistent records are signal-specific events rather than proven physical incidents.

Trapezoidal integration covers `9,768` of `21,076` expected adjacent inverter intervals (`46.35%` expected-grid coverage; `100%` of pairs with two eligible endpoints). `1,103` unique covered intervals are associated with qualifying persistent events. The modeled total is `167,103.62` **native power-unit-hours**; it is neither measured recoverable energy nor a verified loss. The default financial report contains separate native-only results for both plants with **no kWh or money estimates**. Physical and monetary scenarios require explicit per-plant conversion assumptions and a tariff. See the Phase 4 documents for formulas, hypothetical examples, calibration limitations, and the Plant 2 historical zero-output masking result.

Reproduce the default reports from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase4_monitoring.py
```

Two full runs produced identical hashes for 14 structured outputs and 15 figures. No verified equipment-fault labels exist, and the reserved test partition remains isolated.

## Phase 5 Backend (`v0.5.0`)

The existing FastAPI app now has 18 typed endpoints for readiness, plant and model metadata, predictions, train/validation history, monitoring, interval energy, explicit financial scenarios, simulation, and dataset context. The default financial response remains native-only. Startup verifies the local Phase 2–4 artifact snapshot and loads selected models. If artifacts are missing, health and API docs stay available while readiness and analytics return `503`. API clients cannot access the reserved test partition, specify artifact paths, or trigger training or calibration.

At the Phase 5 milestone, the backend version was `0.5.0`. Historical provenance distinguishes train from validation; interactive requests identify their own inputs and the training partition of the model. See [docs/API.md](docs/API.md) for setup and the endpoint inventory and [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md) for schemas, examples, limits, and scientific interpretation.

## Phase 6 Frontend (`v0.6.0`)

The published React application contains nine responsive routes: Command Center, Plant Explorer, Inverter Explorer, Performance Monitor, Prediction Lab, What-If Simulator, Financial Analytics, Mathematics Lab and Dataset Explorer. Historical views use actual API responses and snapshot provenance. The OLS playground uses labeled illustrative points. Financial output defaults to native-only. See [docs/FRONTEND.md](docs/FRONTEND.md), [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md), and [docs/FRONTEND_API_INTEGRATION.md](docs/FRONTEND_API_INTEGRATION.md).

## Phase 7 Integration (`v0.7.0`)

Six bounded read-only API contracts and linked scientific charts expose historical actual-versus-predicted power, monitoring observations, real regression samples, residuals, calibration summaries and expected-grid availability. The backend implementation version is `0.7.0`; model and monitoring policy versions remain unchanged. See [docs/INTEGRATION.md](docs/INTEGRATION.md) and [docs/SCIENTIFIC_VISUALIZATIONS.md](docs/SCIENTIFIC_VISUALIZATIONS.md).

Closure checks include frontend typechecking, ESLint, Vitest, OpenAPI contract validation, a production build, Ruff, Pytest with trusted local artifacts, and matching SHA-256 fingerprints for four raw datasets, six processed datasets, twelve model artifacts and fourteen Phase 4 reports. The remaining Phase 7 visual and accessibility checks are listed in [docs/INTEGRATION.md](docs/INTEGRATION.md); no new screenshots or complete browser workflow results are claimed.

## Phase 8 Preparation (awaiting reserved-test approval)

The [scientific protocol](docs/SCIENTIFIC_PROTOCOL.md) freezes the published models, coefficients, calibration thresholds, evaluation populations and reporting decisions before any held-out **model or monitoring evaluation**. A pre-existing real-data preprocessing integration test was run during Phase 8 preparation and parsed raw rows from the reserved calendar period; this violates the requested no-parsing gate and is disclosed in the protocol. The guarded [runner](scripts/run_phase8_validation.py) verifies hashes by default and reproduces published validation metrics without opening `test.csv`. Its reserved-test mode has not been executed and requires separate owner approval. See [docs/VALIDATION.md](docs/VALIDATION.md) and [docs/QUALITY_ASSURANCE.md](docs/QUALITY_ASSURANCE.md). Phase 8 has not been committed, tagged or published.

## Dataset Provenance & Documentation

The project uses the Kaggle *Solar Power Generation Data* dataset placed unmodified under `data/raw/` (142,917 total raw rows; 136,472 matched modeling rows across 34 days).

- [docs/DATASET.md](docs/DATASET.md): Verified schemas, record counts, raw SHA-256 checksums, and Phase 2 audit summary.
- [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md): Column types, native units, scaling uncertainties, and leakage rules.
- [docs/PREPROCESSING.md](docs/PREPROCESSING.md): Timestamp normalization, merge audit, split strategy, and generated artifacts.
- [docs/MODELING.md](docs/MODELING.md): OLS math, feature contracts, model registry, fitted equations, and multicollinearity diagnostics.
- [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md): Validation metrics, clipping policy, selection rationale, and residual analysis.
- [docs/MONITORING.md](docs/MONITORING.md): Phase 4 eligibility, calibration, independent signals, events, and validation findings.
- [docs/ENERGY_ANALYTICS.md](docs/ENERGY_ANALYTICS.md): Gap-safe trapezoidal integration and coverage accounting.
- [docs/FINANCIAL_ANALYTICS.md](docs/FINANCIAL_ANALYTICS.md): Explicit unit assumptions and hypothetical tariff scenarios.
- [docs/API.md](docs/API.md): Phase 5 backend setup, artifacts, endpoints, and verification.
- [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md): HTTP contracts, examples, error codes, and limitations.
- [docs/FRONTEND.md](docs/FRONTEND.md): Phase 6 navigation, architecture, commands, and known limits.
- [docs/INTEGRATION.md](docs/INTEGRATION.md): Phase 7 API, UI and verification workflow.
- [docs/SCIENTIFIC_PROTOCOL.md](docs/SCIENTIFIC_PROTOCOL.md): Frozen pre-evaluation methodology, fingerprints and prior-access disclosure.
- [docs/VALIDATION.md](docs/VALIDATION.md): Guarded Phase 8 evaluation procedure and report contracts.
- [docs/QUALITY_ASSURANCE.md](docs/QUALITY_ASSURANCE.md): Test matrix and remaining browser acceptance.
- [docs/SCIENTIFIC_VISUALIZATIONS.md](docs/SCIENTIFIC_VISUALIZATIONS.md): Sampling, chart populations and interpretation.
- [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md): Industrial visual tokens, components, charts, and accessibility.
- [docs/FRONTEND_API_INTEGRATION.md](docs/FRONTEND_API_INTEGRATION.md): Frontend request contracts and provenance handling.
