# SolarGuard AI — System Architecture

Phase 9 has two isolated artifact profiles. The public `demo` image generates fictional Aster/Boreal records, fits separate models and calibrates separate monitoring reports during its Docker build, then copies only its synthetic 37-file runtime bundle into the final image. The protected `deployment` profile is a local-only read-only mount of approved academic train/validation artifacts. The root `.dockerignore` excludes original datasets, academic models/reports and owner approvals. FastAPI serves the compiled React application and 24 API routes on one origin with edition provenance, a persistent public-demo banner and deep-link fallback. See [DEPLOYMENT.md](DEPLOYMENT.md).

Phase 8 preparation adds `ml/validation/` for the frozen pre-test protocol and report logic, plus a guarded local CLI at `scripts/run_phase8_validation.py`. These components are separate from public FastAPI routes and cannot make reserved observations accessible through `/api/v1`. The CLI defaults to metadata and byte-hash verification; its reserved-test branch requires a separate owner approval record. See [SCIENTIFIC_PROTOCOL.md](SCIENTIFIC_PROTOCOL.md) and [VALIDATION.md](VALIDATION.md).

Phase 7 adds `backend/app/services/diagnostics.py` for bounded read-only projections of the validated artifact repository. Pydantic schemas define the six responses; `frontend/src/components/diagnostics.tsx` consumes them through the existing typed client and keyed cancellation hook. Snapshot identity is checked before combining page data. Production coefficients, monitoring policy and artifact files remain unchanged. See [INTEGRATION.md](INTEGRATION.md).

## 1. Architectural Overview

SolarGuard AI uses a clean modular monorepo separating the **React + TypeScript frontend**, **FastAPI backend**, and **Scikit-learn machine learning pipeline**, with a shared local `data/` and `models/` filesystem boundary.

```text
solar panel/
├── frontend/               # React + TypeScript + Vite + Tailwind CSS UI
├── backend/                # FastAPI HTTP API, Pydantic v2 schemas, service layer
│   ├── app/
│   │   ├── api/v1/         # Versioned API endpoints (/api/v1/health, ...)
│   │   ├── core/           # Environment settings & configuration
│   │   ├── schemas/        # Typed Pydantic response/request contracts
│   │   ├── services/       # Domain & ML inference orchestration (Phases 4-5)
│   │   └── main.py         # FastAPI app factory & CORS middleware
│   └── tests/              # Backend API & contract tests (Pytest)
├── ml/                     # Reproducible ML modules (Phases 2-4)
│   ├── preprocessing/      # Raw CSV validation, timestamp normalization, joins
│   ├── training/           # Simple & Multiple Linear Regression training
│   ├── evaluation/         # Metrics (MAE, MSE, RMSE, R²), residual diagnostics
│   └── inference/          # Model loading & prediction utilities
├── data/
│   ├── raw/                # Immutable Kaggle CSV source files (untracked in Git)
│   └── processed/          # Validated/joined intermediate datasets (Phase 2+)
├── models/                 # Serialized Joblib regression models & metadata (Phase 3+)
├── notebooks/              # Exploratory analysis notebooks (Phase 2+)
├── reports/                # Generated figures & evaluation reports (Phase 2+)
├── scripts/                # Reproducible CLI utilities (Phase 2+)
├── tests/                  # Cross-module & ML pipeline tests (Phase 2+)
└── docs/                   # Architecture, dataset, and roadmap documentation
```

---

## 2. Backend Architecture (FastAPI)

- **App Factory (`backend/app/main.py`)**: Instantiates FastAPI with explicit OpenAPI paths (`/api/docs`, `/api/redoc`, `/api/openapi.json`) and restricted CORS middleware.
- **Versioned Routing (`backend/app/api/v1/`)**: All endpoints live under `/api/v1/...`, beginning with `GET /api/v1/health` in Phase 1.
- **Typed Schemas (`backend/app/schemas/`)**: Pydantic v2 models enforce strict input/output contracts and UTC ISO-8601 timestamps (`datetime.now(UTC)`).
- **Settings (`backend/app/core/config.py`)**: `pydantic-settings` reads configuration from environment variables and root `.env` (`APP_NAME`, `APP_ENV`, `APP_VERSION`, `BACKEND_HOST`, `BACKEND_PORT`, `CORS_ORIGINS`).
- **Scope Guardrail**: No database, authentication layer, or paid external API is introduced during initial phases.

### Phase 5 Analytical Service Boundary (`v0.5.0`)

The `/api/v1` router exposes 24 typed endpoints. HTTP handlers in `backend/app/api/v1/` delegate to `backend/app/services/analytics.py` and `backend/app/services/diagnostics.py`; `backend/app/schemas/api.py` defines strict Pydantic request and response models; `backend/app/repositories/artifacts.py` owns trusted local file access, SHA-256 checks, version/schema reconciliation, the immutable snapshot ID, and bounded locked caches. Domain errors map to stable public envelopes in the app factory. Synchronous handlers keep Pandas and Scikit-learn work off the asynchronous event loop. The app lifespan establishes readiness after validating artifacts and loading M1/R1/M3/R3; health and OpenAPI remain available during degradation.

Historical reads use only `train.csv` and `validation.csv`, with plant-clock naive timestamps and a hard reserved-test boundary. Monitoring reads use the reviewed Phase 4 validation snapshot; requests do not recalibrate thresholds. The energy route filters fully contained interval-ledger records and recomputes endpoint eligibility from observation evidence. Financial routes use server-side native deficits and require explicit per-plant conversions for physical results. See [API.md](API.md) and [API_CONTRACTS.md](API_CONTRACTS.md) for startup, artifacts, and HTTP contracts.

Provenance separates the source partition of historical or validation analytics from the training partition of regression models. Interactive predictions and simulations identify their client-supplied inputs; model metadata identifies training and validation evaluation separately. History windows cannot span both partitions in one response.

---

## 3. Frontend Architecture (React + TypeScript + Vite)

- **Strict TypeScript**: Project-referenced configuration (`tsconfig.json` -> `tsconfig.app.json` + `tsconfig.node.json`) with `strict: true`, `noUnusedLocals`, and `noUnusedParameters`, verified via `tsc -b`.
- **Vite Development Proxy (`frontend/vite.config.ts`)**: Local dev requests to `/api/*` on `http://127.0.0.1:5173` are proxied to `http://127.0.0.1:8000`, keeping browser requests same-origin during development while preserving explicit CORS allowlists on the backend.
- **Environment Variable Boundary**: Vite loads `VITE_*` variables from `frontend/.env` (template: `frontend/.env.example`), separate from the backend's root `.env`.
- **Typed API Client (`frontend/src/services/`)**: Centralized `apiGet<T>` wrapper handles base URL resolution (`VITE_API_BASE_URL`), error normalization (`ApiError`), and `AbortSignal` cancellation.

---

## 4. Design System — Solar Intelligence Command Center

Defined via Tailwind CSS `@theme` tokens in `frontend/src/index.css`:

| Token | Hex | Role |
| :--- | :--- | :--- |
| `--color-bg-primary` | `#080D12` | Primary application canvas |
| `--color-bg-secondary` | `#101820` | Header, footer, nested surfaces |
| `--color-bg-card` | `#15202B` | Elevated card containers |
| `--color-solar-amber` | `#FFB020` | Primary brand accent, focus ring |
| `--color-perf-green` | `#22C55E` | Healthy / nominal status indicator |
| `--color-alert-red` | `#EF4444` | Error / underperformance alert indicator |
| `--color-text-primary` | `#F5F7FA` | Primary readable text |
| `--color-text-secondary` | `#94A3B8` | Supporting labels and metadata |

---

## 5. Planned ML Pipeline Boundaries (Phases 2–4)

- **Algorithm**: Simple Linear Regression (`AC_POWER ~ IRRADIATION`) and Multiple Linear Regression (`AC_POWER ~ IRRADIATION + AMBIENT_TEMPERATURE + MODULE_TEMPERATURE`).
- **Anti-Leakage Design**: Chronological splits grouped by `DATE_TIME` so all inverter rows sharing a timestamp stay in the same split; transformers fitted exclusively on training splits.
- **Domain Integrity**: Residual deviations flag *potential underperformance* rather than confirmed faults; power-to-energy and financial conversions use explicit interval durations and stated tariffs.
