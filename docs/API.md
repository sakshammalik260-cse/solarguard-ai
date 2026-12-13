# Phase 7 analytical API (`v0.7.0` published)

The FastAPI service exposes 24 `/api/v1` contracts in two explicitly isolated editions. The academic `local`/`deployment` profiles expose reviewed Phase 3/4 artifacts only on the owner machine; bind local development to `127.0.0.1`. The public `demo` profile uses independently generated fictional data, fitted models and validation monitoring, with no academic artifact fallback. The public edition has no user accounts or private data entry; it is illustrative, not a live plant service.

Phase 8 preparation leaves the academic 24 routes and version `0.7.0` unchanged. The public demo uses the same 24 contracts and `APP_VERSION=1.0.0-rc.1-demo`. Reserved test evaluation, if separately approved, runs only through the isolated local CLI described in [VALIDATION.md](VALIDATION.md); no test observation is served by this API.

## Start and prepare artifacts

From the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open `/api/docs` for Swagger UI, `/api/redoc` for ReDoc, and `/api/openapi.json` for the TypeScript contract. Health is `/api/v1/health`; readiness is `/api/v1/readiness`. The existing Vite `/api` proxy remains usable.

Export the live, versioned OpenAPI document after starting the backend:

```powershell
Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:8000/api/openapi.json -OutFile "$env:TEMP\solarguard-openapi-v0.7.0.json"
```

The local frontend uses `/api/v1` through Vite's `/api` proxy. See [API_CONTRACTS.md](API_CONTRACTS.md) for request and response schemas, pagination, errors, availability, timestamps, model and signal identifiers, provenance, and native-only financial defaults.

The generated artifacts are excluded from Git. A fresh checkout requires the trusted, unmodified Kaggle source files under `data/raw/`, then an explicit offline run of the existing Phase 2 preprocessing, Phase 3 training and evaluation, and Phase 4 monitoring scripts. Do this only under maintainer control and verify the resulting SHA-256 manifests before starting the API. A deployed artifact bundle may instead be supplied through `ARTIFACT_ROOT`, an **absolute** server-side directory containing `data/`, `models/`, and `reports/`. API clients cannot choose paths or upload models. Joblib files must come from a trusted local preparation process: matching a local registry checksum alone does not establish source trust.

The backend reads root `.env` using the location of its code, independently of the shell's current directory. `.env.example` lists local defaults. `MAX_REQUEST_BODY_BYTES` defaults to 1,048,576 and applies to streamed POST/PUT/PATCH bodies even without `Content-Length`. The batch limit is 500, page limit is 500, and each analysis query is at most seven days. Requests are handled by synchronous FastAPI route functions so Pandas and inference do not block the event loop.

At startup, the repository verifies processed CSV hashes, all 12 model hashes, Phase 3 metadata, all 14 Phase 4 structured-output hashes, table headers, versions, policy routing, and summary reconciliation. It loads the four selected M1/R1/M3/R3 models and dashboard metadata. Other models and larger tables load lazily under a lock. Lazy loads recheck their startup fingerprints; a changed file invalidates readiness. Cached DataFrames are returned as copies. The snapshot ID in responses identifies the validated artifact set. Health and documentation remain available if validation fails; readiness and analytical endpoints return `503`.

## Endpoint inventory

Phase 7 adds `GET /monitoring/observations`, `GET /monitoring/timeseries`, `GET /models/{model_id}/observations`, `GET /monitoring/residuals`, `GET /monitoring/calibration`, and `GET /monitoring/availability-grid` under the unchanged `/api/v1` prefix. All are bounded, read-only projections of validated local artifacts. See [SCIENTIFIC_VISUALIZATIONS.md](SCIENTIFIC_VISUALIZATIONS.md) for population and aggregation rules.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/v1/health` | Process liveness and UTC server time |
| GET | `/api/v1/readiness` | Analytical artifact readiness |
| GET | `/api/v1/dashboard/overview` | Validation overview and native totals |
| GET | `/api/v1/plants` | Known plant roster |
| GET | `/api/v1/plants/{plant_id}` | Plant metadata |
| GET | `/api/v1/plants/{plant_id}/inverters` | Paginated inverter metadata |
| GET | `/api/v1/models` | Model catalog |
| GET | `/api/v1/models/{model_id}` | Equation, coefficients and validation metrics |
| POST | `/api/v1/predict` | One supported regression prediction |
| POST | `/api/v1/predict/batch` | Up to 500 ordered predictions |
| GET | `/api/v1/generation/timeseries` | Train or validation generation history |
| GET | `/api/v1/monitoring/summary` | Filtered signal counts and denominators |
| GET | `/api/v1/monitoring/events` | Filtered persistent events |
| GET | `/api/v1/monitoring/availability` | Expected-slot and missing-data coverage |
| GET | `/api/v1/analytics/energy` | Fully contained validation interval ledger totals |
| POST | `/api/v1/analytics/financial` | Explicit plant-specific hypothetical scenarios |
| POST | `/api/v1/simulator` | Two supported model responses and their difference |
| GET | `/api/v1/dataset/summary` | Dataset provenance and limitations |
| GET | `/api/v1/monitoring/observations` | Paginated validation observation evidence |
| GET | `/api/v1/monitoring/timeseries` | Matched actual and model-response power |
| GET | `/api/v1/models/{model_id}/observations` | Deterministic measured regression sample |
| GET | `/api/v1/monitoring/residuals` | Bounded signed-residual sample |
| GET | `/api/v1/monitoring/calibration` | Training thresholds and validation sensitivity metadata |
| GET | `/api/v1/monitoring/availability-grid` | Paginated expected-slot status |

Detailed fields, filters, examples, and errors are in [API_CONTRACTS.md](API_CONTRACTS.md). All analytical responses are Pydantic models and contain artifact provenance. The default dashboard and financial scenario emit **native power-unit-hours only**. No route exposes reserved test observations.

## Verification

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest backend\tests\test_api_fixtures.py -q
$env:SOLARGUARD_PHASE5_REAL_TEST='1'
.\.venv\Scripts\python.exe -m pytest backend\tests\test_api_real.py -q
Remove-Item Env:SOLARGUARD_PHASE5_REAL_TEST
```

Pytest now uses its own isolated temporary directories and disables the optional cache provider. This avoids the fixed `.pytest_cache/basetemp` collision seen on this Windows/OneDrive workspace. The dependency stack currently emits a Starlette/httpx test-client deprecation warning.

## Local performance observation

Measured on Windows 11, Python 3.14.7, with the existing local artifacts and in-process FastAPI TestClient. Startup validation used three independent repositories; endpoint medians used 20 warm predictions or seven calls for other endpoints. These are local observations, not public-service latency guarantees.

| Operation | Median milliseconds |
| --- | ---: |
| Artifact validation at startup | 294.09 (3 runs) |
| App lifespan entry | 284.99 (one run) |
| Cold comparison-model load | 5.00 (one run) |
| Warm single prediction | 8.97 |
| Batch prediction, 100 rows | 9.08 |
| Dashboard overview | 404.22 |
| Hourly historical time series | 50.50 |
| 50 monitoring events | 303.57 |
| Default native financial scenario | 409.20 |

Dashboard and financial calls currently recompute validated interval summaries from DataFrame copies; the event response derives inspection guidance from matching observations. These operations are candidates for bounded summary caching if measured usage shows a need.

Complete process startup, including Python imports, and actual HTTP server latency were not separately benchmarked. The lifespan measurement above includes artifact validation and selected-model loading after imports.

## Scientific boundaries

The approved monitoring policy is provisional: irradiation cutoff 0.05, lower-tail quantile 0.05, persistence of three consecutive observations. Signals indicate **potential underperformance**, not confirmed faults. The five-day validation window does not establish seasonal performance. Operational-reference models are affected by target-conditioned selection. `AC_POWER` physical units and tariffs are unverified. Native deficit totals are modeled reference gaps, not measured recoverable energy or verified losses. Physical and monetary amounts require explicit plant-specific assumptions. The simulator expresses fitted regression associations, not causal effects or guaranteed future generation.

## Public demo contract

Set `APP_EDITION=public_demo` and `ARTIFACT_PROFILE=demo` with the generated `deployment/public_demo/artifacts` bundle and compile the frontend with `VITE_PUBLIC_DEMO=1`. Every analytical `artifact_provenance` includes `edition: synthetic_demo` and a `demo-` snapshot ID; academic responses use `edition: academic`. Demo model identifiers are prefixed `DEMO_` and are the only accepted model IDs in that profile. Model and provisional policy versions are prefixed `demo-`; these identify independently generated fit/calibration artifacts even though the same pipeline code is reused. Plant IDs are internal routing keys, while labels name fictional Aster and Boreal. Dataset source and scientific limitations identify synthetic generation. The synthetic plant-clock calendar is 15 May to 17 June 2020; only training (15 May to 8 June) and validation (8 to 13 June) are served. The synthetic reserved period is excluded from the runtime bundle. Academic source partitions and pending held-out evaluation are unchanged.

Demo default financial responses are native-only; physical kWh and monetary values require explicit, hypothetical plant-specific conversion and tariff inputs. Monitoring remains provisional and does not prove a fault. See [DEPLOYMENT.md](DEPLOYMENT.md) for the two-edition build.
