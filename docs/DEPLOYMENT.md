# Static public demo and local academic edition

SolarGuard AI has two separate editions. The **public edition** is a static React site that reads only independently generated synthetic JSON and calculates demonstration results in the browser. The **academic edition** uses the local FastAPI service and protected Kaggle-derived artifacts. The editions are selected at frontend build time; there is no runtime fallback to academic artifacts.

| Edition | Frontend command | Data and calculations | Distribution |
| --- | --- | --- | --- |
| Public static demo | `npm.cmd run build:static` | Allowlisted synthetic JSON and TypeScript adapter | Netlify static site |
| Academic local | `npm.cmd run build` | Local Python FastAPI and protected artifacts | Local academic demonstration only |

The original Kaggle dataset metadata says “Data files © Original Authors,” and no separate redistribution permission was supplied. Never upload original raw or processed rows, production model artifacts, academic analytical reports, Phase 8 owner approval records, or reserved test observations. The public site does not contain a live API or claim actual plant performance.

## Synthetic source and export

`scripts/build_public_demo.py` creates two fictional plants (Aster and Boreal), four fictional inverters per plant, irradiation and temperatures with a day/night cycle, AC/DC response, measurement noise, missing observations and illustrative underperformance. It uses fixed seed `26013` and independently chosen equations. The existing scientific pipeline fits separate demo regression models and calibrates separate provisional thresholds. The generated 37-file runtime bundle stays under ignored `deployment/public_demo/artifacts/`, outside the public build. It does not read or replace academic observations, coefficients, thresholds, models or reports.

`scripts/export_static_demo.py` validates the bundle's synthetic profile and emits only allowlisted train/validation projections, monitoring observations, availability slots, interval ledger, events and catalog/model metadata. The eight JSON files under `frontend/public/demo-static/` total about 3.9 MB before HTTP compression. The manifest records seed, source synthetic manifest hash, asset SHA-256 hashes and excluded reserved partition. The source bundle is ignored by Git; the eight exported JSON files are intended for publication.

To regenerate from a fresh synthetic source on Windows PowerShell 5.1+:

```powershell
.\.venv\Scripts\python.exe scripts\build_public_demo.py --work deployment\public_demo\work --output deployment\public_demo\artifacts
.\.venv\Scripts\python.exe scripts\export_static_demo.py --source deployment\public_demo\artifacts --output frontend\public\demo-static
```

Both generators refuse to overwrite a nonempty output directory. Use fresh paths for reproducibility checks. `scripts/export_static_demo_reference.py` captures synthetic Python response fixtures for the TypeScript parity suite. No academic source or Phase 8 held-out evaluation is used in either export.

## Browser behavior

`frontend/src/services/apiClient.ts` switches at build time when `VITE_STATIC_DEMO=1`; the static build script also sets `VITE_PUBLIC_DEMO=1`. The browser adapter reads synthetic assets lazily and implements the existing 24 frontend operation paths. It handles chronological train/validation windows, filters, pagination, deterministic samples, matched actual/predicted populations, availability, monitoring, energy integration and provenance. Simple and multiple linear regression use independently fitted synthetic model coefficients, with raw and clipped predictions distinct. What-if responses are model comparisons, not causal effects or future forecasts.

The persistent banner reads **PUBLIC DEMO — SYNTHETIC SOLAR DATA** alongside a browser-local calculation notice. The top bar identifies **Browser demo** and **Local JSON ready**, without claiming a FastAPI connection. In `netlify.toml`, `/demo-static/*`, `/*.json`, and `/assets/*` return `404.html` with HTTP `404` when missing (instead of falling through to the `/* -> /index.html` SPA rewrite). `DEMO_` model IDs and `demo-` version/snapshot IDs distinguish synthetic evaluation from academic results. Financial responses are native-only by default. Physical energy and monetary estimates require explicit hypothetical conversion and tariff inputs; a combined estimate requires compatible assumptions for both plants. Monitoring alerts indicate potential underperformance, never confirmed faults.

The static JSON files are public downloads. Do not add protected data to `frontend/public/`, `frontend/src/`, tests, fixtures or any tracked frontend path.

## Netlify publication

The root `netlify.toml` sets base directory `frontend`, build command `npm run build:static`, publish directory `dist`, Node version `22`, and an SPA fallback from `/*` to `/index.html`. Create a Netlify site from the GitHub repository after owner review and publication. Select branch `main` and leave environment overrides empty unless Netlify requires them. No Python runtime, Docker, Render, Railway, GHCR, database or API keys are needed. Do not set `VITE_API_BASE_URL` for the static build.

Local preview, with no Python backend running:

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build:static
npm.cmd run preview -- --host 127.0.0.1 --port 4173
```

Open `http://127.0.0.1:4173/` and the eight deep links `/plants`, `/inverters`, `/monitoring`, `/prediction`, `/simulator`, `/financial`, `/mathematics`, `/dataset`. On Netlify, check the same routes by direct URL and reload, asset loading, banner, fictional labels, prediction, monitoring and native-only financial defaults. Confirm no browser request targets `/api/v1` and no live-backend status is claimed. The browser adapter rejects reserved-window requests with its documented error contract. Capture mobile/desktop screenshots and keyboard/accessibility results during owner browser acceptance.

## Local academic edition

Keep the existing Python backend and academic frontend workflow for local use. Build with `npm.cmd run build` (or use `npm.cmd run dev` with the Vite proxy), with `VITE_STATIC_DEMO=0` and `VITE_PUBLIC_DEMO=0`. Run FastAPI with the protected local artifact profile. No protected files are included in the public JSON export or Netlify publish directory. The existing Docker configuration remains for local legacy use; Netlify does not use it.

## Limits and verification status

The fictional five-day validation window cannot establish seasonal generalization. Synthetic model metrics are computed from synthetic observations and are not academic findings. Monitoring policy remains provisional; native power scales and physical conversions are unverified. No equipment fault, recovered energy or financial loss is confirmed. The Phase 8 academic held-out evaluation remains pending separate owner approval and has not been run. Netlify deployment, HTTPS behavior and full visual browser acceptance require owner verification after publication.
