# Public demo and local academic editions

SolarGuard AI has two explicitly separate artifact profiles. The **public demo** uses independently generated fictional data and independently fitted regression models. The **academic edition** uses the protected Kaggle-derived local artifacts and remains local only. The Phase 8 held-out academic evaluation is pending owner approval; this deployment does not run it.

| Edition | Artifact profile | Runtime source | Distribution |
| --- | --- | --- | --- |
| Public demo | `demo` | 37 synthetic runtime files generated during Docker build | Publishable as a clearly labeled illustration |
| Academic local | `deployment` | 37 protected train/validation runtime files in an ignored local bind mount | Local academic demonstration only; do not upload |

The original dataset metadata says "Data files © Original Authors" and no separate redistribution permission has been supplied. Never upload raw/processed original records, production model artifacts, data-derived Phase 3/4 reports, owner approval records, or Phase 8 outputs. The independently generated demo does not establish any real plant performance, fault, recovered energy or verified financial loss.

## Synthetic generation

`scripts/build_public_demo.py` uses fixed seed `26013` and original fictional equations. It creates Aster and Boreal, each with four fictional inverters, over a fictional plant-clock calendar from 15 May through 17 June 2020. The training window is 15 May to 8 June; validation is 8–13 June; the remaining synthetic period is reserved and omitted from the runtime image. Irradiation follows a daylight curve; temperature, AC/DC response and measurement noise use independently chosen parameters. Weather and generation observations are sometimes absent. Two inverters have illustrative daytime shading/zero-output intervals. The script runs the existing preprocessing, training, validation and Phase 4 analytical pipelines in an isolated tree and packages only train/validation runtime files. It never reads the academic dataset or copies academic coefficients, thresholds, models or reports. Monitoring remains a provisional model-relative signal policy. Financial output is native-only unless a visitor supplies explicit plant-specific conversions and compatible tariffs/currencies.

The API reports `edition: synthetic_demo`, `demo-` snapshot IDs, `DEMO_` model IDs, `demo-` model/policy versions, fictional plant labels and synthetic source text. The compiled frontend displays a persistent **PUBLIC DEMO — SYNTHETIC SOLAR DATA** banner across all nine pages. The two editions use distinct build profiles; startup rejects a declared `APP_EDITION` that disagrees with `ARTIFACT_PROFILE`, and there is no artifact fallback between bundles.

For a local reproducibility check (PowerShell 5.1+), choose new paths because the script refuses overwrites:

```powershell
.\.venv\Scripts\python.exe scripts\build_public_demo.py --work deployment\public_demo\work --output deployment\public_demo\artifacts
.\.venv\Scripts\python.exe scripts\build_public_demo.py --work deployment\public_demo_repro\work --output deployment\public_demo_repro\artifacts
```

Compare the `file_sha256` maps in the two `deployment_manifest.json` files. In this workspace, all 37 file hashes and the full manifest matched on two independent builds. Generated paths are ignored by Git and excluded from the Docker context.

To run the public edition locally from the repository root with the compiled frontend:

```powershell
Set-Location frontend
$env:VITE_PUBLIC_DEMO='1'
npm.cmd run build
if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed' }
Set-Location ..
$env:APP_ENV='production'
$env:APP_EDITION='public_demo'
$env:APP_VERSION='1.0.0-rc.1-demo'
$env:ARTIFACT_PROFILE='demo'
$env:ARTIFACT_ROOT=(Resolve-Path deployment\public_demo\artifacts).Path
$env:FRONTEND_DIST=(Resolve-Path frontend\dist).Path
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 10000 --workers 1
```

Open `http://127.0.0.1:10000/`. The health endpoint should report `1.0.0-rc.1-demo`, readiness should be 200, and analytics should declare `edition: synthetic_demo`. Use a fresh shell for the academic edition so these environment overrides do not persist.


## Docker and Render

The root `Dockerfile` has a `public-demo` final stage. Render builds directly from this GitHub repository. A Node stage compiles the demo frontend; a Python stage resolves Linux wheels; the demo build stage generates the 37 synthetic files; the final image copies only those synthetic files and production source. `.dockerignore` starts with `**` and allowlists only backend/ML/frontend source, runtime requirements, demo generator and the startup script. It excludes academic datasets, models, reports, scientific protocols, approval records, secrets and local bundles from the build context. The service runs as nonroot UID 10001 with one Uvicorn worker, bounded caches and request bodies, same-origin frontend/API, deep-link fallback, and readiness at `/api/v1/readiness`. `PORT` is supplied by the host and defaults locally to 10000. The demo bundle is about 7.1 MB before image compression.

In Render: **New → Web Service → Git Provider → this repository**. Select branch `main`, **Language: Docker**, root directory `.` (repository root), Dockerfile path `./Dockerfile`, Docker context `.`. Leave Docker Command empty so the image `CMD` runs `start.py`. Set health check path `/api/v1/readiness`, one instance, and initially select the `free` compute plan for a smoke deployment (512 MB RAM). If readiness fails from memory pressure, use the `1c-2g` plan; the `0.5c-512mb` paid plan has the same 512 MB RAM limit. Record actual peak memory before choosing a lasting plan. Set these environment variables:

```text
APP_ENV=production
APP_EDITION=public_demo
ARTIFACT_PROFILE=demo
ARTIFACT_ROOT=/app/artifacts
FRONTEND_DIST=/app/frontend/dist
APP_VERSION=1.0.0-rc.1-demo
```

Do not set `PORT` unless Render instructs you to; the entrypoint reads the host-provided value. The Dockerfile already sets the same defaults and builds the UI with `VITE_PUBLIC_DEMO=1`; Render variables make the intended edition explicit. Do not attach any academic artifact disk or set `ARTIFACT_PROFILE=deployment` for the public service. Local Docker is unavailable, so 512 MB container fit and Linux startup are unverified. Render supports Docker builds from a linked Git repository and honors `.dockerignore` ([Docker documentation](https://render.com/docs/docker), [web services](https://render.com/docs/web-services)).

After the owner commits and pushes the release candidate, deploy and verify HTTPS `/api/v1/readiness`, `/api/openapi.json`, all nine deep links, all 24 API operations, prediction, monitoring, native-only financial defaults, and a reserved-window 403. Confirm the banner and fictional labels in a browser. Capture build logs, image size, startup time and peak memory; adjust compute plan if necessary. No Render service or URL has yet been created.

Browser acceptance checklist for the owner (use an authorized session focused on the local or deployed application):

1. Open Command Center, Plant Explorer and Inverter Explorer. Confirm the persistent synthetic banner, fictional labels, four inverters per plant, missing-data gaps and zero-output markers.
2. Open Performance Monitor. Confirm potential-underperformance wording, overlapping-signal counts, validation-only windows and event details.
3. Open Prediction Lab and What-If Simulator. Confirm `DEMO_` models, bounded inputs and raw-versus-clipped predictions; no future-forecast or causal claim.
4. Open Financial Analytics. Confirm null physical/money defaults, plant-specific assumptions and no combined financial result unless both assumptions are compatible.
5. Open Mathematics Lab and Dataset Explorer. Confirm computed demo metrics, synthetic provenance, training/validation partition labels and fictional calendar.
6. Check mobile/desktop layout, keyboard navigation, browser back/deep links, API disconnect/retry and visible error states. Record screenshots and actual results; this checklist is not yet an observed visual pass.


## Local academic edition

The approved production models and reports stay on the owner's machine. `scripts/package_deployment_artifacts.py` verifies the reviewed Phase 8 protocol, protected fingerprints and 37-file inventory before making an ignored local-only bundle. The machine-readable Phase 8 protocol and fingerprint are owner-retained local files, excluded from the public release candidate; local academic packaging requires those files. It does not run the Phase 8 held-out evaluation. The `deployment` profile validates hashes and rejects raw, merged and reserved-partition data. To build the local academic image, explicitly choose the `runtime` target and disable the demo UI banner:

```powershell
docker build --target runtime --build-arg VITE_PUBLIC_DEMO=0 -t solarguard-ai:academic-local .
docker run --rm --publish 10000:10000 --mount "type=bind,source=$((Resolve-Path deployment\artifacts).Path),target=/app/artifacts,readonly" solarguard-ai:academic-local
```

Docker is not installed in this workspace; these commands have not been executed. The local Python/Uvicorn application can serve either edition by setting `ARTIFACT_PROFILE`, `ARTIFACT_ROOT`, `FRONTEND_DIST` and using a matching compiled frontend. Academic artifacts must never enter the public build context or any cloud image.

## Remaining limits

Demo solar relationships are illustrative, monitoring thresholds are provisional, and no equipment faults or financial losses are confirmed. The five-day validation window cannot establish seasonal generalization. Native power units and physical conversions are unverified. Docker image size, Linux startup, container memory, Render build, HTTPS/browser acceptance and public endpoint behavior remain to be measured after publication.
