# Phase 7 integration (implementation awaiting review)

The published nine-page React shell remains intact. Six bounded read-only routes under `/api/v1` add scientific views from validated Phase 2–4 artifacts. `backend/app/services/diagnostics.py` holds the projection logic, `backend/app/schemas/api.py` defines strict Pydantic responses, and `frontend/src/components/diagnostics.tsx` owns shared charts. The existing `ArtifactRepository` checks hashes and snapshot identity before serving data. No route accepts an artifact path, model upload, training request, or test partition.

| Route | Main contract | Bounds |
| --- | --- | --- |
| `GET /monitoring/observations` | Filtered original validation observation rows and signals | 1–500 per page, offset, validation window ≤7 days |
| `GET /monitoring/timeseries` | Actual, observed-model and operational-reference power on matched rows | 15-minute/hour/day, 1–500 buckets per page |
| `GET /models/{model_id}/observations` | Deterministic measured regression sample | Train or validation, 1–500 points |
| `GET /monitoring/residuals` | Deterministic observed or reference residual sample | 1–500 points, validation window and irradiation bounds |
| `GET /monitoring/calibration` | Training-only threshold bins, folds and all-plant sensitivity summaries | Plant filter for threshold bins |
| `GET /monitoring/availability-grid` | Expected-slot data status and monitoring status | 1–500 rows per page, validation window ≤7 days |

The first 18 API routes retain their paths and contracts. API implementation version is `0.7.0`; production model `0.3.0` and provisional monitoring policy `0.4.0` are unchanged. The reproducible OpenAPI check runs `npm.cmd run contract` from `frontend/`. Start the backend with the README PowerShell command, then run the Vite frontend with `npm.cmd run dev`. The UI uses the existing `/api` proxy and central typed client.

Command, Plant, Inverter and Monitoring views show matched historical power. Mathematics Lab shows real-data regression and residual samples alongside its separate illustrative OLS playground. Monitoring and Mathematics expose calibration; Inverter and Monitoring show availability classifications. Plant-to-Inverter and Inverter-to-Monitoring links carry plant/inverter IDs in route parameters; event evidence links return to the selected inverter. Resource keys and AbortSignals cancel older filter requests; pages compare snapshot IDs before combining responses and hide stale event details.

Financial Analytics now offers an ordered validation-window selector. Both the native-only result and explicit scenario request use the selected window, and the real-artifact test reconciles its plant native deficit with `/analytics/energy` for that same window. Changing the window cancels a pending scenario result. Native-only and explicit-assumption safeguards remain in force.

### Verification and next gate

Run `npm.cmd run typecheck`, `npm.cmd run lint`, `npm.cmd run test`, `npm.cmd run contract`, and `npm.cmd run build` from `frontend/`; run Ruff and Pytest from the repository root. Set `SOLARGUARD_PHASE5_REAL_TEST=1` for existing and new read-only trusted-artifact tests. `backend/tests/test_diagnostics.py` covers strict JSON, stable sampling, matched comparison populations, threshold semantics, provenance and partition rejection.

Phase 8 requires explicit methodology review before reserved-test evaluation. Complete visual checks at 360, 390, 768, 1024, 1440 and 1920 px, save actual screenshots under ignored `reports/phase7/screenshots/`, and assess accessibility and measured performance. If browser approval tooling is unavailable, manually inspect each of the nine pages, navigation, focus, forms, chart labels, missing buckets and mobile tables. No screenshot or Lighthouse result should be inferred from a build or DOM test.

### Owner manual browser checklist

Use a browser session focused on the local Vite application with the FastAPI service ready. At 360, 390, 768, 1024, 1440 and 1920 px, open all nine pages and check for overflow, clipped charts, usable navigation and readable tables. At least once at desktop and narrow mobile widths:

- Follow Command Center → Plant Explorer → Inverter Explorer → Performance Monitor; confirm plant and inverter context.
- Change power-series visibility and dates; check null gaps, native-unit labels, tooltip timestamps and matched coverage.
- In Mathematics Lab, compare the raw SLR line with the separate zero-clipped curve; switch to MLR, training/validation samples and both residual types. Confirm observed residuals have no reference threshold.
- Check calibration provenance and Plant 2 zero-output explanation; paginate availability and distinguish recorded zero from missing statuses.
- Run Financial Analytics in native-only mode, then with explicit conversion and tariff. Change the window and confirm the result follows it without stale money values.
- Navigate by keyboard; check visible focus, drawer and event-detail controls, form labels, Escape behavior and chart summaries with assistive technology where available.
- Check backend unavailable/retry and missing-artifact readiness states. Save actual screenshots under `reports/phase7/screenshots/` and record defects before publication.

### Local latency observations

Three sequential Vite-proxied HTTP requests on this Windows machine took 1005.07/407.80/456.27 ms for dashboard overview, 382.63/367.93/375.03 ms for matched hourly power, 221.11/186.85/196.43 ms for a 300-point residual sample, and 506.37/497.66/851.13 ms for native-only financial output. These are single-session observations with warmup effects, not benchmark medians or evidence of an improvement over Phase 6. No cache or DataFrame-copy optimization was introduced without comparable before-and-after measurements. Chart paint and full mobile rendering times were not instrumented.
