# Frontend: published Phase 6 shell and Phase 7 integration

The React 19, strict TypeScript, Vite and Tailwind application implements nine client-side routes: `/`, `/plants`, `/inverters`, `/monitoring`, `/prediction`, `/simulator`, `/financial`, `/mathematics`, and `/dataset`. `frontend/src/App.tsx` owns History API navigation, the responsive shell, route splitting, and separate API liveness/readiness indicators. Pages load only their own required analytical endpoints. Shared components in `components/` provide cards, status states, provenance, model controls and Recharts visualizations. `hooks/useResource.ts` cancels superseded requests and hides stale-key responses. `services/apiClient.ts` owns base URL, timeout, cancellation, query construction, public error envelopes and request IDs.

Run from Windows PowerShell:

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run dev
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
```

Start the existing FastAPI backend separately using the README command. Leave `VITE_API_BASE_URL` empty for the local `/api` Vite proxy. A deployed UI needs a reachable base URL and corresponding restricted backend CORS origin. The UI reads the approved Phase 5 endpoints; it does not access report files, train models, or load reserved test rows.

Phase 7 diagnostic components use the same central client to read the additional six bounded routes. The local production bundle and latency figures below were measured for Phase 6; see [INTEGRATION.md](INTEGRATION.md) for Phase 7 measurements.

The Command Center shows the published validation snapshot and separate native plant deficits. Plant and inverter workspaces show observed generation and roster-level evidence. Monitoring includes an event timeline, preserves original event timestamps and distinguishes `confirmed_within` from `overlaps`. Prediction and simulation use supported regression metadata and training feature ranges. Financial scenarios begin native-only; kWh and money require explicit plant assumptions and tariff. The Mathematics Lab separates illustrative draggable OLS points and an interactive monitoring-calculation example from backend-fitted regressions, metrics, and model-generated curves. Dataset Explorer explains chronology, authorized partitions and measurement uncertainty.

Missing chart buckets remain gaps. Signal and associated deficit subsets overlap. Native units are not confirmed physical units or comparable across plants. Monitoring signals suggest potential underperformance, not confirmed faults. Historical observations are plant-clock naive timestamps; UI formatting never applies browser timezone conversion.

Phase 7 adds matched actual/observed-model/reference-model time series in Command, Plant, Inverter and Monitoring workspaces; measured regression samples and residual scatters in Mathematics Lab; and calibration and availability views. These read verified artifacts through bounded API contracts. Raw calibration residual distributions remain unavailable because only summaries were retained.

Frontend Vitest tests use synthetic fixtures only. Native Edge review covered all nine routes and representative narrow layouts; full breakpoint coverage, saved screenshots, Lighthouse measurement and a formal accessibility audit remain pending. Compilation and DOM tests do not replace those checks.

## Local verification observations

The final Vite build produced 18.51 kB CSS, a 385.50 kB initial JavaScript chunk (126.19 kB gzip), a 420.71 kB Recharts BarChart dependency chunk (119.54 kB gzip), and route chunks from 4.66 kB (Dataset) to 17.93 kB (Mathematics). These sizes indicate a chart-library optimization candidate for later review. A single local Vite-proxied request measured 474.82 ms for dashboard overview, 16.70 ms for single prediction, 31.65 ms for simulation, and 853.92 ms for the default native financial response. They are one-shot observations on this machine, not benchmark medians or production latency claims. Chart paint and interaction frame times were not instrumented.

Native Edge screenshots were inspected at approximately 1536 px desktop, 768 px compact desktop, and 390/360 px device-emulated widths. The 360/390 review covered Dataset Explorer; all nine pages were opened at desktop or compact desktop widths. No unintended page overflow was visible in those inspected views. Exact 1024, 1440 and 1920 px views, full mobile page coverage, saved screenshot artifacts and Lighthouse remain to verify before final visual acceptance.

## Public synthetic demo build

The same nine routes run in the separate public static edition (`npm.cmd run build:static`, which sets `VITE_STATIC_DEMO=1` and `VITE_PUBLIC_DEMO=1`). It displays the persistent **PUBLIC DEMO — SYNTHETIC SOLAR DATA** banner with a browser-local calculation notice, **Browser demo** / **Local JSON ready** status indicators (with no live FastAPI connection indicator), fictional Aster/Boreal plant labels, and `DEMO_` model labels. Browser requests are resolved by `services/staticApi.ts` over `public/demo-static/*.json`; `scripts/buildStatic.mjs` builds `frontend/dist/` using Node.js without Python. Date labels describe a fictional May-June 2020 plant-clock calendar. See [DEPLOYMENT.md](DEPLOYMENT.md).
