# Phase 8 guarded evaluation procedure

The Phase 8 runner is `scripts/run_phase8_validation.py`. Its default `--mode verify` reads published JSON metadata and hashes raw, processed, model and methodology file **bytes**; it does not parse reserved observations. `--mode validation-smoke` loads only the authorized validation partition, checks its identity and boundaries, and reconciles all 12 models' raw/clip-zero metric fields against published Phase 3 values without writing reports. It does not retrain or recalibrate anything.

From the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase8_validation.py --mode verify
.\.venv\Scripts\python.exe scripts\run_phase8_validation.py --mode validation-smoke
```

`--mode test` remains blocked without an owner-created approval JSON record bound to the reviewed protocol SHA-256 and source commit. The owner reviewed the methodology-freeze report and preprocessing-test access deviation and granted conditional authorization, but no approval record has been supplied. The runner checks the gate before parsing `data/processed/test.csv`; this runner has not parsed that file. A separate pre-existing preprocessing integration test did parse raw reserved-calendar rows during Phase 8 preparation, as disclosed in [SCIENTIFIC_PROTOCOL.md](SCIENTIFIC_PROTOCOL.md). The public API remains train/validation-only.

The approval record must stay outside `reports/phase8/` because the isolated report directory must be empty before generation. It must contain `approved_partition: "test"`, the reviewed `protocol_sha256`, `source_git_commit`, a nonempty `owner_authorization_reference`, and `methodology_frozen_before_approval: true`. Preparing this record is a future owner action; the present phase stops before that gate.

Once separately approved, the runner will recheck all fingerprints; validate schema, split identity, chronology, numeric finiteness, row count, duplicate keys and internal model metadata; and load the same twelve trusted serialized predictors. It calls only prediction, never fitting or calibration. Frozen Phase 4 threshold details feed the existing monitoring, event, availability, energy and native-only financial functions. The report output is fixed to the new ignored `reports/phase8/` directory and refuses a nonempty destination. Generated JSON is strict (no NaN/Infinity), and the manifest records the protocol hash, the prior-access disclosure and output hashes. No protected artifact is an output path.

## Prepared output contracts (unpopulated)

| Name | Planned content |
| --- | --- |
| `phase8_model_metrics.json` | Twelve per-plant models, both policies, five populations, six metrics |
| `phase8_model_comparison.csv` | Test/validation metrics, differences and mean-baseline RMSE improvement |
| `phase8_generalization_analysis.json` | Training, published validation and test performance; residual, domain and zero-share shifts |
| `phase8_residual_analysis.json` | Test residual summaries and descriptive day/inverter slices |
| `phase8_monitoring_summary.json` | Eligibility, overlapping signals, unique rows, persistent events and original timing |
| `phase8_availability_summary.json` | Expected roster-grid completeness and distinct missing/zero states |
| `phase8_energy_summary.json` | Partition-isolated interval coverage and native integrated reference deficits |
| `phase8_financial_scenarios.json` | Native-only default; hypothetical assumptions remain explicit |
| `phase8_evaluation_manifest.json` | Source commit, protocol hash, report and figure hashes |

Three descriptive figures are prepared for validation-versus-test daytime RMSE, test residual quantiles and overlapping monitoring signal counts. They will be generated only with a separately approved reserved-test run. These schemas and figure recipes contain **no test-derived results** yet.

The runner is for local trusted artifacts only. The approval record is an operational gate, not a cryptographic signature; project-owner review and repository controls remain necessary. After approval, inspect the generated report schema, population counts, strict JSON, hash manifest and interpretations before any publication. Do not select new production models or thresholds from held-out outcomes.
