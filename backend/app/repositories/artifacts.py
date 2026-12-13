"""One validated, read-only snapshot of trusted local analytical artifacts."""

import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pandas as pd

from app.repositories.deployment_profile import MANIFEST_NAME, PROCESSED_FILES, runtime_paths
from ml.inference.predictor import SolarPowerPredictor
from ml.monitoring.config import MODEL_IDS, MonitoringPolicy


class ArtifactFailure(Exception):
    """A required trusted artifact is missing or inconsistent."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


class ArtifactRepository:
    """Validate once, then serve a coherent immutable artifact generation."""

    TABLE_COLUMNS = {
        "train": {"DATE_TIME", "PLANT_ID", "INVERTER_ID", "AC_POWER", "IRRADIATION"},
        "validation": {"DATE_TIME", "PLANT_ID", "INVERTER_ID", "AC_POWER", "IRRADIATION"},
        "observations": {
            "DATE_TIME",
            "PLANT_ID",
            "INVERTER_ID",
            "monitoring_eligible",
            "energy_eligible_endpoint",
            "statistical_deviation",
            "reference_gap",
            "zero_output",
            "positive_reference_deficit",
        },
        "events": {
            "event_id",
            "signal_type",
            "PLANT_ID",
            "INVERTER_ID",
            "start_timestamp",
            "confirmation_timestamp",
            "last_observed_timestamp",
        },
        "availability": {"DATE_TIME", "PLANT_ID", "INVERTER_ID", "data_status"},
        "ledger": {
            "PLANT_ID",
            "INVERTER_ID",
            "start_timestamp",
            "end_timestamp",
            "coverage_status",
            "native_deficit_power_unit_hours",
        },
        "inverters": {"PLANT_ID", "INVERTER_ID"},
    }
    TABLE_PATHS = {
        "train": "data/processed/train.csv",
        "validation": "data/processed/validation.csv",
        "observations": "reports/phase4/monitoring_observations.csv",
        "events": "reports/phase4/potential_underperformance_events.csv",
        "availability": "reports/phase4/availability_grid.csv",
        "ledger": "reports/phase4/energy_interval_ledger.csv",
        "inverters": "reports/phase4/inverter_summary.csv",
    }
    DATE_COLUMNS = {
        "train": ["DATE_TIME"],
        "validation": ["DATE_TIME"],
        "observations": ["DATE_TIME"],
        "events": ["start_timestamp", "confirmation_timestamp", "last_observed_timestamp"],
        "availability": ["DATE_TIME"],
        "ledger": ["start_timestamp", "end_timestamp"],
        "inverters": [],
    }

    def __init__(self, root: Path, cache_limit: int = 6, profile: str = "local") -> None:
        if profile not in ("local", "deployment", "demo"):
            raise ValueError("Unknown artifact profile")
        self.root = root.resolve()
        self.profile = profile
        self.cache_limit = cache_limit
        self.lock = threading.RLock()
        self.tables: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self.predictors: OrderedDict[str, SolarPowerPredictor] = OrderedDict()
        self.ready = False
        self.error_code: str | None = None
        self.snapshot_id: str | None = None
        self.registry: dict[str, Any] = {}
        self.reports: dict[str, Any] = {}
        self.expected: dict[str, str] = {}
        self.roster: dict[int, list[str]] = {}

    def _json(self, relative: str) -> dict[str, Any]:
        path = self.root / relative
        try:
            value = json.loads(
                path.read_text(encoding="utf-8"),
                parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
            )
            if not isinstance(value, dict):
                raise ValueError("Expected JSON object")
            return value
        except (OSError, ValueError, TypeError) as exc:
            raise ArtifactFailure("Required artifact is unavailable or invalid") from exc

    def _require_hash(self, relative: str, expected: str) -> None:
        try:
            actual = sha256(self.root / relative)
        except OSError as exc:
            self.ready = False
            self.error_code = "ARTIFACT_UNAVAILABLE"
            raise ArtifactFailure("Required artifact is unavailable") from exc
        if actual != expected.upper():
            self.ready = False
            self.error_code = "ARTIFACT_INVALID"
            raise ArtifactFailure("Artifact checksum mismatch")
        self.expected[relative] = expected.upper()

    def validate(self) -> None:
        """Verify all required bytes and cross-artifact contracts before readiness."""
        with self.lock:
            self.ready = False
            self.error_code = "ARTIFACT_INVALID"
            self.expected.clear()
            self.tables.clear()
            self.predictors.clear()
            self.snapshot_id = None
            try:
                prep = self._json("reports/preprocessing_manifest.json")
                self._require_hash(
                    "reports/preprocessing_manifest.json",
                    sha256(self.root / "reports/preprocessing_manifest.json"),
                )
                training = self._json("reports/phase3/training_manifest.json")
                monitoring = self._json("reports/phase4/monitoring_manifest.json")
                registry = self._json("models/phase3/model_registry.json")
                self._require_hash(
                    "models/phase3/model_registry.json",
                    sha256(self.root / "models/phase3/model_registry.json"),
                )
                if registry.get("model_count") != 12 or len(registry.get("models", {})) != 12:
                    raise ArtifactFailure("Model registry structure is invalid")
                processed = prep["output_dataset_sha256"]
                if set(processed) != {
                    "train.csv",
                    "validation.csv",
                    "test.csv",
                    "solar_merged_all.csv",
                    "plant_1_merged.csv",
                    "plant_2_merged.csv",
                }:
                    raise ArtifactFailure("Processed dataset manifest is incomplete")
                if (
                    processed != training["processed_dataset_sha256"]
                    or processed != monitoring["processed_dataset_sha256"]
                ):
                    raise ArtifactFailure("Dataset fingerprints disagree across phases")
                included = processed if self.profile == "local" else {
                    name: processed[name] for name in PROCESSED_FILES
                }
                for name, digest in included.items():
                    self._require_hash(f"data/processed/{name}", digest)
                if (
                    training.get("model_version") != "0.3.0"
                    or monitoring.get("policy_version") != MonitoringPolicy().policy_version
                ):
                    raise ArtifactFailure("Model or monitoring version mismatch")
                if (
                    monitoring.get("analysis_partition") != "validation"
                    or monitoring.get("test_partition_parsed_or_evaluated") is not False
                ):
                    raise ArtifactFailure("Monitoring partition metadata is invalid")
                if (
                    monitoring.get("window_start") != "2020-06-08 00:00:00"
                    or monitoring.get("window_end_exclusive") != "2020-06-13 00:00:00"
                ):
                    raise ArtifactFailure("Monitoring window mismatch")
                if set(monitoring["generated_file_sha256"]) != {
                    "calibration_manifest.json",
                    "monitoring_policy.json",
                    "plant_summary.json",
                    "availability_summary.json",
                    "threshold_sensitivity.json",
                    "reference_model_sensitivity.json",
                    "persistence_sensitivity.json",
                    "energy_deficit_summary.json",
                    "financial_scenarios.json",
                    "monitoring_observations.csv",
                    "availability_grid.csv",
                    "potential_underperformance_events.csv",
                    "inverter_summary.csv",
                    "energy_interval_ledger.csv",
                }:
                    raise ArtifactFailure("Monitoring report manifest is incomplete")
                for name, digest in monitoring["generated_file_sha256"].items():
                    self._require_hash(f"reports/phase4/{name}", digest)
                if self.profile in ("deployment", "demo"):
                    bundle = self._json(MANIFEST_NAME)
                    required = runtime_paths(registry, monitoring)
                    profile_name = (
                        "public-synthetic-demo"
                        if self.profile == "demo"
                        else "deployment-validation-only"
                    )
                    source_commit = (
                        "synthetic-generator-v1"
                        if self.profile == "demo"
                        else "ee38afa18052ca3df89af57ffb3a801ca8e6650c"
                    )
                    if (
                        bundle.get("profile") != profile_name
                        or bundle.get("source_commit") != source_commit
                        or set(bundle.get("file_sha256", {})) != set(required)
                        or (self.profile == "demo" and bundle.get("synthetic") is not True)
                    ):
                        raise ArtifactFailure("Deployment manifest inventory is invalid")
                    for relative, digest in bundle["file_sha256"].items():
                        self._require_hash(relative, digest)
                    forbidden = (
                        "test.csv",
                        "solar_merged_all.csv",
                        "plant_1_merged.csv",
                        "plant_2_merged.csv",
                    )
                    for name in forbidden:
                        if (self.root / "data/processed" / name).exists():
                            raise ArtifactFailure("Reserved or merged data in deployment bundle")
                    if (self.root / "data/raw").exists():
                        raise ArtifactFailure("Raw data in deployment bundle")
                for model_id, entry in registry["models"].items():
                    if (
                        entry.get("model_id") != model_id
                        or entry.get("model_version") != "0.3.0"
                        or entry.get("plant_id") not in MODEL_IDS
                    ):
                        raise ArtifactFailure("Model routing or version is invalid")
                    if entry.get("train_dataset_sha256") != processed["train.csv"] or entry.get(
                        "artifact_sha256"
                    ) != training["artifact_sha256"].get(model_id):
                        raise ArtifactFailure("Model dataset or checksum provenance differs")
                    features = entry.get("feature_names")
                    if entry.get("artifact_filename") != f"{model_id}.joblib":
                        raise ArtifactFailure("Model artifact name is invalid")
                    if features not in (
                        [],
                        ["IRRADIATION"],
                        ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"],
                    ):
                        raise ArtifactFailure("Model feature contract is invalid")
                    self._require_hash(
                        f"models/phase3/{entry['artifact_filename']}", entry["artifact_sha256"]
                    )
                policy = self._json("reports/phase4/monitoring_policy.json")
                for name in MonitoringPolicy().__dict__:
                    if policy.get(name) != getattr(MonitoringPolicy(), name):
                        raise ArtifactFailure("Monitoring policy differs from published default")
                if policy.get("model_routing") != {str(k): list(v) for k, v in MODEL_IDS.items()}:
                    raise ArtifactFailure("Monitoring model routing differs")
                for model_id in (*MODEL_IDS[4135001], *MODEL_IDS[4136001]):
                    if (
                        monitoring["model_artifact_sha256"].get(model_id)
                        != registry["models"][model_id]["artifact_sha256"]
                    ):
                        raise ArtifactFailure("Monitoring model fingerprint differs")
                for kind, path in self.TABLE_PATHS.items():
                    columns = set(pd.read_csv(self.root / path, nrows=0).columns)
                    if not self.TABLE_COLUMNS[kind] <= columns:
                        raise ArtifactFailure("Artifact table schema is invalid")
                names = (
                    "calibration_manifest",
                    "threshold_sensitivity",
                    "persistence_sensitivity",
                    "plant_summary",
                    "availability_summary",
                    "energy_deficit_summary",
                    "financial_scenarios",
                )
                self.reports = {name: self._json(f"reports/phase4/{name}.json") for name in names}
                self.reports["preprocessing_manifest"] = prep
                for name in ("model_selection", "model_metrics", "model_equations"):
                    relative = f"reports/phase3/{name}.json"
                    self._require_hash(relative, sha256(self.root / relative))
                    self.reports[name] = self._json(relative)
                for model_id, entry in registry["models"].items():
                    equation = self.reports["model_equations"][model_id]["equation"]
                    metrics = self.reports["model_metrics"]["models"][model_id]["policies"]
                    if (
                        equation != entry["equation"]
                        or metrics["clip_zero"] != entry["validation_metrics"]["clip_zero"]
                    ):
                        raise ArtifactFailure("Phase 3 model reports disagree with registry")
                for pid, (observed_id, reference_id) in MODEL_IDS.items():
                    selection = self.reports["model_selection"]["plants"][f"plant_{pid}"]
                    if (
                        selection["selected_model_id"] != observed_id
                        or reference_id not in registry["models"]
                    ):
                        raise ArtifactFailure("Model selection and registry disagree")
                if self.reports["energy_deficit_summary"].get("covered_inverter_intervals") != sum(
                    item["covered_inverter_intervals"]
                    for item in self.reports["plant_summary"]["plants"].values()
                ):
                    raise ArtifactFailure("Energy and plant summaries disagree")
                plant_report = self.reports["plant_summary"]
                if plant_report["overall"]["observation_count"] != sum(
                    item["modeling_observations"] for item in plant_report["plants"].values()
                ):
                    raise ArtifactFailure("Monitoring observation counts disagree")
                if plant_report["overall"]["persistent_event_count"] != sum(
                    plant_report["overall"]["persistent_events_by_signal"].values()
                ):
                    raise ArtifactFailure("Monitoring event counts disagree")
                financial = self.reports["financial_scenarios"]["scenarios"]
                if len(financial) != 2 or any(
                    item["mode"] != "native"
                    or item["estimated_kwh"] is not None
                    or item["hypothetical_financial_impact"] is not None
                    for item in financial
                ):
                    raise ArtifactFailure("Default financial report is not native-only")
                roster_frame = pd.read_csv(self.root / self.TABLE_PATHS["inverters"])
                self.roster = {
                    int(pid): sorted(group["INVERTER_ID"].tolist())
                    for pid, group in roster_frame.groupby("PLANT_ID")
                }
                required_inverters = 4 if self.profile == "demo" else 22
                if set(self.roster) != set(MODEL_IDS) or any(
                    len(items) != required_inverters for items in self.roster.values()
                ):
                    raise ArtifactFailure("Inverter roster is invalid")
                self.registry = registry
                identity = json.dumps(self.expected, sort_keys=True).encode()
                self.snapshot_id = hashlib.sha256(identity).hexdigest()[:16]
                self.predictors.clear()
                for model_id in (*MODEL_IDS[4135001], *MODEL_IDS[4136001]):
                    self.predictors[model_id] = SolarPowerPredictor.from_registry(
                        model_id,
                        self.root / "models/phase3",
                        registry_path=self.root / "models/phase3/model_registry.json",
                    )
                self.ready = True
                self.error_code = None
            except (ArtifactFailure, KeyError, TypeError, ValueError, OSError) as exc:
                self.error_code = (
                    "ARTIFACT_UNAVAILABLE"
                    if isinstance(exc, OSError)
                    or (isinstance(exc, ArtifactFailure) and "unavailable" in str(exc))
                    else "ARTIFACT_INVALID"
                )
                self.ready = False

    def require_ready(self) -> None:
        if not self.ready:
            raise ArtifactFailure("Analytical artifacts are unavailable")

    def model(self, model_id: str) -> SolarPowerPredictor:
        self.require_ready()
        with self.lock:
            if model_id in self.predictors:
                self.predictors.move_to_end(model_id)
                return self.predictors[model_id]
            entry = self.registry["models"][model_id]
            relative = f"models/phase3/{entry['artifact_filename']}"
            self._require_hash(relative, self.expected[relative])
            self._require_hash(
                "models/phase3/model_registry.json",
                self.expected["models/phase3/model_registry.json"],
            )
            predictor = SolarPowerPredictor.from_registry(model_id, self.root / "models/phase3")
            self.predictors[model_id] = predictor
            while len(self.predictors) > 8:
                self.predictors.popitem(last=False)
            return predictor

    def external_model_id(self, model_id: str) -> str:
        """Give synthetic models a distinct API-facing identifier."""
        return f"DEMO_{model_id}" if self.profile == "demo" else model_id

    def external_model_version(self, version: str) -> str:
        """Separate demo fit identity from the academic pipeline version."""
        return f"demo-{version}" if self.profile == "demo" else version

    def external_policy_version(self, version: str) -> str:
        return f"demo-{version}" if self.profile == "demo" else version

    def internal_model_id(self, model_id: str) -> str:
        if self.profile == "demo":
            if not model_id.startswith("DEMO_"):
                return ""
            return model_id.removeprefix("DEMO_")
        return model_id

    def table(self, kind: str) -> pd.DataFrame:
        self.require_ready()
        with self.lock:
            if kind not in self.tables:
                relative = self.TABLE_PATHS[kind]
                self._require_hash(relative, self.expected[relative])
                frame = pd.read_csv(self.root / relative, parse_dates=self.DATE_COLUMNS[kind])
                if not self.TABLE_COLUMNS[kind] <= set(frame.columns):
                    raise ArtifactFailure("Artifact table schema is invalid")
                self.tables[kind] = frame
                while len(self.tables) > self.cache_limit:
                    self.tables.popitem(last=False)
            self.tables.move_to_end(kind)
            return self.tables[kind].copy()

    def provenance(self, analysis_partition: str = "validation") -> dict[str, str]:
        return {
            "snapshot_id": (
                f"demo-{self.snapshot_id}" if self.profile == "demo" and self.snapshot_id
                else self.snapshot_id or "unavailable"
            ),
            "model_version": self.external_model_version("0.3.0"),
            "policy_version": self.external_policy_version("0.4.0-provisional"),
            "analysis_partition": analysis_partition,
            "edition": "synthetic_demo" if self.profile == "demo" else "academic",
        }
