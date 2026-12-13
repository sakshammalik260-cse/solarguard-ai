"""Fail-closed Phase 8 protocol check and future approved reserved-test evaluation.

The default and validation-smoke modes never parse the reserved test CSV. Test mode
requires a separate owner-created approval record bound to the frozen protocol.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solarguard_mpl_cache"))

from ml.training.datasets import load_training_dataset, load_validation_dataset  # noqa: E402
from ml.validation.protocol import (  # noqa: E402
    REPORT_NAMES,
    verify_protocol,
)
from ml.validation.reports import (  # noqa: E402
    comparison_and_generalization,
    load_frozen_models,
    model_metrics,
    monitoring_reports,
    validate_partition_frame,
    write_reports,
)


def approval_is_valid(path: Path | None, protocol_sha256: str, source_commit: str) -> bool:
    """Require an explicit, owner-supplied local approval record for the test run."""
    if path is None or not path.is_file():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    return (
        record.get("approved_partition") == "test"
        and record.get("protocol_sha256", "").upper() == protocol_sha256
        and record.get("source_git_commit") == source_commit
        and isinstance(record.get("owner_authorization_reference"), str)
        and bool(record["owner_authorization_reference"].strip())
        and record.get("methodology_frozen_before_approval") is True
    )


def validation_smoke(root: Path, protocol: dict) -> dict[str, int]:
    """Check frozen inference against published validation metrics, without writing reports."""
    frame = load_validation_dataset(root / "data/processed/validation.csv")
    validate_partition_frame(frame, "validation", protocol)
    models = load_frozen_models(root, protocol)
    actual, _ = model_metrics(frame, models)
    registry = json.loads((root / "models/phase3/model_registry.json").read_text(encoding="utf-8"))
    comparisons = 0
    for model_id, result in actual.items():
        published = registry["models"][model_id]["validation_metrics"]
        for policy, populations in result["policies"].items():
            for population, metrics in populations.items():
                expected = published[policy][population]
                for name in ("sample_count", "mae", "mse", "rmse", "r2", "mean_signed_residual"):
                    left, right = metrics[name], expected[name]
                    if left is None or right is None:
                        if left is not None or right is not None:
                            location = f"{model_id}/{policy}/{population}/{name}"
                            raise ValueError(f"Validation metric mismatch: {location}")
                    elif name == "sample_count":
                        if left != right:
                            raise ValueError(
                                f"Validation count mismatch: {model_id}/{policy}/{population}"
                            )
                    elif not abs(left - right) <= 1e-8 * max(1.0, abs(right)):
                        location = f"{model_id}/{policy}/{population}/{name}"
                        raise ValueError(f"Validation metric mismatch: {location}")
                    comparisons += 1
    monitoring, _, energy, financial = monitoring_reports(
        frame, models, protocol, root, partition="validation"
    )
    published_monitoring = json.loads(
        (root / "reports/phase4/plant_summary.json").read_text(encoding="utf-8")
    )["overall"]
    published_energy = json.loads(
        (root / "reports/phase4/energy_deficit_summary.json").read_text(encoding="utf-8")
    )
    for current, expected in (
        (monitoring["observation_count"], published_monitoring["observation_count"]),
        (monitoring["monitoring_eligible_count"], published_monitoring["eligible_count"]),
        (
            monitoring["unique_affected_observations"],
            published_monitoring["unique_observations_with_any_signal"],
        ),
        (
            monitoring["multiple_signal_observations"],
            published_monitoring["observations_with_multiple_signals"],
        ),
        (
            monitoring["persistent_signal_specific_event_count"],
            published_monitoring["persistent_event_count"],
        ),
        (energy["covered_inverter_intervals"], published_energy["covered_inverter_intervals"]),
        (energy["possible_inverter_intervals"], published_energy["possible_inverter_intervals"]),
    ):
        if current != expected:
            raise ValueError(
                "Validation monitoring or interval count differs from published report"
            )
    if not abs(
        energy["total_native_power_unit_hours"] - published_energy["total_native_power_unit_hours"]
    ) <= 1e-8 * max(1.0, abs(published_energy["total_native_power_unit_hours"])):
        raise ValueError("Validation native deficit differs from published report")
    if any(item["estimated_kwh"] is not None for item in financial["scenarios"]):
        raise ValueError("Validation smoke unexpectedly enabled physical conversion")
    return {
        "models": len(models),
        "metric_checks": comparisons,
        "validation_rows": len(frame),
        "monitoring_and_energy_checks": 8,
    }


def run_reserved_test(root: Path, protocol: dict, fingerprint: str) -> dict:
    """Execute only after the owner gate has been checked by main()."""
    # This is the only reserved observation parse in Phase 8 code.
    frame = pd.read_csv(root / "data/processed/test.csv", parse_dates=["DATE_TIME"])
    validate_partition_frame(frame, "test", protocol)
    train = load_training_dataset(root / "data/processed/train.csv")
    validate_partition_frame(train, "train", protocol)
    validation = load_validation_dataset(root / "data/processed/validation.csv")
    validate_partition_frame(validation, "validation", protocol)
    models = load_frozen_models(root, protocol)
    test_metrics, residuals = model_metrics(frame, models)
    training_metrics, _ = model_metrics(train, models)
    validation_metrics, _ = model_metrics(validation, models)
    comparison, generalization = comparison_and_generalization(
        test_metrics, training_metrics, validation_metrics, residuals, protocol, root
    )
    monitoring, availability, energy, financial = monitoring_reports(frame, models, protocol, root)
    payloads = {
        "phase8_model_metrics.json": {
            "source_partition": "test",
            "models": test_metrics,
            "populations": protocol["evaluation"]["populations"],
        },
        "phase8_generalization_analysis.json": {
            "source_partitions": ["train", "validation", "test"],
            "models": generalization,
            "conventions": protocol["evaluation"]["generalization"],
        },
        "phase8_residual_analysis.json": {"source_partition": "test", "models": residuals},
        "phase8_monitoring_summary.json": monitoring,
        "phase8_availability_summary.json": availability,
        "phase8_energy_summary.json": energy,
        "phase8_financial_scenarios.json": financial,
    }
    if set(payloads) != set(REPORT_NAMES) - {
        "phase8_model_comparison.csv",
        "phase8_evaluation_manifest.json",
    }:
        raise ValueError("Phase 8 report schema inventory mismatch")
    return write_reports(
        root / "reports/phase8", payloads, comparison, fingerprint, protocol["source_git_commit"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify", "validation-smoke", "test"), default="verify")
    parser.add_argument(
        "--approval-file",
        type=Path,
        help="Owner-created approval record for a separately authorized reserved-test run",
    )
    args = parser.parse_args()
    if args.mode == "test" and args.approval_file is None:
        parser.error("Reserved test evaluation is blocked: an approval record is required")
    protocol, fingerprint = verify_protocol(ROOT)
    if args.mode == "test" and not approval_is_valid(
        args.approval_file, fingerprint, protocol["source_git_commit"]
    ):
        parser.error("Reserved test evaluation is blocked: invalid owner approval record")
    if args.mode == "verify":
        print(
            json.dumps(
                {
                    "status": "frozen_protocol_verified",
                    "protocol_sha256": fingerprint,
                    "reserved_test_observations_parsed": False,
                    "planned_reports": len(REPORT_NAMES),
                },
                sort_keys=True,
            )
        )
    elif args.mode == "validation-smoke":
        print(
            json.dumps(
                {
                    "status": "authorized_validation_smoke_passed",
                    **validation_smoke(ROOT, protocol),
                    "reserved_test_observations_parsed": False,
                },
                sort_keys=True,
            )
        )
    else:
        manifest = run_reserved_test(ROOT, protocol, fingerprint)
        print(
            json.dumps(
                {
                    "status": "approved_reserved_evaluation_complete",
                    "report_count": len(manifest["generated_file_sha256"]) + 1,
                    "protocol_sha256": fingerprint,
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
