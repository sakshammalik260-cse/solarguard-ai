"""Allowlisted, validation-only artifacts for the demonstration image."""

from pathlib import Path

PROCESSED_FILES = ("train.csv", "validation.csv")
PREPROCESSING_FILES = (
    "reports/preprocessing_manifest.json",
    "reports/split_manifest.json",
    "reports/merge_audit.json",
)
PHASE3_REPORT_FILES = (
    "reports/phase3/training_manifest.json",
    "reports/phase3/model_selection.json",
    "reports/phase3/model_metrics.json",
    "reports/phase3/model_equations.json",
)
MANIFEST_NAME = "deployment_manifest.json"


def runtime_paths(registry: dict, monitoring: dict) -> tuple[str, ...]:
    """Construct the exact bundle inventory from approved scientific manifests."""
    models = registry["models"]
    reports = monitoring["generated_file_sha256"]
    paths = (
        *(f"data/processed/{name}" for name in PROCESSED_FILES),
        *PREPROCESSING_FILES,
        *PHASE3_REPORT_FILES,
        "models/phase3/model_registry.json",
        *(f"models/phase3/{entry['artifact_filename']}" for entry in models.values()),
        "reports/phase4/monitoring_manifest.json",
        *(f"reports/phase4/{name}" for name in reports),
    )
    result = tuple(sorted(paths))
    if len(result) != len(set(result)) or any(
        Path(name).is_absolute() or ".." in Path(name).parts for name in result
    ):
        raise ValueError("Invalid deployment artifact inventory")
    return result
