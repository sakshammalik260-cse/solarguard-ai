"""Trusted local Joblib serialization and SHA-256 model registry management."""

import json
import math
from pathlib import Path
from typing import Any

import joblib

from ml.preprocessing.loader import compute_sha256
from ml.training.config import ModelTrainingError


def sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NaN/Infinity floats to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(item) for item in obj]
    return obj


def write_strict_json(payload: dict[str, Any], path: Path) -> None:
    """Serialize dictionary to strict JSON (allow_nan=False) with LF endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_for_strict_json(payload)
    serialized = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized)


def save_model_artifact(
    estimator: Any,
    metadata: dict[str, Any],
    artifact_path: Path,
) -> str:
    """Serialize estimator + metadata with Joblib and compute SHA-256 externally."""
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    # Never embed an artifact's own final SHA-256 inside the serialized bytes
    payload_metadata = {k: v for k, v in metadata.items() if k != "artifact_sha256"}
    bundle = {
        "estimator": estimator,
        "metadata": sanitize_for_strict_json(payload_metadata),
    }
    joblib.dump(bundle, artifact_path, compress=0)
    return compute_sha256(artifact_path)


def write_model_registry(
    entries: dict[str, dict[str, Any]],
    registry_path: Path,
) -> None:
    """Write external model registry containing artifact SHA-256 checksums and metadata."""
    registry = {
        "registry_format_version": "1.0",
        "model_count": len(entries),
        "models": entries,
    }
    write_strict_json(registry, registry_path)


def read_model_registry(registry_path: Path) -> dict[str, Any]:
    """Read and validate the local model registry JSON."""
    if not registry_path.is_file():
        raise ModelTrainingError(f"Model registry file not found: {registry_path}")
    return json.loads(registry_path.read_text(encoding="utf-8"))


def load_verified_model_artifact(
    model_id: str,
    models_dir: Path,
    registry_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Verify full SHA-256 against trusted local registry prior to Joblib load.

    Checksum verification confirms file integrity relative to the trusted local
    registry; it does not make externally obtained Joblib files safe to deserialize.
    """
    resolved_registry = registry_path or (models_dir / "model_registry.json")
    registry = read_model_registry(resolved_registry)
    models = registry.get("models", {})
    if model_id not in models:
        raise ModelTrainingError(f"Model '{model_id}' not found in registry {resolved_registry}")

    entry = models[model_id]
    expected_sha = entry.get("artifact_sha256")
    artifact_filename = entry.get("artifact_filename")
    if not expected_sha or not artifact_filename:
        raise ModelTrainingError(f"Registry entry for '{model_id}' is missing checksum/filename")

    artifact_path = models_dir / artifact_filename
    if not artifact_path.is_file():
        raise ModelTrainingError(f"Serialized model file not found: {artifact_path}")

    actual_sha = compute_sha256(artifact_path)
    if actual_sha != expected_sha:
        raise ModelTrainingError(
            f"Artifact SHA-256 mismatch for '{model_id}': "
            f"expected {expected_sha}, got {actual_sha}"
        )

    try:
        bundle = joblib.load(artifact_path)
    except Exception as exc:
        raise ModelTrainingError(
            f"Failed to deserialize Joblib artifact '{artifact_path}': {exc}"
        ) from exc

    if not isinstance(bundle, dict) or "estimator" not in bundle or "metadata" not in bundle:
        raise ModelTrainingError(
            f"Corrupted model bundle structure in '{artifact_path}': "
            "expected dict with 'estimator' and 'metadata'"
        )

    return bundle["estimator"], entry
