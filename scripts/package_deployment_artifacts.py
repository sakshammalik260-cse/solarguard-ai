"""Verify or package a local-only, validation-only runtime artifact mount."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.repositories.artifacts import ArtifactRepository, sha256  # noqa: E402
from app.repositories.deployment_profile import MANIFEST_NAME, runtime_paths  # noqa: E402
from ml.validation.protocol import verify_protocol  # noqa: E402

SOURCE_COMMIT = "ee38afa18052ca3df89af57ffb3a801ca8e6650c"
OUTPUT = ROOT / "deployment/artifacts"


def inventory() -> dict[str, str]:
    """Use original manifests and byte checks, without parsing reserved rows."""
    verify_protocol(ROOT)
    repository = ArtifactRepository(ROOT)
    repository.validate()
    if not repository.ready:
        raise ValueError(f"Local artifact validation failed: {repository.error_code}")
    prep = json.loads((ROOT / "reports/preprocessing_manifest.json").read_text(encoding="utf-8"))
    for name, expected in prep["input_dataset_sha256"].items():
        if sha256(ROOT / "data/raw" / name) != expected.upper():
            raise ValueError(f"Raw dataset hash mismatch: {name}")
    monitoring = json.loads(
        (ROOT / "reports/phase4/monitoring_manifest.json").read_text(encoding="utf-8")
    )
    required = runtime_paths(repository.registry, monitoring)
    return {name: sha256(ROOT / name) for name in required}


def package(files: dict[str, str]) -> None:
    """Copy one verified byte generation into a fresh, ignored local mount."""
    if OUTPUT.exists():
        raise ValueError(f"Refusing to overwrite deployment bundle: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    for relative, digest in files.items():
        target = OUTPUT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
        if sha256(target) != digest:
            raise ValueError(f"Copied artifact hash mismatch: {relative}")
    manifest = {
        "profile": "deployment-validation-only",
        "source_commit": SOURCE_COMMIT,
        "dataset_source": "https://www.kaggle.com/datasets/anikannal/solar-power-generation-data",
        "source_license_label": "Data files © Original Authors",
        "file_sha256": files,
        "excluded_partitions": ["test"],
        "distribution": "local-only; never include in image or push to registry",
    }
    (OUTPUT / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    check = ArtifactRepository(OUTPUT, profile="deployment")
    check.validate()
    if not check.ready:
        raise ValueError(f"Packaged artifact validation failed: {check.error_code}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="Create a local-only mount")
    args = parser.parse_args()
    files = inventory()
    if args.package:
        package(files)
    print(
        json.dumps(
            {
                "status": "packaged" if args.package else "verified_only",
                "file_count": len(files),
                "bytes": sum((ROOT / name).stat().st_size for name in files),
                "output": str(OUTPUT) if args.package else None,
                "reserved_rows_parsed": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
