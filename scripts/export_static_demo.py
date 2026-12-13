"""Export only the independently generated public demo into browser JSON assets."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.repositories.artifacts import ArtifactRepository  # noqa: E402
from app.services import analytics, diagnostics  # noqa: E402

SOURCE = ROOT / "deployment/public_demo/artifacts"
OUTPUT = ROOT / "frontend/public/demo-static"
PLANTS = (4135001, 4136001)
START = "2020-06-08T00:00:00"
END = "2020-06-13T00:00:00"


def scalar(value):
    """Serialize finite CSV fields without changing native numeric precision."""
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    return value


def rows(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[list]:
    return [
        [
            value.replace(" ", "T")
            if column in ("DATE_TIME", "start_timestamp", "end_timestamp")
            and isinstance(value, str)
            else scalar(value)
            for column, value in zip(columns, row, strict=True)
        ]
        for row in frame.loc[:, columns].itertuples(index=False, name=None)
    ]


def write_asset(directory: Path, name: str, data) -> str:
    content = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    encoded = (content + "\n").encode("utf-8")
    (directory / name).write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest().upper()


def export(source: Path, output: Path) -> dict:
    """Validate the synthetic bundle and write a deterministic, allowlisted export."""
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to overwrite a nonempty static export directory")
    bundle = json.loads((source / "deployment_manifest.json").read_text(encoding="utf-8"))
    if (
        bundle.get("profile") != "public-synthetic-demo"
        or bundle.get("synthetic") is not True
        or bundle.get("seed") != 26013
    ):
        raise ValueError("Only the independently generated synthetic demo may be exported")
    repo = ArtifactRepository(source, profile="demo")
    repo.validate()
    if not repo.ready:
        raise ValueError(f"Synthetic demo bundle is invalid: {repo.error_code}")
    output.mkdir(parents=True, exist_ok=True)
    models = analytics.models(repo).model_dump(mode="json")
    catalog = {
        "dashboard": analytics.dashboard(repo).model_dump(mode="json"),
        "plants": analytics.plants(repo).model_dump(mode="json"),
        "inverters": {
            str(pid): analytics.inverters(repo, pid, 500, 0).model_dump(mode="json")
            for pid in PLANTS
        },
        "models": models,
        "model_details": {
            item["model_id"]: analytics.model_detail(repo, item["model_id"]).model_dump(mode="json")
            for item in models["items"]
        },
        "dataset": analytics.dataset(repo).model_dump(mode="json"),
        "calibration": {
            key: diagnostics.calibration(repo, pid).model_dump(mode="json")
            for key, pid in (("all", None), *((str(pid), pid) for pid in PLANTS))
        },
    }
    row_columns = (
        "DATE_TIME",
        "PLANT_ID",
        "INVERTER_ID",
        "AC_POWER",
        "IRRADIATION",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
    )
    observation_columns = (
        "DATE_TIME",
        "PLANT_ID",
        "INVERTER_ID",
        "IRRADIATION",
        "AC_POWER",
        "observed_prediction",
        "reference_prediction",
        "observed_residual",
        "reference_residual",
        "positive_reference_deficit",
        "relative_reference_gap_pct",
        "residual_threshold",
        "monitoring_eligible",
        "energy_eligible_endpoint",
        "statistical_deviation",
        "reference_gap",
        "zero_output",
        "status",
        "observed_model_id",
        "reference_model_id",
        "statistical_deviation_event_id",
        "reference_gap_event_id",
        "zero_output_event_id",
    )
    availability_columns = (
        "DATE_TIME",
        "PLANT_ID",
        "INVERTER_ID",
        "generation_present",
        "weather_present",
        "merged_modeling_present",
        "data_status",
        "monitoring_status",
    )
    ledger_columns = (
        "PLANT_ID",
        "INVERTER_ID",
        "start_timestamp",
        "end_timestamp",
        "coverage_status",
        "native_deficit_power_unit_hours",
        "statistical_flagged_native_hours",
        "persistent_event_native_hours",
        "persistent_event_interval",
    )
    data = {
        "catalog.json": catalog,
        "train.json": rows(repo.table("train"), row_columns),
        "validation.json": rows(repo.table("validation"), row_columns),
        "observations.json": rows(repo.table("observations"), observation_columns),
        "availability.json": rows(repo.table("availability"), availability_columns),
        "ledger.json": rows(repo.table("ledger"), ledger_columns),
        "events.json": analytics.events(
            repo, None, None, None, START, END, "overlaps", 500, 0
        ).model_dump(mode="json"),
    }
    hashes = {name: write_asset(output, name, payload) for name, payload in data.items()}
    manifest = {
        "edition": "synthetic_demo",
        "source_profile": "public-synthetic-demo",
        "generator_seed": bundle["seed"],
        "source_demo_manifest_sha256": hashlib.sha256(
            (source / "deployment_manifest.json").read_bytes()
        )
        .hexdigest()
        .upper(),
        "asset_sha256": hashes,
        "source_partitions": ["train", "validation"],
        "reserved_partition_excluded": True,
    }
    write_asset(output, "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = export(args.source.resolve(), args.output.resolve())
    print(json.dumps({"assets": len(manifest["asset_sha256"]), "edition": manifest["edition"]}))


if __name__ == "__main__":
    main()
