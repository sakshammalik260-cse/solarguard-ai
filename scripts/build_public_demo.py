"""Build independent fictional solar artifacts for the clearly labeled public demo."""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE / "backend"))
sys.path.insert(0, str(SOURCE))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solarguard_mpl_cache"))

from app.repositories.artifacts import sha256  # noqa: E402
from app.repositories.deployment_profile import MANIFEST_NAME, runtime_paths  # noqa: E402

SEED = 26013
PLANTS = ((4135001, "Aster", 420.0), (4136001, "Boreal", 610.0))
INVERTERS = 4


def write_synthetic_raw(raw: Path) -> dict[str, str]:
    """Generate weather and inverter readings from independent equations."""
    from ml.preprocessing.loader import compute_sha256

    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    stamps = pd.date_range("2020-05-15", "2020-06-17 23:45", freq="15min")
    hour = stamps.hour.to_numpy() + stamps.minute.to_numpy() / 60.0
    day = (stamps.normalize() - stamps[0].normalize()).days.to_numpy()
    daylight = np.maximum(0.0, np.sin(math.pi * (hour - 6.0) / 12.0))
    seasonal = 0.72 + 0.12 * np.sin(2 * math.pi * day / 9.0)
    base_irr = np.clip(daylight**1.35 * seasonal, 0.0, 1.1)
    hashes: dict[str, str] = {}
    for plant_id, label, rated in PLANTS:
        irradiation = np.where(
            daylight > 0,
            np.clip(base_irr + rng.normal(0, 0.009, len(stamps)), 0, 1.1),
            0.0,
        )
        ambient = 22 + 6 * daylight + 2 * np.sin(2 * math.pi * day / 13) + rng.normal(
            0, 0.45, len(stamps)
        )
        module = ambient + 17 * irradiation + rng.normal(0, 0.7, len(stamps))
        weather = pd.DataFrame(
            {
                "DATE_TIME": stamps.strftime("%Y-%m-%d %H:%M:%S"),
                "PLANT_ID": plant_id,
                "SOURCE_KEY": f"DEMO-{label}-WX",
                "AMBIENT_TEMPERATURE": np.round(ambient, 6),
                "MODULE_TEMPERATURE": np.round(module, 6),
                "IRRADIATION": np.round(irradiation, 9),
            }
        )
        weather = weather.loc[rng.random(len(weather)) >= 0.004].copy()
        weather_name = f"Plant_{1 if plant_id == 4135001 else 2}_Weather_Sensor_Data.csv"
        weather.to_csv(raw / weather_name, index=False, lineterminator="\n")
        hashes[weather_name] = compute_sha256(raw / weather_name)
        generation_parts = []
        for inverter in range(1, INVERTERS + 1):
            efficiency = 0.86 + 0.025 * inverter
            thermal = np.clip(1 - 0.0038 * (module - 25), 0.72, 1.08)
            clean = rated * efficiency * irradiation * thermal
            noise = rng.normal(0, 3.5 + 0.012 * clean, len(stamps))
            ac = np.where(daylight > 0, np.maximum(0, clean + noise), 0.0)
            # Fictional shading and an illustrative zero-output interval.
            if inverter == 2:
                shade = (day >= 25) & (day <= 26) & (hour >= 9) & (hour < 15)
                ac[shade] *= 0.48
            if inverter == 4:
                outage = (day == 27) & (hour >= 10) & (hour < 13)
                ac[outage] = 0.0
            dc = np.where(ac > 0, ac / 0.91, 0.0)
            keep = rng.random(len(stamps)) >= 0.012
            part = pd.DataFrame(
                {
                    "DATE_TIME": stamps,
                    "PLANT_ID": plant_id,
                    "SOURCE_KEY": f"DEMO-{label}-INV-{inverter:02d}",
                    "DC_POWER": np.round(dc, 6),
                    "AC_POWER": np.round(ac, 6),
                }
            ).loc[keep].copy()
            part["DAILY_YIELD"] = (part["AC_POWER"] * 0.25).groupby(
                part["DATE_TIME"].dt.date
            ).cumsum().round(6)
            part["TOTAL_YIELD"] = (part["AC_POWER"] * 0.25).cumsum().round(6)
            generation_parts.append(part)
        generation = pd.concat(generation_parts, ignore_index=True).sort_values(
            ["DATE_TIME", "SOURCE_KEY"]
        )
        index = 1 if plant_id == 4135001 else 2
        generation["DATE_TIME"] = generation["DATE_TIME"].dt.strftime(
            "%d-%m-%Y %H:%M" if index == 1 else "%Y-%m-%d %H:%M:%S"
        )
        name = f"Plant_{index}_Generation_Data.csv"
        generation.to_csv(raw / name, index=False, lineterminator="\n")
        hashes[name] = compute_sha256(raw / name)
    return hashes


def build(work: Path, output: Path) -> dict:
    """Run existing pipelines in an isolated tree, then package only demo runtime files."""
    if work.exists() or output.exists():
        raise ValueError("Refusing to overwrite existing demo workspace or bundle")
    from ml.evaluation.evaluator import run_phase3_evaluation
    from ml.monitoring import pipeline as phase4
    from ml.preprocessing.pipeline import run_preprocessing_pipeline
    from ml.training.trainer import run_phase3_training

    raw_hashes = write_synthetic_raw(work / "data/raw")
    run_preprocessing_pipeline(
        work / "data/raw", work / "data/processed", work / "reports", verify_hashes=False
    )
    run_phase3_training(
        processed_dir=work / "data/processed",
        models_dir=work / "models/phase3",
        reports_dir=work / "reports/phase3",
        raw_dir=work / "data/raw",
        phase2_manifest_path=work / "reports/preprocessing_manifest.json",
        verify_hashes=False,
    )
    prep = json.loads((work / "reports/preprocessing_manifest.json").read_text(encoding="utf-8"))
    training_path = work / "reports/phase3/training_manifest.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    training["raw_dataset_sha256"] = raw_hashes
    training["processed_dataset_sha256"] = prep["output_dataset_sha256"]
    training_path.write_text(
        json.dumps(training, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    run_phase3_evaluation(
        processed_dir=work / "data/processed",
        models_dir=work / "models/phase3",
        reports_dir=work / "reports/phase3",
        phase2_manifest_path=work / "reports/preprocessing_manifest.json",
        verify_hashes=False,
    )
    # The public inputs have distinct hashes. Verify their own generated files
    # before Phase 4 instead of using the Kaggle-only raw hash constants.
    from ml.preprocessing.loader import compute_sha256

    def verify_synthetic_raw(path: Path) -> dict[str, str]:
        actual = {name: compute_sha256(path / name) for name in raw_hashes}
        if actual != raw_hashes:
            raise ValueError("Synthetic raw files changed during the demo build")
        return actual

    phase4.verify_raw_checksums = verify_synthetic_raw
    phase4.run_phase4_monitoring(
        root=work, output_dir=work / "reports/phase4", create_figures=False
    )
    policy_path = work / "reports/phase4/monitoring_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["edition"] = "synthetic_demo"
    policy["generator_seed"] = SEED
    policy_path.write_text(
        json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    monitoring_path = work / "reports/phase4/monitoring_manifest.json"
    monitoring = json.loads(monitoring_path.read_text(encoding="utf-8"))
    monitoring["generated_file_sha256"]["monitoring_policy.json"] = sha256(policy_path)
    monitoring_path.write_text(
        json.dumps(monitoring, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    registry = json.loads((work / "models/phase3/model_registry.json").read_text(encoding="utf-8"))
    paths = runtime_paths(registry, monitoring)
    import shutil

    output.mkdir(parents=True)
    hashes = {}
    for name in paths:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / name, target)
        hashes[name] = sha256(target)
    manifest = {
        "profile": "public-synthetic-demo",
        "source_commit": "synthetic-generator-v1",
        "synthetic": True,
        "seed": SEED,
        "fictional_plants": [label for _, label, _ in PLANTS],
        "inverters_per_plant": INVERTERS,
        "file_sha256": hashes,
        "excluded_partitions": ["test"],
        "source": "independently generated illustrative equations; no Kaggle records",
    }
    (output / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=SOURCE / "deployment/public_demo/work")
    parser.add_argument(
        "--output", type=Path, default=SOURCE / "deployment/public_demo/artifacts"
    )
    args = parser.parse_args()
    manifest = build(args.work.resolve(), args.output.resolve())
    print(json.dumps({"status": "synthetic_demo_built", "files": len(manifest["file_sha256"])}))


if __name__ == "__main__":
    main()
