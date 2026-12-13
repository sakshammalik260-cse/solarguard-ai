"""Record synthetic Python API responses for browser calculation parity tests."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.main import create_app  # noqa: E402

SOURCE = ROOT / "deployment/public_demo/artifacts"
OUTPUT = ROOT / "frontend/tests/fixtures/staticReference.json"


def cases() -> list[dict]:
    """Cover computations, filters, sampling and pagination with fixed demo inputs."""
    win = "start=2020-06-09T08:00:00&end=2020-06-09T12:00:00"
    return [
        {"path": "/dashboard/overview"},
        {"path": "/plants/4135001/inverters?limit=2&offset=1"},
        {"path": "/models?plant_id=4136001"},
        {"path": "/generation/timeseries?plant_id=4135001&resolution=hour&limit=5&" + win},
        {"path": "/generation/timeseries?plant_id=4135001&resolution=15min&limit=8&" + win},
        {"path": "/monitoring/summary?plant_id=4135001&" + win},
        {"path": "/monitoring/events?semantics=overlaps&limit=5&" + win},
        {"path": "/monitoring/availability?plant_id=4136001&" + win},
        {"path": "/analytics/energy?plant_id=4135001&" + win},
        {"path": "/monitoring/observations?plant_id=4135001&limit=6&offset=3&" + win},
        {"path": "/monitoring/timeseries?plant_id=4135001&resolution=hour&limit=4&" + win},
        {"path": "/monitoring/residuals?plant_id=4135001&residual_type=reference&limit=7&" + win},
        {"path": "/monitoring/residuals?plant_id=4136001&residual_type=observed&limit=7&" + win},
        {"path": "/monitoring/calibration?plant_id=4135001"},
        {"path": "/monitoring/availability-grid?plant_id=4135001&limit=6&offset=7&" + win},
        {"path": "/models/DEMO_M1_plant_1_slr_observed/observations?partition=train&limit=9"},
        {"path": "/models/DEMO_M2_plant_1_mlr_observed/observations?partition=validation&limit=9"},
        {
            "path": "/predict",
            "body": {
                "plant_id": 4135001,
                "model_id": "DEMO_M1_plant_1_slr_observed",
                "features": {"IRRADIATION": 0.5},
            },
        },
        {
            "path": "/predict",
            "body": {
                "plant_id": 4136001,
                "model_id": "DEMO_M3_plant_2_slr_observed",
                "features": {"IRRADIATION": 0.3},
            },
        },
        {
            "path": "/predict/batch",
            "body": {
                "plant_id": 4135001,
                "rows": [{"IRRADIATION": 0.1}, {"IRRADIATION": 0.5}, {"IRRADIATION": 0.8}],
            },
        },
        {
            "path": "/simulator",
            "body": {
                "plant_id": 4135001,
                "baseline": {"IRRADIATION": 0.3},
                "modified": {"IRRADIATION": 0.5},
            },
        },
        {"path": "/analytics/financial", "body": {}},
        {
            "path": "/analytics/financial",
            "body": {
                "scenarios": {
                    "4135001": {"mode": "watt", "tariff_per_kwh": 8},
                    "4136001": {"mode": "watt", "tariff_per_kwh": 8},
                }
            },
        },
        {
            "path": "/analytics/financial",
            "body": {
                "scenarios": {
                    "4135001": {
                        "mode": "custom",
                        "conversion_kw_per_native_unit": 0.002,
                        "tariff_per_kwh": 7,
                    },
                    "4136001": {"mode": "kilowatt", "tariff_per_kwh": 7},
                }
            },
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists():
        raise ValueError("Refusing to overwrite synthetic parity reference")
    manifest = json.loads((SOURCE / "deployment_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("profile") != "public-synthetic-demo" or manifest.get("synthetic") is not True:
        raise ValueError("Only synthetic artifacts may be used as parity source")
    os.environ["APP_EDITION"] = "public_demo"
    os.environ["ARTIFACT_PROFILE"] = "demo"
    os.environ["ARTIFACT_ROOT"] = str(SOURCE)
    get_settings.cache_clear()
    results = []
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        for case in cases():
            method = "POST" if "body" in case else "GET"
            path = "/api/v1" + case["path"]
            response = (
                client.post(path, json=case["body"]) if method == "POST" else client.get(path)
            )
            if response.status_code != 200:
                raise ValueError(
                    f"Synthetic Python reference failed: {case['path']}: {response.text}"
                )
            results.append({**case, "response": response.json()})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(results, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"synthetic_reference_cases": len(results)}))


if __name__ == "__main__":
    main()
