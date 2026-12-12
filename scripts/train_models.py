"""CLI entrypoint for Phase 3 linear regression model training."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.training.trainer import run_phase3_training  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 3 model training."""
    parser = argparse.ArgumentParser(
        description="Train Phase 3 baseline, observed OLS, and operational-reference models."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/phase3"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase3"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--phase2-manifest",
        type=Path,
        default=Path("reports/preprocessing_manifest.json"),
    )
    parser.add_argument("--skip-hash-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Execute Phase 3 training and print population summary."""
    args = parse_args()
    result = run_phase3_training(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        raw_dir=args.raw_dir,
        phase2_manifest_path=args.phase2_manifest,
        verify_hashes=not args.skip_hash_check,
    )
    pops = result["training_manifest"]["training_populations"]
    print(
        "Phase 3 training complete:",
        f"models={len(result['registry'])}",
        f"p1_obs={pops['plant_4135001']['observed_generation_rows']}",
        f"p1_ref={pops['plant_4135001']['operational_reference_rows']}",
        f"p2_obs={pops['plant_4136001']['observed_generation_rows']}",
        f"p2_ref={pops['plant_4136001']['operational_reference_rows']}",
    )


if __name__ == "__main__":
    main()
