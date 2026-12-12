"""CLI entrypoint to execute Phase 2 preprocessing, auditing, and EDA generation."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure Matplotlib uses a writable cache directory on restricted Windows environments
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "solarguard_mpl_cache")

from ml.preprocessing.eda import generate_phase2_eda_figures  # noqa: E402
from ml.preprocessing.pipeline import run_preprocessing_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 2 preprocessing execution."""
    parser = argparse.ArgumentParser(
        description="Run SolarGuard AI Phase 2 preprocessing, audit, and EDA figure generation."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--skip-eda", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run preprocessing pipeline and optional EDA figure export."""
    args = parse_args()
    results = run_preprocessing_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        verify_hashes=True,
    )

    counts = results["preprocessing_manifest"]["transformation_counts"]
    print(
        "Preprocessing complete:",
        f"matched={counts['merged_modeling_rows']}",
        f"excluded_gen={counts['excluded_unmatched_generation_rows']}",
        f"weather_only={counts['unused_weather_only_timestamps']}",
        f"train={counts['train_rows']}",
        f"val={counts['validation_rows']}",
        f"test={counts['test_rows']}",
    )

    if not args.skip_eda:
        figures = generate_phase2_eda_figures(
            processed_dir=args.processed_dir,
            figures_dir=args.reports_dir / "figures",
            audit_report=results["data_quality_audit"],
        )
        print(f"Generated {len(figures)} EDA figures in {args.reports_dir / 'figures'}")


if __name__ == "__main__":
    main()
