"""CLI entrypoint for Phase 3 validation evaluation, selection, and visualizations."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "solarguard_mpl_cache")

from ml.evaluation.evaluator import run_phase3_evaluation  # noqa: E402
from ml.evaluation.visualizations import generate_phase3_visualizations  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 3 validation evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 3 models on validation.csv and generate figures."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/phase3"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase3"))
    parser.add_argument(
        "--phase2-manifest",
        type=Path,
        default=Path("reports/preprocessing_manifest.json"),
    )
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Execute Phase 3 validation evaluation and optional figure generation."""
    args = parse_args()
    eval_res = run_phase3_evaluation(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        phase2_manifest_path=args.phase2_manifest,
        verify_hashes=not args.skip_hash_check,
    )
    sel = eval_res["model_selection"]["plants"]
    print(
        "Phase 3 validation evaluation complete:",
        f"P1_selected={sel['plant_4135001']['selected_model_id']}",
        f"P2_selected={sel['plant_4136001']['selected_model_id']}",
    )

    if not args.skip_figures:
        figs = generate_phase3_visualizations(
            processed_dir=args.processed_dir,
            reports_dir=args.reports_dir,
        )
        print(f"Generated {len(figs)} Phase 3 figures in {args.reports_dir / 'figures'}")


if __name__ == "__main__":
    main()
