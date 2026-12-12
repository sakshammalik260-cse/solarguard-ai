"""Windows-compatible Phase 4 validation monitoring runner."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "solarguard_mpl_cache"))

from ml.analytics.financial import FinancialScenario  # noqa: E402
from ml.monitoring.config import MonitoringPolicy  # noqa: E402
from ml.monitoring.pipeline import run_phase4_monitoring  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 validation monitoring and scenarios")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/phase4")
    parser.add_argument("--window-start", default="2020-06-08 00:00:00")
    parser.add_argument("--window-end-exclusive", default="2020-06-13 00:00:00")
    for label in ("plant-1", "plant-2"):
        parser.add_argument(
            f"--{label}-unit-mode",
            choices=("native", "watt", "kilowatt", "custom"),
            default="native",
        )
        parser.add_argument(f"--{label}-custom-kw-per-native-unit", type=float)
    parser.add_argument("--tariff-inr-per-kwh", type=float)
    parser.add_argument("--illustrative-tariffs", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    scenarios = {
        4135001: FinancialScenario(
            mode=args.plant_1_unit_mode,
            conversion_kw_per_native_unit=args.plant_1_custom_kw_per_native_unit,
            tariff_per_kwh=args.tariff_inr_per_kwh,
        ),
        4136001: FinancialScenario(
            mode=args.plant_2_unit_mode,
            conversion_kw_per_native_unit=args.plant_2_custom_kw_per_native_unit,
            tariff_per_kwh=args.tariff_inr_per_kwh,
        ),
    }
    result = run_phase4_monitoring(
        root=ROOT,
        output_dir=args.output_dir,
        policy=MonitoringPolicy(),
        window_start=args.window_start,
        window_end_exclusive=args.window_end_exclusive,
        plant_scenarios=scenarios,
        illustrative_tariffs=args.illustrative_tariffs,
        create_figures=not args.skip_figures,
    )
    print(
        "Phase 4 validation monitoring complete:",
        f"eligible={result['plant_summary']['overall']['eligible_count']}",
        f"events={len(result['events'])}",
        f"covered_intervals={result['energy']['covered_inverter_intervals']}",
    )


if __name__ == "__main__":
    main()
