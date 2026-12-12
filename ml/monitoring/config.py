"""Typed, versioned Phase 4 policy and model routing contracts."""

import math
from dataclasses import asdict, dataclass
from typing import Literal

MODEL_IDS = {
    4135001: ("M1_plant_1_slr_observed", "R1_plant_1_slr_operational_ref"),
    4136001: ("M3_plant_2_slr_observed", "R3_plant_2_slr_operational_ref"),
}
REFERENCE_ALTERNATIVES = {
    4135001: "R2_plant_1_mlr_operational_ref",
    4136001: "R4_plant_2_mlr_operational_ref",
}
IRRADIATION_BINS = (
    (0.01, 0.05, "b01_05"),
    (0.05, 0.10, "b05_10"),
    (0.10, 0.20, "b10_20"),
    (0.20, math.inf, "b20_plus"),
)
CALIBRATION_FOLDS = (
    ("2020-05-29", "2020-06-02"),
    ("2020-06-02", "2020-06-05"),
    ("2020-06-05", "2020-06-08"),
)
SIGNALS = ("statistical_deviation", "reference_gap", "zero_output")
Status = Literal[
    "no_unusual_deviation_detected",
    "potential_underperformance",
    "persistent_potential_underperformance",
    "insufficient_irradiation",
    "missing_data",
    "unsupported_input",
    "insufficient_evidence",
]


@dataclass(frozen=True)
class MonitoringPolicy:
    """Provisional policy; every sensitivity run records its exact values."""

    irradiation_cutoff: float = 0.05
    lower_tail_quantile: float = 0.05
    persistence_observations: int = 3
    relative_gap_floor_pct: float = 10.0
    denominator_scale_fraction: float = 0.01
    absolute_deficit_scale_fraction: float = 0.05
    min_bin_observations: int = 200
    min_bin_timestamps: int = 20
    min_bin_days: int = 3
    nominal_interval_minutes: int = 15
    policy_version: str = "0.4.0-provisional"

    def __post_init__(self) -> None:
        for name in ("denominator_scale_fraction", "absolute_deficit_scale_fraction"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (not math.isfinite(value) or not 0 < value <= 1)
            ):
                raise ValueError(f"{name} must be a finite fraction in (0, 1]")
        for name in ("min_bin_observations", "min_bin_timestamps", "min_bin_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(self.nominal_interval_minutes, int)
            or isinstance(self.nominal_interval_minutes, bool)
            or self.nominal_interval_minutes != 15
        ):
            raise ValueError("nominal_interval_minutes must be 15")
        if not isinstance(self.persistence_observations, int) or isinstance(
            self.persistence_observations, bool
        ):
            raise ValueError("persistence_observations must be an integer")
        if self.irradiation_cutoff not in (0.01, 0.05, 0.10, 0.20):
            raise ValueError("irradiation_cutoff must be an approved candidate")
        if self.lower_tail_quantile not in (0.025, 0.05, 0.10):
            raise ValueError("lower_tail_quantile must be an approved candidate")
        if self.persistence_observations not in (2, 3, 4):
            raise ValueError("persistence_observations must be 2, 3, or 4")
        if (
            isinstance(self.relative_gap_floor_pct, bool)
            or not isinstance(self.relative_gap_floor_pct, (int, float))
            or (not math.isfinite(self.relative_gap_floor_pct) or self.relative_gap_floor_pct < 0)
        ):
            raise ValueError("relative gap floor must be finite and nonnegative")
        if self.policy_version != "0.4.0-provisional":
            raise ValueError("unsupported monitoring policy version")

    def as_dict(self) -> dict:
        return asdict(self)


def irradiation_bin(value: float) -> str | None:
    """Assign a supported daytime irradiation value to a left-closed bin."""
    if not math.isfinite(value):
        return None
    for lower, upper, label in IRRADIATION_BINS:
        if lower <= value < upper:
            return label
    return None
