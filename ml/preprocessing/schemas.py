"""Schema definitions, feature contracts, and constants for SolarGuard AI preprocessing."""

from dataclasses import dataclass
from typing import Literal

DatasetKind = Literal["generation", "weather"]

GENERATION_COLUMNS: tuple[str, ...] = (
    "DATE_TIME",
    "PLANT_ID",
    "SOURCE_KEY",
    "DC_POWER",
    "AC_POWER",
    "DAILY_YIELD",
    "TOTAL_YIELD",
)

GENERATION_NUMERIC_COLUMNS: tuple[str, ...] = (
    "PLANT_ID",
    "DC_POWER",
    "AC_POWER",
    "DAILY_YIELD",
    "TOTAL_YIELD",
)

WEATHER_COLUMNS: tuple[str, ...] = (
    "DATE_TIME",
    "PLANT_ID",
    "SOURCE_KEY",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "IRRADIATION",
)

WEATHER_NUMERIC_COLUMNS: tuple[str, ...] = (
    "PLANT_ID",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "IRRADIATION",
)

NOMINAL_INTERVAL_MINUTES: int = 15
EXPECTED_CALENDAR_START: str = "2020-05-15 00:00:00"
EXPECTED_CALENDAR_END: str = "2020-06-17 23:45:00"

# Common midnight-aligned chronological split boundaries (~70% / 15% / 15%)
TRAIN_END_EXCLUSIVE: str = "2020-06-08 00:00:00"
VAL_END_EXCLUSIVE: str = "2020-06-13 00:00:00"

# Explicitly separated prediction target, model features, diagnostic fields, and context metadata
TARGET_COLUMN: str = "AC_POWER"

SIMPLE_REGRESSION_FEATURES: tuple[str, ...] = ("IRRADIATION",)

MULTIPLE_REGRESSION_FEATURES: tuple[str, ...] = (
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
)

DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "TEMP_DELTA",
    "IS_DAYTIME",
    "IS_DAYTIME_ZERO_AC",
    "DC_TO_AC_RATIO",
    "INTERVAL_MINUTES",
    "MISSING_INTERVAL_COUNT",
    "CONTINUITY_STATUS",
)

CONTEXTUAL_COLUMNS: tuple[str, ...] = (
    "DATE_TIME",
    "PLANT_ID",
    "INVERTER_ID",
    "WEATHER_SOURCE_KEY",
    "HOUR",
    "MINUTE",
    "DAY_OF_WEEK",
    "DATE",
    "SPLIT",
)

# Columns that must never appear in regression input feature sets (prevents target leakage)
FORBIDDEN_MODEL_FEATURES: frozenset[str] = frozenset(
    {
        "AC_POWER",
        "DC_POWER",
        "DAILY_YIELD",
        "TOTAL_YIELD",
        "IS_DAYTIME_ZERO_AC",
        "DC_TO_AC_RATIO",
        "INTERVAL_MINUTES",
        "MISSING_INTERVAL_COUNT",
        "CONTINUITY_STATUS",
        "SPLIT",
        "DATE_TIME",
        "PLANT_ID",
        "INVERTER_ID",
        "WEATHER_SOURCE_KEY",
    }
)

PROCESSED_COLUMN_ORDER: tuple[str, ...] = (
    "DATE_TIME",
    "PLANT_ID",
    "INVERTER_ID",
    "WEATHER_SOURCE_KEY",
    "DC_POWER",
    "AC_POWER",
    "DAILY_YIELD",
    "TOTAL_YIELD",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "IRRADIATION",
    "TEMP_DELTA",
    "IS_DAYTIME",
    "IS_DAYTIME_ZERO_AC",
    "DC_TO_AC_RATIO",
    "INTERVAL_MINUTES",
    "MISSING_INTERVAL_COUNT",
    "CONTINUITY_STATUS",
    "HOUR",
    "MINUTE",
    "DAY_OF_WEEK",
    "DATE",
    "SPLIT",
)

IRRADIATION_SENSITIVITY_THRESHOLDS: tuple[float, ...] = (0.0, 0.01, 0.05, 0.1, 0.2)


@dataclass(frozen=True)
class RawFileSpec:
    """Metadata and validation specification for an immutable raw CSV file."""

    key: str
    filename: str
    plant_id: int
    kind: DatasetKind
    timestamp_format: str
    expected_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    key_columns: tuple[str, ...]
    expected_sha256: str


RAW_FILE_SPECS: tuple[RawFileSpec, ...] = (
    RawFileSpec(
        key="plant_1_generation",
        filename="Plant_1_Generation_Data.csv",
        plant_id=4135001,
        kind="generation",
        timestamp_format="%d-%m-%Y %H:%M",
        expected_columns=GENERATION_COLUMNS,
        numeric_columns=GENERATION_NUMERIC_COLUMNS,
        key_columns=("PLANT_ID", "SOURCE_KEY", "DATE_TIME"),
        expected_sha256="882F75F1C295946633617646CC92343DDB6FB821A2546C82F7E5CC737A13624E",
    ),
    RawFileSpec(
        key="plant_1_weather",
        filename="Plant_1_Weather_Sensor_Data.csv",
        plant_id=4135001,
        kind="weather",
        timestamp_format="%Y-%m-%d %H:%M:%S",
        expected_columns=WEATHER_COLUMNS,
        numeric_columns=WEATHER_NUMERIC_COLUMNS,
        key_columns=("PLANT_ID", "DATE_TIME"),
        expected_sha256="91325041328745C288CB809AEBD8B1B59CDE54284500902EAD1FB393499D6806",
    ),
    RawFileSpec(
        key="plant_2_generation",
        filename="Plant_2_Generation_Data.csv",
        plant_id=4136001,
        kind="generation",
        timestamp_format="%Y-%m-%d %H:%M:%S",
        expected_columns=GENERATION_COLUMNS,
        numeric_columns=GENERATION_NUMERIC_COLUMNS,
        key_columns=("PLANT_ID", "SOURCE_KEY", "DATE_TIME"),
        expected_sha256="9B735E9278774D4D1DD4601047315EF50B3793244D892446F6AABF4FAE63BD37",
    ),
    RawFileSpec(
        key="plant_2_weather",
        filename="Plant_2_Weather_Sensor_Data.csv",
        plant_id=4136001,
        kind="weather",
        timestamp_format="%Y-%m-%d %H:%M:%S",
        expected_columns=WEATHER_COLUMNS,
        numeric_columns=WEATHER_NUMERIC_COLUMNS,
        key_columns=("PLANT_ID", "DATE_TIME"),
        expected_sha256="CAFD80885A51B88521B3301CFFA4E4F013E2516FCB3478B439A81855EDAC3A64",
    ),
)


class DatasetValidationError(ValueError):
    """Raised when raw or intermediate solar data violates schema or integrity rules."""
