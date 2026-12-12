"""Explicit unit assumptions and hypothetical tariff scenarios."""

import math
from dataclasses import asdict, dataclass, replace
from typing import Literal

Mode = Literal["native", "watt", "kilowatt", "custom"]
SUPPORTED_CURRENCIES = frozenset({"INR", "USD", "EUR", "GBP"})


@dataclass(frozen=True)
class FinancialScenario:
    mode: Mode = "native"
    conversion_kw_per_native_unit: float | None = None
    tariff_per_kwh: float | None = None
    currency: str = "INR"

    def __post_init__(self) -> None:
        if self.mode not in ("native", "watt", "kilowatt", "custom"):
            raise ValueError("Unsupported unit assumption mode")
        if self.currency not in SUPPORTED_CURRENCIES:
            raise ValueError("Unsupported currency code")
        if self.tariff_per_kwh is not None and (
            isinstance(self.tariff_per_kwh, bool)
            or not isinstance(self.tariff_per_kwh, (int, float))
            or not math.isfinite(self.tariff_per_kwh)
            or self.tariff_per_kwh < 0
        ):
            raise ValueError("Tariff must be finite and nonnegative")
        if self.mode == "custom" and (
            self.conversion_kw_per_native_unit is None
            or isinstance(self.conversion_kw_per_native_unit, bool)
            or not isinstance(self.conversion_kw_per_native_unit, (int, float))
            or not math.isfinite(self.conversion_kw_per_native_unit)
            or self.conversion_kw_per_native_unit <= 0
        ):
            raise ValueError("Custom conversion must be finite and positive")
        if self.mode != "custom" and self.conversion_kw_per_native_unit is not None:
            raise ValueError("Conversion factor is only supplied in custom mode")

    @property
    def factor(self) -> float | None:
        return {"native": None, "watt": 0.001, "kilowatt": 1.0}.get(
            self.mode, self.conversion_kw_per_native_unit
        )


def calculate_financial_scenario(
    native_power_unit_hours: float | None, scenario: FinancialScenario
) -> dict:
    """Return null physical and monetary results unless coverage and assumptions exist."""
    if native_power_unit_hours is not None and (
        isinstance(native_power_unit_hours, bool)
        or not isinstance(native_power_unit_hours, (int, float))
        or not math.isfinite(native_power_unit_hours)
        or native_power_unit_hours < 0
    ):
        raise ValueError("Native integrated deficit must be finite and nonnegative")
    factor = scenario.factor
    kwh = (
        native_power_unit_hours * factor if native_power_unit_hours is not None and factor else None
    )
    impact = (
        kwh * scenario.tariff_per_kwh
        if kwh is not None and scenario.tariff_per_kwh is not None
        else None
    )
    if (kwh is not None and not math.isfinite(kwh)) or (
        impact is not None and not math.isfinite(impact)
    ):
        raise ValueError("Financial scenario arithmetic produced a non-finite result")
    return {
        **asdict(scenario),
        "effective_conversion_kw_per_native_unit": factor,
        "native_power_unit_hours": native_power_unit_hours,
        "estimated_kwh": kwh,
        "hypothetical_financial_impact": impact,
        "status": (
            "unavailable_no_eligible_intervals"
            if native_power_unit_hours is None
            else "native_only"
            if factor is None
            else "energy_only_tariff_unspecified"
            if scenario.tariff_per_kwh is None
            else "hypothetical_scenario"
        ),
    }


def build_plant_financial_scenarios(
    native_by_plant: dict[int, float | None],
    scenarios: dict[int, FinancialScenario] | None = None,
    illustrative_tariffs: bool = False,
) -> list[dict]:
    """Keep physical results plant-specific unless both assumptions are compatible."""
    assumptions = scenarios or {}
    if not native_by_plant:
        return []
    if set(assumptions) - set(native_by_plant):
        raise ValueError("Financial scenario contains an unsupported plant")
    if illustrative_tariffs and (
        set(assumptions) != set(native_by_plant)
        or any(item.mode == "native" for item in assumptions.values())
    ):
        raise ValueError("Illustrative tariffs require explicit physical units for both plants")
    results: list[dict] = []
    for plant_id, native in native_by_plant.items():
        assumption = assumptions.get(plant_id, FinancialScenario())
        results.append({"plant_id": plant_id, **calculate_financial_scenario(native, assumption)})
        if illustrative_tariffs:
            for tariff in (4.0, 6.0, 8.0, 10.0):
                example = replace(assumption, tariff_per_kwh=tariff)
                results.append(
                    {
                        "plant_id": plant_id,
                        "illustrative_tariff": True,
                        **calculate_financial_scenario(native, example),
                    }
                )
    physical = [assumptions.get(pid, FinancialScenario()) for pid in native_by_plant]
    if (
        set(native_by_plant) == {4135001, 4136001}
        and all(item.factor is not None for item in physical)
        and all(native is not None for native in native_by_plant.values())
    ):
        same_currency = len({item.currency for item in physical}) == 1
        same_tariff = len({item.tariff_per_kwh for item in physical}) == 1
        if same_currency and same_tariff:
            combined_kwh = sum(
                native * assumption.factor
                for native, assumption in zip(native_by_plant.values(), physical, strict=True)
            )
            if not math.isfinite(combined_kwh):
                raise ValueError("Combined financial energy is non-finite")
            tariff = physical[0].tariff_per_kwh
            combined_impact = combined_kwh * tariff if tariff is not None else None
            if combined_impact is not None and not math.isfinite(combined_impact):
                raise ValueError("Combined financial impact is non-finite")
            results.append(
                {
                    "plant_id": "combined_explicit_assumptions",
                    "mode": "plant_specific_explicit",
                    "currency": physical[0].currency,
                    "tariff_per_kwh": tariff,
                    "estimated_kwh": combined_kwh,
                    "hypothetical_financial_impact": combined_impact,
                    "plant_conversion_factors": {
                        str(pid): assumption.factor
                        for pid, assumption in zip(native_by_plant, physical, strict=True)
                    },
                    "status": "hypothetical_scenario"
                    if tariff is not None
                    else "energy_only_tariff_unspecified",
                }
            )
    return results
