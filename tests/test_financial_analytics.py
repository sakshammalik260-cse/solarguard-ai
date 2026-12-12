"""Explicit conversion and tariff contract fixtures."""

import pytest

from ml.analytics.financial import (
    FinancialScenario,
    build_plant_financial_scenarios,
    calculate_financial_scenario,
)


def test_manual_watt_fixture_and_native_mode() -> None:
    watt = calculate_financial_scenario(
        125.0, FinancialScenario(mode="watt", tariff_per_kwh=8.0, currency="INR")
    )
    assert watt["estimated_kwh"] == pytest.approx(0.125)
    assert watt["hypothetical_financial_impact"] == pytest.approx(1.0)
    native = calculate_financial_scenario(125.0, FinancialScenario())
    assert native["estimated_kwh"] is None
    assert native["hypothetical_financial_impact"] is None


def test_missing_coverage_and_zero_tariff() -> None:
    assert (
        calculate_financial_scenario(None, FinancialScenario(mode="watt"))["status"]
        == "unavailable_no_eligible_intervals"
    )
    assert (
        calculate_financial_scenario(125, FinancialScenario(mode="kilowatt", tariff_per_kwh=0))[
            "hypothetical_financial_impact"
        ]
        == 0
    )


@pytest.mark.parametrize("tariff", [-1, float("nan"), float("inf")])
def test_invalid_tariff_rejected(tariff: float) -> None:
    with pytest.raises(ValueError):
        FinancialScenario(mode="watt", tariff_per_kwh=tariff)


def test_custom_factor_and_currency_validation() -> None:
    with pytest.raises(ValueError):
        FinancialScenario(mode="custom", conversion_kw_per_native_unit=0)
    with pytest.raises(ValueError):
        FinancialScenario(mode="watt", currency="BAD")
    custom = calculate_financial_scenario(
        2, FinancialScenario(mode="custom", conversion_kw_per_native_unit=0.5, tariff_per_kwh=4)
    )
    assert custom["estimated_kwh"] == pytest.approx(1)
    assert custom["hypothetical_financial_impact"] == pytest.approx(4)


def test_default_and_one_plant_assumption_cannot_enable_other_plant_or_combined() -> None:
    native = {4135001: 100.0, 4136001: 200.0}
    default = build_plant_financial_scenarios(native)
    assert len(default) == 2
    assert all(item["estimated_kwh"] is None for item in default)
    assert all(item["hypothetical_financial_impact"] is None for item in default)

    one_plant = build_plant_financial_scenarios(
        native, {4135001: FinancialScenario(mode="watt", tariff_per_kwh=8)}
    )
    assert len(one_plant) == 2
    assert one_plant[0]["estimated_kwh"] == pytest.approx(0.1)
    assert one_plant[1]["estimated_kwh"] is None
    assert one_plant[1]["hypothetical_financial_impact"] is None


@pytest.mark.parametrize("mismatch", ["tariff", "currency"])
def test_incompatible_scenarios_do_not_combine(mismatch: str) -> None:
    second = FinancialScenario(
        mode="kilowatt",
        tariff_per_kwh=6 if mismatch == "tariff" else 8,
        currency="USD" if mismatch == "currency" else "INR",
    )
    output = build_plant_financial_scenarios(
        {4135001: 100, 4136001: 200},
        {4135001: FinancialScenario(mode="watt", tariff_per_kwh=8), 4136001: second},
    )
    assert len(output) == 2
    assert all(item["plant_id"] != "combined_explicit_assumptions" for item in output)


def test_compatible_explicit_scenarios_reconcile_to_plant_results() -> None:
    output = build_plant_financial_scenarios(
        {4135001: 100, 4136001: 200},
        {
            4135001: FinancialScenario(mode="watt", tariff_per_kwh=8),
            4136001: FinancialScenario(mode="kilowatt", tariff_per_kwh=8),
        },
    )
    assert len(output) == 3
    combined = output[-1]
    assert combined["plant_id"] == "combined_explicit_assumptions"
    assert combined["estimated_kwh"] == pytest.approx(
        output[0]["estimated_kwh"] + output[1]["estimated_kwh"]
    )
    assert combined["hypothetical_financial_impact"] == pytest.approx(
        output[0]["hypothetical_financial_impact"] + output[1]["hypothetical_financial_impact"]
    )


def test_finite_inputs_that_overflow_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        calculate_financial_scenario(
            1e308, FinancialScenario(mode="custom", conversion_kw_per_native_unit=1e308)
        )
    with pytest.raises(ValueError, match="non-finite"):
        calculate_financial_scenario(
            1e308, FinancialScenario(mode="kilowatt", tariff_per_kwh=1e308)
        )


def test_empty_and_single_plant_populations_do_not_combine() -> None:
    assert build_plant_financial_scenarios({}) == []
    result = build_plant_financial_scenarios(
        {4135001: 100.0}, {4135001: FinancialScenario(mode="watt", tariff_per_kwh=8)}
    )
    assert len(result) == 1
    assert result[0]["plant_id"] == 4135001
