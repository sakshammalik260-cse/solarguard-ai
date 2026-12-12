# Phase 4 Financial Scenarios

`AC_POWER` has unconfirmed physical units. The primary result is the native integrated deficit in *native power-unit-hours* and has no physical energy or currency interpretation by itself. Physical and monetary calculations require a **labeled assumption**:

| Scenario | Assumed kW per native power unit |
| --- | ---: |
| Native only | unavailable |
| One native unit assumed to equal one watt | `0.001` |
| One native unit assumed to equal one kilowatt | `1.0` |
| Custom | explicit finite, positive factor |

Under an explicit factor `c`, estimated `kWh = native power-unit-hours * c`. With an explicit finite, nonnegative tariff, hypothetical impact is `estimated kWh * tariff per kWh`. Currency is validated against supported three-letter codes; the demonstration uses INR. **The default run emits native-only results separately for each plant, with null kWh and money.** The optional `--illustrative-tariffs` flag requires explicit physical unit modes for both plants and adds hypothetical INR 4, 6, 8, and 10 per kWh results by plant. These tariffs are examples, not verified plant tariffs. Without coverage, physical unit assumption, or tariff, the corresponding result is unavailable. A combined physical result appears only when both plant conversions are explicit and their tariff and currency match. No exchange rates or annual extrapolations are applied.

Explicit demonstration command from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase4_monitoring.py --output-dir reports\phase4_watt_scenario --plant-1-unit-mode watt --plant-2-unit-mode watt --tariff-inr-per-kwh 8 --illustrative-tariffs
```

This command states a separate one-watt-per-native-unit assumption for **each** plant. A different assumption can be supplied for either plant using `kilowatt` or `custom` and its corresponding `--plant-1-custom-kw-per-native-unit` or `--plant-2-custom-kw-per-native-unit` value.

Synthetic arithmetic check: deficits 400 and 600 native units over a valid 15-minute interval integrate to 125 native power-unit-hours. If one native unit is assumed one watt, that is 0.125 kWh; at an assumed INR 8/kWh, the hypothetical impact is INR 1.00. This fixture is not a dataset observation.

For the five-day validation run, **only under explicit one-watt assumptions for both plants**, the 167,103.62 native power-unit-hours would correspond to about 167.10 kWh and INR 1,336.83 at the hypothetical INR 8/kWh tariff. The one-kilowatt assumption produces a thousandfold different value, illustrating why the unit assumption must accompany every figure. Neither scenario is a verified financial loss or verified recoverable energy.
