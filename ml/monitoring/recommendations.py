"""Deterministic inspection guidance tied to evidence counts."""

from typing import Any

import pandas as pd


def recommend(group: pd.DataFrame, event_count: int, missing_count: int) -> list[dict[str, Any]]:
    recommendations: list[dict[str, Any]] = []
    zero_count = int(group["zero_output"].sum())
    unsupported = int((group["eligibility_reason"] == "outside_model_training_range").sum())
    if event_count:
        recommendations.append(
            {
                "action": "Inspect inverter operating logs",
                "evidence": f"{event_count} persistent monitoring event(s)",
            }
        )
    if zero_count:
        recommendations.append(
            {
                "action": "Investigate repeated zero generation during sufficient irradiation",
                "evidence": f"{zero_count} eligible zero-output observation(s)",
            }
        )
    if missing_count:
        recommendations.append(
            {
                "action": "Inspect telemetry and data acquisition",
                "evidence": f"{missing_count} expected inverter observation(s) absent",
            }
        )
    if unsupported:
        recommendations.append(
            {
                "action": "Review model applicability",
                "evidence": f"{unsupported} observation(s) outside model training range",
            }
        )
    if not len(group):
        recommendations.append(
            {
                "action": "Request additional measurements",
                "evidence": "No modeling observations in window",
            }
        )
    return recommendations
