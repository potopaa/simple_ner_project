"""Estimate monthly inference costs from measured rates and user-supplied prices."""

import math
from typing import Any

from .config import require_positive


def estimate_costs(
    monthly_texts: int,
    sentences_per_second: float,
    compute_price_per_hour: float,
) -> dict[str, Any]:
    """Estimate inference compute cost from the measured rate and hourly price."""
    require_positive("sentences_per_second", sentences_per_second)
    for name, value in {
        "monthly_texts": monthly_texts,
        "compute_price_per_hour": compute_price_per_hour,
    }.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be non-negative and finite.")
    hours = monthly_texts / sentences_per_second / 3600
    local_cost = hours * compute_price_per_hour
    return {
        "monthly_texts": monthly_texts,
        "local_compute_hours": hours,
        "local_variable_cost_usd": local_cost,
        "excludes": [
            "training",
            "idle time",
            "storage",
            "network",
            "taxes",
            "fixed overhead",
        ],
    }
