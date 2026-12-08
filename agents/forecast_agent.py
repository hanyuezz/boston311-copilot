"""Forecast Agent - returns 2025 monthly demand for the requested departments and months.

Owner: Ruoxi.
Starter version (works now): reads data/forecast_2025.csv from the hackathon and applies
any what-if multipliers from the Router.
TODO (Ruoxi): add the 2023-2024 actuals (data/monthly_demand.csv) so answers can compare
2025 with past years; optionally add a simple confidence range around each forecast.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from core.state import DEPARTMENTS, CopilotState

DATA = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=1)
def load_forecast() -> pd.DataFrame:
    return pd.read_csv(DATA / "forecast_2025.csv")


def forecast_agent(state: CopilotState) -> dict:
    depts = state.get("departments") or list(DEPARTMENTS)
    months = state.get("months") or list(range(1, 13))
    scenario = state.get("scenario") or {}
    df = load_forecast()
    rows = []
    for dept in depts:
        for month in months:
            hit = df[(df.department == dept) & (df.month == month)]
            if hit.empty:
                continue
            base = int(hit.forecast_requests.iloc[0])
            factor = scenario.get(dept, {}).get(month, 1.0)
            rows.append({"department": dept, "month": month, "requests": base,
                         "scenario_requests": round(base * factor)})
    return {"forecast": rows}


def demand_vector(dept: str, scenario: dict | None = None) -> list[float]:
    """Full 12-month demand for one department (used by the Staffing Agent)."""
    df = load_forecast()
    d = df[df.department == dept].sort_values("month")
    factors = (scenario or {}).get(dept, {})
    return [float(r.forecast_requests) * factors.get(int(r.month), 1.0) for r in d.itertuples()]
