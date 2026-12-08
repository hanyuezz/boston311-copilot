"""Forecast Agent - returns 2025 monthly demand for the requested departments and months.

Owner: Ruoxi.
Reads data/forecast_2025.csv from the hackathon and applies any what-if multipliers
from the Router. Each row also carries the 2023 and 2024 actuals for the same department
and month (data/monthly_demand.csv) and the percent change from 2024 to the 2025 forecast,
computed here so the Report Agent's LLM never does arithmetic.
New row fields (Dec 8, Ruoxi; existing fields unchanged): actual_2023, actual_2024,
change_vs_2024_pct. A field is left out when the actual is missing.
Past-year comparison added with help from Claude (AI-assisted), reviewed by Ruoxi.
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


@lru_cache(maxsize=1)
def load_actuals() -> dict:
    """{(department, year, month): requests} from the 2023-2024 actuals."""
    df = pd.read_csv(DATA / "monthly_demand.csv")
    return {(r.department, int(r.year), int(r.month)): int(r.requests) for r in df.itertuples()}


def past_years(dept: str, month: int, forecast: int) -> dict:
    """Past actuals for one department and month, plus the change from 2024 to 2025."""
    actuals = load_actuals()
    out = {}
    for year in (2023, 2024):
        value = actuals.get((dept, year, month))
        if value is not None:
            out[f"actual_{year}"] = value
    last = out.get("actual_2024")
    if last:
        out["change_vs_2024_pct"] = round((forecast - last) / last * 100, 1)
    return out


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
                         "scenario_requests": round(base * factor),
                         **past_years(dept, month, base)})
    return {"forecast": rows}


def demand_vector(dept: str, scenario: dict | None = None) -> list[float]:
    """Full 12-month demand for one department (used by the Staffing Agent)."""
    df = load_forecast()
    d = df[df.department == dept].sort_values("month")
    factors = (scenario or {}).get(dept, {})
    return [float(r.forecast_requests) * factors.get(int(r.month), 1.0) for r in d.itertuples()]
