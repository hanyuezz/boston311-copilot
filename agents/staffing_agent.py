"""Staffing Agent - builds the 2025 crew plan with the hackathon MILP and tests what-if scenarios.

Owner: Hanyue.
- staffing intent: return the recommended plan (90% monthly service target) per department.
- whatif intent: (1) replay the recommended plan under the changed demand, to show whether it
  still holds; (2) re-optimize for the new demand, to show what the city should change.
No LLM is used here: every number comes from the optimization model, so the Report Agent
can only explain numbers that were actually computed (no invented figures).

Output shape (state["staffing"]):
{
  "target": 0.9,
  "departments": {
     "BTDT": {
        "base":   {"crews": [12 ints], "seasonal": [12 ints], "hires": int, "releases": int,
                   "cost_m": float, "on_time": float},
        "scenario_old_plan": {... same keys ...}   # whatif only: base plan under new demand
        "scenario_new_plan": {... same keys ...}   # whatif only: re-optimized plan
     }, ...
  },
  "totals": {"base_cost_m", "base_on_time", ...same for scenario plans when present}
}
"""
from __future__ import annotations

from functools import lru_cache

from agents.forecast_agent import demand_vector
from core.staffing_model import evaluate, optimize
from core.state import DEPARTMENTS, CopilotState

TARGET = 0.90


def _summary(plan: dict, sim, cost: dict) -> dict:
    return {
        "crews": [int(c) for c in plan["crews"]],
        "seasonal": [int(s) for s in plan["seasonal"]],
        "hires": int(plan["hires"].sum()),
        "releases": int(plan["releases"].sum()),
        "cost_m": round(cost["total"] / 1e6, 2),
        "on_time": round(1 - sim.overdue.sum() / sim.demand.sum(), 3),
        "_requests": float(sim.demand.sum()),
        "_overdue": float(sim.overdue.sum()),
    }


@lru_cache(maxsize=8)
def _base_plan(dept: str):
    demand = demand_vector(dept)
    plan = optimize(demand, dept, min_on_time=TARGET)
    return plan


def staffing_agent(state: CopilotState) -> dict:
    depts = state.get("departments") or list(DEPARTMENTS)
    scenario = state.get("scenario") or {}
    is_whatif = state.get("intent") == "whatif" and bool(scenario)
    out = {"target": TARGET, "departments": {}, "totals": {}}

    for dept in depts:
        base_plan = _base_plan(dept)
        sim, cost = evaluate(demand_vector(dept), dept, base_plan)
        entry = {"base": _summary(base_plan, sim, cost)}
        if is_whatif:
            new_demand = demand_vector(dept, scenario)
            sim_old, cost_old = evaluate(new_demand, dept, base_plan)
            entry["scenario_old_plan"] = _summary(base_plan, sim_old, cost_old)
            try:
                new_plan = optimize(new_demand, dept, min_on_time=TARGET)
            except ValueError:  # target not reachable (e.g. huge spike in January, crews fixed)
                new_plan = optimize(new_demand, dept)
                entry["note"] = "The 90% target cannot be met in every month; showing the lowest-cost plan."
            sim_new, cost_new = evaluate(new_demand, dept, new_plan)
            entry["scenario_new_plan"] = _summary(new_plan, sim_new, cost_new)
        out["departments"][dept] = entry

    for key in ["base", "scenario_old_plan", "scenario_new_plan"]:
        parts = [e[key] for e in out["departments"].values() if key in e]
        if parts:
            requests = sum(p["_requests"] for p in parts)
            out["totals"][f"{key}_cost_m"] = round(sum(p["cost_m"] for p in parts), 2)
            out["totals"][f"{key}_on_time"] = round(1 - sum(p["_overdue"] for p in parts) / requests, 3)
    for entry in out["departments"].values():
        for key in ["base", "scenario_old_plan", "scenario_new_plan"]:
            if key in entry:
                entry[key].pop("_requests"); entry[key].pop("_overdue")
    return {"staffing": out}
