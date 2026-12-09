"""Staffing Agent - builds the 2025 crew plan with the hackathon MILP and tests what-if scenarios.

Owner: Hanyue. AI-assisted: drafted with Claude (Anthropic), reviewed by the team.
- staffing intent: return the recommended plan per department. The service target is 90% of
  each month's requests closed that month, or the target the user set ("aim for 95%").
- budget cap ("we only have $14.6M"): search the highest service target whose total cost
  fits the budget; if even the cheapest plan does not fit, say how much is missing.
- whatif intent: (1) replay the recommended plan under the changed demand, to show whether it
  still holds; (2) re-optimize for the new demand, to show what the city should change.
No LLM is used here: every number comes from the optimization model, so the Report Agent
can only explain numbers that were actually computed (no invented figures).

Output shape (state["staffing"]):
{
  "target": 0.9,          # monthly service target the plans use; None = no target (cheapest plan)
  "settings": {           # what the user asked for and what the budget allowed
     "default_target": 0.9, "requested_target": 0.95 or None, "target_met": bool,
     "budget_m": 14.6 or None,
     # only when a target or budget is given (normal 2025 forecast, None if unreachable):
     "default_target_cost_m": float, "requested_target_cost_m": float or None,
     # only when a budget is given:
     "budget_fits": bool, "min_cost_m": float,
     "chosen_cost_m": float, "budget_gap_m": float   # money missing (0 if it fits)
  },
  "departments": {
     "BTDT": {
        "base":   {"crews": [12 ints], "seasonal": [12 ints], "hires": int, "releases": int,
                   "cost_m": float, "on_time": float},
        "scenario_old_plan": {... same keys ...}   # whatif only: base plan under new demand
        "scenario_new_plan": {... same keys ...}   # whatif only: re-optimized plan
        "note": str                                 # optional
     }, ...
  },
  "totals": {"base_cost_m", "base_on_time", ...same for scenario plans when present}
}
"target" is a monthly minimum (Feb-Dec; January crews are fixed). "on_time" is the share of all
2025 requests closed in their month, so it is usually higher than the target.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from agents.forecast_agent import demand_vector
from core.staffing_model import evaluate, optimize
from core.state import DEPARTMENTS, CopilotState

TARGET = 0.90                 # default monthly service target
TARGET_RANGE = (0.50, 0.99)   # targets a user may set (the Router accepts the same range)
STEP = 0.01                   # budget search: try targets from high to low in 1-point steps


def _summary(plan: dict, sim, cost: dict) -> dict:
    return {
        "crews": [int(c) for c in plan["crews"]],
        "seasonal": [int(s) for s in plan["seasonal"]],
        "hires": int(plan["hires"].sum()),
        "releases": int(plan["releases"].sum()),
        "cost_m": round(float(cost["total"]) / 1e6, 2),
        "on_time": round(float(1 - sim.overdue.sum() / sim.demand.sum()), 3),
        "_requests": float(sim.demand.sum()),
        "_overdue": float(sim.overdue.sum()),
    }


@lru_cache(maxsize=1024)
def _base_plan(dept: str, target: Optional[float] = TARGET):
    """Cheapest plan for the 2025 forecast that meets `target` every month (None = no target).
    Raises ValueError if the target cannot be met."""
    return optimize(demand_vector(dept), dept, min_on_time=target)


@lru_cache(maxsize=1024)
def _base_cost_m(depts: tuple, target: Optional[float]) -> Optional[float]:
    """Total cost ($M) of the base plans for these departments; None if the target is unreachable."""
    total = 0.0
    for dept in depts:
        try:
            plan = _base_plan(dept, target)
        except ValueError:
            return None
        # round per department, exactly like the "totals" below, so the same plan never shows
        # two different costs (e.g. $15.27M in the table and $15.28M in the answer)
        total += round(float(evaluate(demand_vector(dept), dept, plan)[1]["total"]) / 1e6, 2)
    return round(total, 2)


def _clean_target(value) -> Optional[float]:
    try:
        value = round(float(value), 2)
    except (TypeError, ValueError):
        return None
    return value if TARGET_RANGE[0] <= value <= TARGET_RANGE[1] else None


def choose_target(depts: list[str], requested: Optional[float], budget_m: Optional[float]):
    """Pick the service target for the plans. Returns (target or None, settings dict).

    No budget: the requested target (or the 90% default).
    Budget: the highest target that fits, searched from the requested target down, or from 99%
    down when no target was given (so "$15M" answers how high the budget can go, not just
    whether 90% fits); otherwise no target (cheapest plan) - and if even that is over budget,
    report the gap.
    """
    target = requested if requested is not None else TARGET
    settings = {"default_target": TARGET, "requested_target": requested, "budget_m": budget_m}
    key = tuple(depts)
    if requested is not None or budget_m is not None:
        settings["default_target_cost_m"] = _base_cost_m(key, TARGET)  # to compare against
        settings["requested_target_cost_m"] = _base_cost_m(key, target)  # None if unreachable
    if budget_m is None:
        return target, settings

    min_cost = _base_cost_m(key, None)
    settings["min_cost_m"] = min_cost
    # Budget only: start at the highest supported target (Dec 9 fix: starting at the 90% default
    # answered "$15M" with 90% although 96% fits). 14 targets x 4 departments take about 2 s.
    candidate = target if requested is not None else TARGET_RANGE[1]
    while candidate >= TARGET_RANGE[0] - 1e-9:
        cost = _base_cost_m(key, candidate)
        if cost is not None and cost <= budget_m:
            settings.update(budget_fits=True, chosen_cost_m=cost, budget_gap_m=0.0)
            return candidate, settings
        candidate = round(candidate - STEP, 2)
    fits = bool(min_cost <= budget_m)
    settings.update(budget_fits=fits, chosen_cost_m=min_cost,
                    budget_gap_m=0.0 if fits else round(min_cost - budget_m, 2))
    return None, settings


def _solve(demand, dept: str, target: Optional[float], cached: bool):
    """Plan for one department; falls back to the cheapest plan if the target is unreachable."""
    try:
        plan = _base_plan(dept, target) if cached else optimize(demand, dept, min_on_time=target)
        return plan, True
    except ValueError:  # target not reachable (e.g. huge spike in January, crews fixed)
        plan = _base_plan(dept, None) if cached else optimize(demand, dept)
        return plan, False


def staffing_agent(state: CopilotState) -> dict:
    depts = state.get("departments") or list(DEPARTMENTS)
    scenario = state.get("scenario") or {}
    is_whatif = state.get("intent") == "whatif" and bool(scenario)
    requested = _clean_target(state.get("service_target"))
    budget = state.get("budget_m")
    budget = float(budget) if isinstance(budget, (int, float)) and budget > 0 else None

    target, settings = choose_target(depts, requested, budget)
    settings["target_met"] = True
    out = {"target": target, "settings": settings, "departments": {}, "totals": {}}
    miss = (f"The {target:.0%} target cannot be met in every month; showing the lowest-cost plan."
            if target is not None else "")

    for dept in depts:
        base_plan, met = _solve(None, dept, target, cached=True)
        sim, cost = evaluate(demand_vector(dept), dept, base_plan)
        entry = {"base": _summary(base_plan, sim, cost)}
        if not met:
            entry["note"] = miss
            settings["target_met"] = False
        if is_whatif:
            new_demand = demand_vector(dept, scenario)
            sim_old, cost_old = evaluate(new_demand, dept, base_plan)
            entry["scenario_old_plan"] = _summary(base_plan, sim_old, cost_old)
            new_plan, met_new = _solve(new_demand, dept, target, cached=False)
            if not met_new:
                entry["note"] = miss.replace("every month", "every month of the scenario")
            sim_new, cost_new = evaluate(new_demand, dept, new_plan)
            entry["scenario_new_plan"] = _summary(new_plan, sim_new, cost_new)
        out["departments"][dept] = entry

    for key in ["base", "scenario_old_plan", "scenario_new_plan"]:
        parts = [e[key] for e in out["departments"].values() if key in e]
        if parts:
            requests = sum(p["_requests"] for p in parts)
            out["totals"][f"{key}_cost_m"] = round(float(sum(p["cost_m"] for p in parts)), 2)
            out["totals"][f"{key}_on_time"] = round(1 - sum(p["_overdue"] for p in parts) / requests, 3)
    for entry in out["departments"].values():
        for key in ["base", "scenario_old_plan", "scenario_new_plan"]:
            if key in entry:
                entry[key].pop("_requests"); entry[key].pop("_overdue")
    return {"staffing": out}
