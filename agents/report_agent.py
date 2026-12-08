"""Report Agent - writes the final answer from the numbers the other agents computed.

Owner: Ruoxi.
Grounding rule: the LLM only receives a JSON "facts" block and must not use any other
numbers. If every LLM fails, a template answer is built from the same facts.
Routing: staffing / what-if answers need trade-off reasoning -> "reason" (GPT-4.1 first);
forecast answers are table-to-text summaries -> "summarize" (Gemini first).
Service target / budget facts and their template lines were added by Hanyue on Dec 7
(AI-assisted with Claude, reviewed by the team).
TODO (Ruoxi): tune the prompts and templates, add 2023-2024 comparisons once the Forecast
Agent provides them, and write the edge-case replies (see the shared test sheet).
"""
from __future__ import annotations

import json

from core.llm import AllModelsFailed, ask
from core.state import DEPARTMENTS, CopilotState

MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

SYSTEM = """You are an assistant for Boston 311 managers. Answer the question using ONLY the
numbers in FACTS. Never invent numbers, districts, dates or departments. If FACTS cannot
answer part of the question, say so plainly. Write 3-6 short sentences or a short list,
in plain English, money in $ millions, rates as percentages. End with one practical
recommendation when the question is about staffing or a scenario.
If FACTS has "plan_settings", explain the trade-off with those numbers: what the user's
service target costs compared with the default, what the budget can buy, or how much money
is missing. Each key name says which plan a number belongs to: keep numbers with their own
plan, and do not add, subtract or compare amounts yourself - use the differences given.
Mention that the target is a monthly minimum while on-time rates are for the whole year.
Only call an amount a "budget" if FACTS has plan_settings.budget; every other amount is the cost
of a plan, not a budget."""

SCOPE_REPLY = (
    "I can help with three things for Boston 311 in 2025:\n"
    "- **Report a problem**, e.g. \"There's a big pothole on Centre St.\"\n"
    "- **Demand forecasts** by department and month, e.g. \"How many Parks requests in July?\"\n"
    "- **Crew plans and what-if scenarios**, e.g. \"What if a snowstorm doubles Public Works "
    "requests in February?\""
)


def report_agent(state: CopilotState) -> dict:
    intent = state.get("intent", "other")
    notes = state.get("notes") or []
    trace = list(state.get("trace") or [])

    if intent == "other":
        caveat = ("\n\n_" + " ".join(notes) + "_") if notes else ""
        return {"answer": SCOPE_REPLY + caveat, "trace": trace}
    if intent == "intake":
        return {"answer": _intake_reply(state.get("intake") or {}), "trace": trace}

    facts = build_facts(state)
    task = "reason" if intent in ("staffing", "whatif") else "summarize"
    user = f"QUESTION: {state.get('question')}\n\nFACTS:\n{json.dumps(facts, indent=1)}"
    try:
        answer, _ = ask(task, SYSTEM, user, agent="report", trace=trace, max_tokens=500)
    except AllModelsFailed:
        answer = template_answer(intent, facts)
    if notes:
        answer += "\n\n_Note: " + " ".join(notes) + "_"
    return {"answer": answer, "trace": trace}


def build_facts(state: CopilotState) -> dict:
    facts = {"intent": state.get("intent")}
    if state.get("forecast"):
        facts["forecast_2025"] = [
            {"department": DEPARTMENTS[r["department"]], "month": MONTH[r["month"] - 1],
             "requests": r["requests"],
             **({"scenario_requests": r["scenario_requests"]}
                if r["scenario_requests"] != r["requests"] else {})}
            for r in state["forecast"]]
    st = state.get("staffing")
    if st:
        facts["service_target"] = _target_text(st.get("target"))
        settings = _settings_facts(st.get("settings") or {}, st.get("target"))
        if settings:
            facts["plan_settings"] = settings
        facts["totals"] = st["totals"]
        t = st["totals"]
        if "scenario_new_plan_cost_m" in t:  # computed here so the LLM never subtracts
            facts["cost_differences_$M"] = {
                "scenario_keep_old_plan_minus_normal": round(t["scenario_old_plan_cost_m"] - t["base_cost_m"], 2),
                "scenario_re_planned_minus_normal": round(t["scenario_new_plan_cost_m"] - t["base_cost_m"], 2),
                "re_planned_minus_keep_old_plan": round(t["scenario_new_plan_cost_m"] - t["scenario_old_plan_cost_m"], 2)}
        facts["plans"] = {}
        for dept, e in st["departments"].items():
            item = {k: _plan_facts(v) for k, v in e.items() if isinstance(v, dict)}
            if e.get("note"):
                item["note"] = e["note"]
            facts["plans"][DEPARTMENTS[dept]] = item
    return facts


def _money(m: float) -> str:
    """$ millions as people say it: 14.6 -> "$14.60M", 0.5 -> "$0.50M", 0.000001 -> "$1"."""
    return f"${m:,.2f}M" if m >= 0.01 else f"${m * 1e6:,.0f}"


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def _target_text(target) -> str:
    if target is None:
        return "no monthly service target (lowest-cost plan)"
    return f"{_pct(target)} of each month's requests closed that month (Feb-Dec)"


def _settings_facts(s: dict, target) -> dict:
    """Plain-language facts about a user-set service target and/or budget ({} if neither).
    Every difference is computed here, so the LLM never has to do arithmetic or guess which
    number belongs to which plan. Costs are for the normal 2025 forecast (no what-if change)."""
    requested, budget = s.get("requested_target"), s.get("budget_m")
    if requested is None and budget is None:
        return {}
    default = _pct(s.get("default_target", 0.9))
    default_cost = s.get("default_target_cost_m")
    chosen = _pct(target) if target is not None else "no monthly target"
    diff =lambda a, b: round(a - b, 2) if a is not None and b is not None else None
    out = {"all_costs_here_are_for": "the normal 2025 forecast, before any what-if change",
           "target_meaning": "monthly minimum share of requests closed in the month they arrive "
                             "(Feb-Dec); yearly on-time rates are higher than this minimum",
           "cost_includes": "crews, hiring and training, releases, Parks seasonal crews, "
                            "and penalties for late requests",
           f"cost_with_default_{default}_target_$M": default_cost}
    if requested is not None:
        out["target_the_user_asked_for"] = _pct(requested)
        user_cost = s.get("requested_target_cost_m")
        out[f"cost_with_user_{_pct(requested)}_target_$M"] = user_cost
        extra = diff(user_cost, default_cost)
        if extra is not None and requested != s.get("default_target", 0.9):
            out[f"extra_cost_of_{_pct(requested)}_vs_{default}_$M"] = extra
        if not s.get("target_met", True):
            out["target_reachable"] = "no, not in every month; see the department notes"
    if budget is not None:
        out["budget"] = _money(budget)
        out["budget_is_enough"] = s.get("budget_fits")
        out["lowest_possible_cost_$M (no monthly target)"] = s.get("min_cost_m")
        if s.get("budget_fits"):
            out["best_target_within_budget"] = chosen
            out["cost_of_recommended_plan_$M"] = s.get("chosen_cost_m")
            out["money_left_$M"] = diff(budget, s.get("chosen_cost_m"))
        else:
            out["recommended_plan"] = "the lowest-cost plan, which is still over budget"
            out["money_missing_$M"] = s.get("budget_gap_m")
        if default_cost is not None and default_cost > budget:
            out[f"money_missing_for_default_{default}_target_$M"] = diff(default_cost, budget)
    return {k: v for k, v in out.items() if v is not None}


def _plan_facts(p: dict) -> dict:
    crews = [c + s for c, s in zip(p["crews"], p["seasonal"])]
    return {"crews_by_month": dict(zip(MONTH, crews)), "seasonal_crew_months": sum(p["seasonal"]),
            "hires": p["hires"], "releases": p["releases"], "cost_$M": p["cost_m"],
            "on_time_rate": f"{p['on_time']:.1%}"}


def template_answer(intent: str, facts: dict) -> str:
    """Plain answer from the facts when no LLM is reachable."""
    lines = []
    if intent == "forecast" and facts.get("forecast_2025"):
        lines.append("**2025 forecast (requests per month):**")
        for r in facts["forecast_2025"][:24]:
            lines.append(f"- {r['department']}, {r['month']}: {r['requests']:,}")
    ps = facts.get("plan_settings") or {}
    find = lambda prefix: next((v for k, v in ps.items() if k.startswith(prefix)), None)
    if "budget" in ps:
        if ps.get("budget_is_enough"):
            target = ps["best_target_within_budget"]
            lines.append(f"**Budget {ps['budget']}:** the best plan within it uses "
                         f"{target + ' as the monthly target' if target[0].isdigit() else target} "
                         f"and costs ${ps['cost_of_recommended_plan_$M']}M.")
        else:
            lines.append(f"**Budget {ps['budget']} is not enough:** the lowest-cost plan needs "
                         f"${find('lowest_possible_cost_$M')}M (${ps.get('money_missing_$M')}M more).")
    elif "target_the_user_asked_for" in ps:
        t = ps["target_the_user_asked_for"]
        lines.append(f"**Service target {t}:** ${find('cost_with_user_')}M, compared with "
                     f"${find('cost_with_default_')}M for the default target.")
    plans = facts.get("plans") or {}
    for dept, item in plans.items():
        b = item.get("base")
        if b:
            lines.append(f"**{dept}:** recommended plan costs ${b['cost_$M']}M, "
                         f"{b['on_time_rate']} on time, {b['hires']} hires, {b['releases']} releases.")
        old, new = item.get("scenario_old_plan"), item.get("scenario_new_plan")
        if old and new:
            lines.append(f"- Under the scenario, keeping this plan gives {old['on_time_rate']} on time "
                         f"(${old['cost_$M']}M); re-planning gives {new['on_time_rate']} "
                         f"(${new['cost_$M']}M, {new['hires']} hires).")
    return "\n".join(lines) or "I could not compute an answer for this question."


def _intake_reply(r: dict) -> str:
    if r.get("follow_up_question") and r.get("confidence") != "high":
        return r["follow_up_question"]
    dept = DEPARTMENTS.get(r.get("department"), "a city department outside the four planned ones")
    loc = f" at **{r['location']}**" if r.get("location") else ""
    queue = f" (queue: {r['queue']})" if r.get("queue") else ""
    return (f"Thanks! I filed this as **{r.get('request_type', 'a service request')}**{loc}. "
            f"It goes to **{dept}**{queue}.")
