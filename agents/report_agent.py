"""Report Agent - writes the final answer from the numbers the other agents computed.

Owner: Ruoxi.
Grounding rule: the LLM only receives a JSON "facts" block and must not use any other
numbers. If every LLM fails, a template answer is built from the same facts.
Routing: staffing / what-if answers need trade-off reasoning -> "reason" (GPT-4.1 first);
forecast answers are table-to-text summaries -> "summarize" (Gemini first).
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
recommendation when the question is about staffing or a scenario."""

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
        facts["service_target"] = f"{int(st['target'] * 100)}% of each month's requests closed that month"
        facts["totals"] = st["totals"]
        facts["plans"] = {}
        for dept, e in st["departments"].items():
            item = {k: _plan_facts(v) for k, v in e.items() if isinstance(v, dict)}
            if e.get("note"):
                item["note"] = e["note"]
            facts["plans"][DEPARTMENTS[dept]] = item
    return facts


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
