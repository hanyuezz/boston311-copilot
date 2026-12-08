"""Router Agent - reads the question, decides which agents run, extracts the parameters.

Owner: Weihe.
Starter version (works now): an LLM extracts intent/departments/months/scenario as JSON;
if every LLM fails, a keyword parser takes over so the app never breaks.
Also extracts optional staffing settings: a service target ("aim for 95%") and a budget cap
("we only have $14.6M") into state keys service_target / budget_m (added by Hanyue, Dec 7;
AI-assisted with Claude, reviewed by the team).
TODO (Weihe): improve the prompt with few-shot examples, use chat history for follow-ups
("and for Parks?"), and measure routing accuracy on the shared test-question sheet.
Dec 8 (Weihe, AI-assisted with Claude): the prompt now lists the 2023-2024 actuals that the
Forecast Agent provides, so past-year questions get intent "forecast" without a "no data" note;
a month list covering all 12 months is stored as [] (= whole year).
"""
from __future__ import annotations

import re

from agents.intake_agent import pending_follow_up
from core.llm import AllModelsFailed, ask, parse_json
from core.state import DEPARTMENTS, INTENTS, CopilotState

SYSTEM = f"""You route questions for a Boston 311 operations assistant.
Data available for 4 departments {DEPARTMENTS}:
- 2025 demand forecast: requests per department per month (so "busiest month" IS answerable);
- 2023 and 2024 actual requests per department per month, to compare 2025 with past years;
- 2025 crew plans from an optimization model, with crews per month, hires, cost in $M and
  on-time rate, for any service target or budget;
- a catalog of 311 request types (for residents reporting a problem).
There is NO data by district, neighborhood, street, week, day or single request type, and
nothing before 2023 or after 2025.
Who handles what (use it to pick the department for one kind of request): PWDx = potholes,
street lights, sidewalks, trash and recycling, illegal dumping, snow; BTDT = parking, traffic
signals, signs, abandoned vehicles; PARK = trees, parks, playgrounds; ISD = housing, building
and sanitary code, rodents. Street lights (outages too) are Public Works, NOT Transportation.

Return a JSON object with:
- "intent": one of {INTENTS}
  intake = a resident describing a problem to report, or answering the assistant's follow-up
  question about a problem they reported; forecast = request volumes (the 2025 forecast or
  the 2023-2024 actuals, "compared with last year" included);
  staffing = crews/staff needed, the crew plan, a service target or a budget for crews;
  whatif = a hypothetical change in demand;
  other = ONLY greetings, thanks, and off-topic questions (weather, sports, news).
  A volume or crew question at a level the data does not have (a neighborhood, a week or a
  day, one request type such as potholes, a year after 2025) is still "forecast" or "staffing"
  (a question about crews stays "staffing", even for a year we do not have): answer it with
  the closest data (the department that handles it, citywide, by month, 2025) and say what is
  missing in "notes". Example: "How many potholes in Dorchester next week?"
  -> intent "forecast", departments ["PWDx"], months [], notes ["No neighborhood data: numbers
  are citywide.", "No weekly data: forecasts are monthly.", "Forecasts count all Public Works
  requests, not potholes only."]
  Follow-ups: a short question after an earlier one ("And Parks?", "What about August?",
  "What about triple?") keeps the earlier question's intent and settings and changes only
  what it names.
- "departments": list of department codes mentioned (empty list = all four)
- "months": list of month numbers 1-12 mentioned (empty list = all months)
- "scenario": for whatif only, demand multipliers by department, then by month:
  {{"PWDx": {{"2": 2.0}}}} means Public Works demand x2.0 in February. Always nest a
  month object under each department, never a bare number.
  ("doubles" = 2.0, "+30%" = 1.3, "drops by half" = 0.5). Use "ALL" as the department
  code if no department is named and month "0" if no month is named.
- "service_target": only if the user sets an on-time / service target for the crew plan,
  as a share between 0.5 and 0.99 ("aim for 95%" = 0.95). A percent that changes demand is
  NOT a target. Leave the key out otherwise.
- "budget_usd": only if the user gives a budget or cost cap for the crews, as a whole number
  of US dollars ("only $14.6M" = 14600000, "$500K" = 500000, "$1" = 1). Leave the key out
  otherwise.
- "notes": usually []. Add a short caveat ONLY for something the CURRENT question itself asks
  for that the data does not have (a district, a week or day, one request type, year 2026).
  Do not copy the example above. A follow-up such as "And Parks?" or "What about August?"
  asks for nothing missing: notes []. Monthly demand (2023-2024 actuals and the 2025 forecast),
  yearly totals (added up from the months), crew plans and their costs (the cheapest plan
  included), service targets and budgets ARE available: never add a note about them.
  Never add a note only to say that data is for 2025 when the question names no other year.
  Example: "How many ISD requests were there in 2023?" -> notes [].
"""

DEPT_KEYWORDS = {
    "PWDx": ["public works", "pwd", "pothole", "trash", "street light", "sidewalk", "snow"],
    "BTDT": ["transportation", "btdt", "parking", "traffic", "signal"],
    "PARK": ["park", "tree", "playground"],
    "ISD": ["inspection", "isd", "housing", "building", "rodent", "inspectional"],
}
# "aim for 95%", "95% on time", "service target of 92%": a percent next to a target word
TARGET_RE = re.compile(
    r"(?:target|aim|goal|on[- ]time|service level)\D{0,25}?(?P<a>\d{2,3}(?:\.\d+)?)\s*%"
    r"|(?<![+\d-])(?P<b>\d{2,3}(?:\.\d+)?)\s*%\s*(?:on[- ]time|target|service)")
# "$14.6M", "$14.6 million", "budget of 14.6 million", "$500k"
BUDGET_RE = re.compile(
    r"\$\s*(?P<a>\d+(?:\.\d+)?)\s*(?P<ua>m\b|million|k\b|thousand)?"
    r"|(?:budget|cap)\D{0,15}?(?P<b>\d+(?:\.\d+)?)\s*(?P<ub>million|m\b)")
CREW_RE = re.compile(r"\b(?:crews?|staff(?:ing)?|hires?|hiring)\b")
PERCENT_RE = re.compile(r"\d\s*(?:%|percent\b|pct\b)|％", re.IGNORECASE)
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]


def router_agent(state: CopilotState) -> dict:
    question = (state.get("question") or "").strip()
    trace = list(state.get("trace") or [])
    if not question:
        return {"intent": "other", "departments": [], "months": [], "scenario": {},
                "notes": ["Empty question."], "trace": trace}
    history = state.get("history") or []
    try:
        context = "\n".join(f"{t['role']}: {t['content']}" for t in history[-4:])
        user = (f"Earlier conversation:\n{context}\n\n" if context else "") + f"Question: {question}"
        text, _ = ask("classify", SYSTEM, user, agent="router", trace=trace, json_mode=True,
                      max_tokens=300)
        parsed = _validate(parse_json(text))
        # gpt-4o-mini sometimes copies the prompt's "aim for 95%" into a follow-up that names no
        # target (2 of 5 runs of "And for Inspectional Services?", Dec 8): keep a target only if
        # the user wrote a percent in this question or an earlier one.
        said = " ".join([question] + [t["content"] for t in history if t.get("role") == "user"])
        if "service_target" in parsed and not PERCENT_RE.search(said):
            del parsed["service_target"]
    except (AllModelsFailed, ValueError, KeyError, TypeError, AttributeError):
        parsed = keyword_route(question)
        parsed["notes"].append("Routing used the keyword fallback (no LLM available).")
    # A short reply right after the Intake Agent's follow-up question ("in the road", "a dead
    # tree") is the answer to it, even if it reads like "other" on its own.
    if parsed["intent"] == "other" and pending_follow_up(history):
        parsed["intent"] = "intake"
    parsed = _target_not_demand(question, parsed)
    # Crew questions need the Staffing Agent even when the model calls them "forecast" (seen in
    # tests/compare_models.py, Q31 "How many crews will Transportation need in 2027?").
    if parsed["intent"] == "forecast" and CREW_RE.search(question.lower()):
        parsed["intent"] = "staffing"
    parsed["trace"] = trace
    return parsed


def _target_not_demand(question: str, parsed: dict) -> dict:
    """gpt-4o-mini sometimes reads "What if we aim for 95% instead?" as demand x0.95 (seen in
    tests/eval_router.py, case R26). If the question states a service target and every what-if
    factor equals that target, it is a target for the crew plan, not a demand change."""
    match = TARGET_RE.search(question.lower())
    if not match or parsed.get("intent") != "whatif":
        return parsed
    target = float(match["a"] or match["b"]) / 100
    factors = {f for by_month in (parsed.get("scenario") or {}).values() for f in by_month.values()}
    if factors and all(abs(f - target) < 1e-6 for f in factors):
        parsed["notes"] = list(parsed.get("notes") or [])
        parsed.update(intent="staffing", scenario={},
                      **staffing_settings(target, parsed.get("budget_m"), parsed["notes"]))
    return parsed


def _validate(raw: dict) -> dict:
    """Never trust model output blindly: keep only values the system understands."""
    intent = raw.get("intent") if raw.get("intent") in INTENTS else "other"
    depts = [d for d in (raw.get("departments") or []) if d in DEPARTMENTS]
    months = sorted({int(m) for m in (raw.get("months") or []) if str(m).isdigit() and 1 <= int(m) <= 12})
    if months == list(range(1, 13)):  # "over 2025" sometimes comes back as all 12 months
        months = []
    scenario = {}
    raw_scenario = raw.get("scenario") if isinstance(raw.get("scenario"), dict) else {}
    for dept, by_month in raw_scenario.items():
        targets = list(DEPARTMENTS) if dept == "ALL" else [dept] if dept in DEPARTMENTS else []
        if isinstance(by_month, (int, float, str)):
            # Models often shorten {"PWDx": {"2": 2.0}} to {"PWDx": 2.0}: apply the factor to
            # the months they extracted, or to the whole year if none were named.
            by_month = {m: by_month for m in (months or [0])}
        if not isinstance(by_month, dict):
            continue
        for d in targets:
            for m, factor in (by_month or {}).items():
                try:
                    m, factor = int(m), float(factor)
                except (TypeError, ValueError):
                    continue
                # x1.0 is no change (seen: "aim for 95%" came back as target 0.95 + demand x1.0)
                if 0.1 <= factor <= 5 and abs(factor - 1.0) > 1e-9:
                    for month in (range(1, 13) if m == 0 else [m] if 1 <= m <= 12 else []):
                        scenario.setdefault(d, {})[month] = factor
    if intent == "whatif" and not scenario:
        intent = "staffing"
    notes = [str(n) for n in (raw.get("notes") or [])][:3]
    budget = raw.get("budget_usd")
    try:  # the LLM gives whole dollars (least error-prone); state keeps $ millions
        budget = float(budget) / 1e6 if budget is not None else raw.get("budget_m")
    except (TypeError, ValueError):
        budget = None
    settings = staffing_settings(raw.get("service_target"), budget, notes)
    if settings and intent in ("forecast", "other"):
        intent = "staffing"  # a target or budget only makes sense for a crew plan
    return {"intent": intent, "departments": depts, "months": months, "scenario": scenario,
            "notes": notes, **settings}


def staffing_settings(target, budget, notes: list | None = None) -> dict:
    """Keep a service target in 0.50-0.99 (also accepts 95 for 95%) and a positive budget in
    $ millions (a value over 10,000 is read as dollars). A target above 99% is lowered to 99% and
    one of 10-50% raised to 50%, with a note for the user (so the request is never dropped
    silently). Text or negative values are dropped."""
    out = {}
    try:
        t = float(target)
        t = t / 100 if t > 1 else t
        if 0.99 < t <= 1.0:
            t = 0.99
            if notes is not None:
                notes.append("A 100% target is not modeled (every request closed in the month it "
                             "arrives); this plan uses the highest supported target, 99%.")
        elif 0.1 <= t < 0.5:  # smaller values are more likely a model error: dropped
            t = 0.5
            if notes is not None:
                notes.append("Targets below 50% are not modeled; this plan uses 50%.")
        if 0.5 <= t <= 0.99:
            out["service_target"] = round(t, 2)
    except (TypeError, ValueError):
        pass
    try:
        b = float(budget)
        b = b / 1e6 if b > 10_000 else b
        if b > 0:  # keep small budgets ($1 = 0.000001) instead of rounding them to 0
            out["budget_m"] = round(b, 6)
    except (TypeError, ValueError):
        pass
    return out


def keyword_route(question: str) -> dict:
    """Rule-based fallback used when no LLM answers."""
    q = re.sub(r"(?<=\d),(?=\d{3}\b)", "", question.lower())  # "$14,600,000" -> "$14600000"
    target_match = TARGET_RE.search(q)
    budget_match = BUDGET_RE.search(q)
    target = float(target_match["a"] or target_match["b"]) if target_match else None
    budget = None
    if budget_match:
        unit = budget_match["ua"] or budget_match["ub"] or ""
        budget = float(budget_match["a"] or budget_match["b"])
        budget *= 0.001 if unit in ("k", "thousand") else 1
        if not unit and budget > 10_000:  # "$14,600,000" style is read as dollars
            budget /= 1e6
    q_demand = TARGET_RE.sub(" ", q) if target_match else q  # a target % is not a demand change
    depts = [d for d, words in DEPT_KEYWORDS.items() if any(w in q for w in words)]
    months = [i + 1 for i, name in enumerate(MONTHS) if name in q or f" {name[:3]} " in f" {q} "]
    factor = None
    if "double" in q:
        factor = 2.0
    elif "triple" in q:
        factor = 3.0
    elif "half" in q:
        factor = 0.5
    pct = re.search(r"([+-]?\d+)\s*%", q_demand)
    if pct and factor is None:
        sign = -1 if ("drop" in q or "fall" in q or "decrease" in q or pct.group(1).startswith("-")) else 1
        factor = 1 + sign * abs(int(pct.group(1))) / 100
    if factor and ("what if" in q or q.startswith("if ") or "suppose" in q):
        intent = "whatif"
    elif any(w in q for w in ["crew", "staff", "hire", "plan", "team"]) or target or budget:
        intent = "staffing"
    elif any(w in q for w in ["forecast", "how many", "demand", "expect", "volume"]):
        intent = "forecast"
    elif any(w in q for w in ["broken", "pothole", "there is", "there's", "report", "overflowing",
                              "missed", "graffiti", "noise", "dumped"]):
        intent = "intake"
    else:
        intent = "other"
    scenario = {}
    if intent == "whatif":
        for d in depts or list(DEPARTMENTS):
            scenario[d] = {m: factor for m in (months or range(1, 13))}
    notes = []
    if any(w in q for w in ["week", "tomorrow", "today", "day"]):
        notes.append("Forecasts are monthly; there is no weekly or daily data.")
    if any(w in q for w in ["district", "neighborhood", "dorchester", "roxbury", "allston",
                            "back bay", "south end", "jamaica plain", "east boston"]):
        notes.append("There is no district or neighborhood data; numbers are citywide.")
    if re.search(r"\b20(2[6-9]|3\d)\b", q):
        notes.append("There is no forecast for 2026 or later; numbers are for 2025.")
    return {"intent": intent, "departments": depts, "months": months, "scenario": scenario,
            "notes": notes, **staffing_settings(target, budget, notes)}
