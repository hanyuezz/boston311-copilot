"""Router Agent - reads the question, decides which agents run, extracts the parameters.

Owner: Weihe.
Starter version (works now): an LLM extracts intent/departments/months/scenario as JSON;
if every LLM fails, a keyword parser takes over so the app never breaks.
TODO (Weihe): improve the prompt with few-shot examples, use chat history for follow-ups
("and for Parks?"), and measure routing accuracy on the shared test-question sheet.
"""
from __future__ import annotations

import re

from core.llm import AllModelsFailed, ask, parse_json
from core.state import DEPARTMENTS, INTENTS, CopilotState

SYSTEM = f"""You route questions for a Boston 311 operations assistant.
Data available: monthly 2025 demand forecasts and crew plans for 4 departments
{DEPARTMENTS}, and a catalog of 311 request types. There is NO data by district,
neighborhood, street, week or day, and no years other than 2025.

Return a JSON object with:
- "intent": one of {INTENTS}
  intake = a resident describing a problem to report; forecast = future request volumes;
  staffing = crews/staff needed or the crew plan; whatif = a hypothetical change in demand;
  other = greetings, off-topic, or questions the data cannot answer.
- "departments": list of department codes mentioned (empty list = all four)
- "months": list of month numbers 1-12 mentioned (empty list = all months)
- "scenario": for whatif only, demand multipliers by department, then by month:
  {{"PWDx": {{"2": 2.0}}}} means Public Works demand x2.0 in February. Always nest a
  month object under each department, never a bare number.
  ("doubles" = 2.0, "+30%" = 1.3, "drops by half" = 0.5). Use "ALL" as the department
  code if no department is named and month "0" if no month is named.
- "notes": short caveats if the question asks for something the data does not have
  (e.g. a district, a week, or year 2026). Otherwise [].
"""

DEPT_KEYWORDS = {
    "PWDx": ["public works", "pwd", "pothole", "trash", "street light", "sidewalk", "snow"],
    "BTDT": ["transportation", "btdt", "parking", "traffic", "signal"],
    "PARK": ["park", "tree", "playground"],
    "ISD": ["inspection", "isd", "housing", "building", "rodent", "inspectional"],
}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]


def router_agent(state: CopilotState) -> dict:
    question = (state.get("question") or "").strip()
    trace = list(state.get("trace") or [])
    if not question:
        return {"intent": "other", "departments": [], "months": [], "scenario": {},
                "notes": ["Empty question."], "trace": trace}
    try:
        history = state.get("history") or []
        context = "\n".join(f"{t['role']}: {t['content']}" for t in history[-4:])
        user = (f"Earlier conversation:\n{context}\n\n" if context else "") + f"Question: {question}"
        text, _ = ask("classify", SYSTEM, user, agent="router", trace=trace, json_mode=True,
                      max_tokens=300)
        parsed = _validate(parse_json(text))
    except (AllModelsFailed, ValueError, KeyError, TypeError, AttributeError):
        parsed = keyword_route(question)
        parsed["notes"].append("Routing used the keyword fallback (no LLM available).")
    parsed["trace"] = trace
    return parsed


def _validate(raw: dict) -> dict:
    """Never trust model output blindly: keep only values the system understands."""
    intent = raw.get("intent") if raw.get("intent") in INTENTS else "other"
    depts = [d for d in (raw.get("departments") or []) if d in DEPARTMENTS]
    months = sorted({int(m) for m in (raw.get("months") or []) if str(m).isdigit() and 1 <= int(m) <= 12})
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
                if 0.1 <= factor <= 5:
                    for month in (range(1, 13) if m == 0 else [m] if 1 <= m <= 12 else []):
                        scenario.setdefault(d, {})[month] = factor
    if intent == "whatif" and not scenario:
        intent = "staffing"
    notes = [str(n) for n in (raw.get("notes") or [])][:3]
    return {"intent": intent, "departments": depts, "months": months, "scenario": scenario,
            "notes": notes}


def keyword_route(question: str) -> dict:
    """Rule-based fallback used when no LLM answers."""
    q = question.lower()
    depts = [d for d, words in DEPT_KEYWORDS.items() if any(w in q for w in words)]
    months = [i + 1 for i, name in enumerate(MONTHS) if name in q or f" {name[:3]} " in f" {q} "]
    factor = None
    if "double" in q:
        factor = 2.0
    elif "triple" in q:
        factor = 3.0
    elif "half" in q:
        factor = 0.5
    pct = re.search(r"([+-]?\d+)\s*%", q)
    if pct and factor is None:
        sign = -1 if ("drop" in q or "fall" in q or "decrease" in q or pct.group(1).startswith("-")) else 1
        factor = 1 + sign * abs(int(pct.group(1))) / 100
    if factor and ("what if" in q or q.startswith("if ") or "suppose" in q):
        intent = "whatif"
    elif any(w in q for w in ["crew", "staff", "hire", "plan", "team"]):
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
        notes.append("Only 2025 forecasts are available.")
    return {"intent": intent, "departments": depts, "months": months, "scenario": scenario,
            "notes": notes}
