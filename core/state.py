"""Shared state passed between all agents.

Every agent is a function `def some_agent(state: CopilotState) -> dict` that reads
the keys it needs and returns ONLY the keys it changes. LangGraph merges them.
Do not rename keys without telling the team.
"""
from typing import Any, Optional, TypedDict

DEPARTMENTS = {
    "PWDx": "Public Works",
    "BTDT": "Transportation",
    "PARK": "Parks and Recreation",
    "ISD": "Inspectional Services",
}

INTENTS = ["intake", "forecast", "staffing", "whatif", "other"]
# intake   : a resident reports a problem ("There's a pothole on Centre St")
# forecast : a manager asks about future demand ("How many requests will Parks get in July?")
# staffing : a manager asks for a crew plan ("How many crews does Transportation need?")
# whatif   : a manager asks about a scenario ("What if February demand doubles for Public Works?")
# other    : greeting, off-topic, or something the system cannot answer


class CopilotState(TypedDict, total=False):
    # ---- input -------------------------------------------------------------
    question: str                     # the user's message, as typed
    history: list[dict]               # earlier turns: [{"role": "user"/"assistant", "content": str}]

    # ---- filled by Router Agent (owner: Weihe) ---------------------------------
    intent: str                       # one of INTENTS
    departments: list[str]            # subset of DEPARTMENTS keys; [] means "all four"
    months: list[int]                 # 1..12; [] means "all months"
    scenario: dict[str, dict[int, float]]  # what-if demand multipliers, e.g. {"PWDx": {2: 2.0}}
    notes: list[str]                  # caveats to show the user, e.g. "No district-level data"
    # Optional staffing settings the user can state (agreed interface, Dec 7). Router fills them,
    # Staffing Agent uses them, Report Agent explains the trade-off. Leave a key OUT if the user
    # did not mention it (do not write None or a default).
    service_target: float             # monthly on-time target, share of the month's requests
                                      # closed that month, 0.50-0.99: "aim for 95%" -> 0.95.
                                      # Not set -> Staffing uses its default TARGET = 0.90.
    budget_m: float                   # total cost cap in millions of USD, same unit as the
                                      # staffing "cost_m" fields: "only $14M" -> 14.0. Must be > 0.
                                      # Staffing then picks the highest target that fits the budget.

    # ---- filled by Intake Agent (owner: Weihe) ---------------------------------
    intake: dict[str, Any]            # {"request_type", "department", "queue", "location",
                                      #  "confidence", "follow_up_question"} plus (Dec 7, RAG
                                      #  version) "department_name", "in_scope" (one of the 4
                                      #  planned departments), "reasoning", "retrieval"
                                      #  ("rag"/"full"/"none") and "candidates" (top-k types).
                                      #  request_type is a catalog type or "UNCLEAR";
                                      #  department "" when there is no match.

    # ---- filled by Forecast Agent (owner: Ruoxi) -------------------------------
    forecast: list[dict]              # rows: {"department", "month", "requests", "scenario_requests"}

    # ---- filled by Staffing Agent (owner: Hanyue) ------------------------------
    staffing: dict[str, Any]          # see agents/staffing_agent.py for the exact shape

    # ---- filled by Report Agent (owner: Ruoxi) ---------------------------------
    answer: str                       # final text shown in the chat

    # ---- filled automatically by core/llm.py -----------------------------------
    trace: list[dict]                 # one row per LLM call: agent, task, model, ok, seconds, error
