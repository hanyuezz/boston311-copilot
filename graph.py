"""Connects the agents into one workflow with LangGraph.

Owner: Hanyue.

    question -> Router --intake----> Intake ---------------------> Report -> answer
                       --forecast--> Forecast -------------------> Report
                       --staffing/whatif--> Forecast -> Staffing -> Report
                       --other-----------------------------------> Report

`run(question, history)` is the only function the app and the notebook call.
If langgraph is not installed (e.g. a quick local test), the same edges run in plain Python.
"""
from __future__ import annotations

from agents.forecast_agent import forecast_agent
from agents.intake_agent import intake_agent
from agents.report_agent import report_agent
from agents.router_agent import router_agent
from agents.staffing_agent import staffing_agent
from core.state import CopilotState


def after_router(state: CopilotState) -> str:
    return {"intake": "intake", "forecast": "forecast", "staffing": "forecast",
            "whatif": "forecast"}.get(state.get("intent"), "report")


def after_forecast(state: CopilotState) -> str:
    return "staffing" if state.get("intent") in ("staffing", "whatif") else "report"


def _safe(agent):
    """If an agent crashes, record it and let the Report Agent still answer."""
    def wrapped(state):
        try:
            return agent(state)
        except Exception as exc:  # keep the app alive; the error shows in the trace
            trace = list(state.get("trace") or [])
            trace.append({"agent": agent.__name__, "task": "-", "model": "-", "ok": False,
                          "seconds": 0, "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
            return {"trace": trace, "notes": (state.get("notes") or []) +
                    [f"Part of the answer is missing because the {agent.__name__.replace('_', ' ')} failed."]}
    wrapped.__name__ = agent.__name__
    return wrapped


NODES = {"router": router_agent, "intake": intake_agent, "forecast": forecast_agent,
         "staffing": staffing_agent, "report": report_agent}

try:
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(CopilotState)
    for name, fn in NODES.items():
        builder.add_node(name, _safe(fn))
    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", after_router,
                                  {"intake": "intake", "forecast": "forecast", "report": "report"})
    builder.add_edge("intake", "report")
    builder.add_conditional_edges("forecast", after_forecast,
                                  {"staffing": "staffing", "report": "report"})
    builder.add_edge("staffing", "report")
    builder.add_edge("report", END)
    GRAPH = builder.compile()
except ImportError:
    GRAPH = None


def _run_plain(state: CopilotState) -> CopilotState:
    step = "router"
    while step:
        state = {**state, **_safe(NODES[step])(state)}
        step = {"router": after_router, "forecast": after_forecast}.get(
            step, lambda s: None if step == "report" else "report")(state)
    return state


def run(question: str, history: list[dict] | None = None) -> CopilotState:
    state: CopilotState = {"question": question, "history": history or [], "trace": [], "notes": []}
    return GRAPH.invoke(state) if GRAPH is not None else _run_plain(state)


if __name__ == "__main__":
    import sys
    result = run(" ".join(sys.argv[1:]) or "How many crews does Transportation need?")
    print(result["answer"])
    for row in result["trace"]:
        print(row)
