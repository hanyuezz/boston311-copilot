"""Intake Agent - turns a resident's message into a 311 request type, department and queue.

Owner: Weihe.
Starter version (works now, but simple): the LLM picks a department and a short request
label. It does NOT use the real 170-type catalog yet.
TODO (Weihe): replace `classify_request` with the hackathon RAG pipeline:
  1. build the type cards once and call core.retrieval.build_index(cards)
     (saves data/type_vectors.npy + data/type_cards.json; numpy search, no FAISS needed);
  2. at question time: candidates = core.retrieval.search(message, k=5, trace=trace);
  3. ask("classify", ...) with the candidates and a JSON answer whose request_type must be
     one of them (or "UNCLEAR"); take department/queue from the card, not from the LLM.
Keep the same output keys below.
"""
from __future__ import annotations

from core.llm import AllModelsFailed, ask, parse_json
from core.state import DEPARTMENTS, CopilotState

SYSTEM = f"""You classify Boston 311 requests from residents.
Departments: {DEPARTMENTS}.
Return JSON: {{"request_type": short label, "department": one code or "OTHER",
"queue": "", "location": location text or "", "confidence": "high"/"medium"/"low",
"follow_up_question": one short question if the problem or location is unclear, else ""}}"""


def classify_request(message: str, trace: list) -> dict:
    text, _ = ask("classify", SYSTEM, message, agent="intake", trace=trace, json_mode=True,
                  max_tokens=250)
    return parse_json(text)


def intake_agent(state: CopilotState) -> dict:
    trace = list(state.get("trace") or [])
    try:
        result = classify_request(state.get("question", ""), trace)
    except (AllModelsFailed, ValueError):
        result = {"request_type": "Unknown", "department": "OTHER", "queue": "", "location": "",
                  "confidence": "low",
                  "follow_up_question": "Could you describe the problem and where it is?"}
    if result.get("department") not in DEPARTMENTS:
        result["department"] = "OTHER"
    return {"intake": result, "trace": trace}
