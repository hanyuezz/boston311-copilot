"""Intake Agent - turns a resident's message into one of Boston 311's 170 real request types.

Owner: Weihe. Port of the Module 7 hackathon intake assistant (Part C, 03_intake_assistant.ipynb);
AI-assisted with Claude (Anthropic), reviewed by Weihe.

How it works (RAG + structured output):
  1. Retrieval: core.retrieval.search() returns the 5 request types whose type cards (catalog
     fields + an LLM-written description and resident phrasings, data/type_cards.json) are
     closest to the message. After a follow-up answer it searches twice (the answer alone, and
     message + answer) and merges the results, up to 10 candidates.
  2. Decision: ask("classify", ..., schema=...) with a JSON schema whose request_type is an enum
     of exactly those candidates + "UNCLEAR", so the model cannot invent a type.
  3. Department and queue come from the catalog (data/request_types.csv), never from the LLM.
  4. Follow-up: if candidates from different teams fit about equally (confidence "low") or none
     fits, the agent asks ONE question. The resident's next message is treated as the answer
     (see pending_follow_up; the Router sends that answer back here).
Fallbacks: no vector index or no embeddings -> all 170 types go into the prompt (hackathon
set-up E); no LLM at all -> ask the resident to describe the problem again.

Build the index once:   python scripts/build_intake_index.py
Evaluate (45 messages): python tests/eval_intake.py
Hackathon result (v2 test set, set-up D = this design): type 98% (all) / 100% (clear),
department 98%, asks a follow-up when it should 70%, never asks when it should not.
"""
from __future__ import annotations

import html
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from core import retrieval
from core.llm import AllModelsFailed, ask, parse_json
from core.state import DEPARTMENTS, CopilotState

DATA = Path(__file__).resolve().parent.parent / "data"
TOP_K = 5

# The four planned departments plus the ones that only receive requests (not in the crew plan).
DEPT_NAMES = {**DEPARTMENTS,
              "BWSC": "Boston Water and Sewer Commission",
              "INFO": "311 general information / referral",
              "GEN": "Needle Pickup Program",
              "PROP": "Property Management (graffiti removal)"}

DEFAULT_FOLLOW_UP = "Could you tell me a bit more about the problem and exactly where it is?"
NO_MATCH_REPLY = ("Sorry, I couldn't match this to a 311 service request. A 311 agent will "
                  "follow up, or you can describe the problem again in a new message.")
UNAVAILABLE_REPLY = ("Sorry, the request classifier is not available right now. Please describe "
                     "the problem and where it is, and a 311 agent will follow up.")

SYSTEM = """You are the intake assistant for Boston 311, the city's service request system.
You receive a resident's message and a list of candidate request types from the city's real catalog.
Choose the ONE request type that best matches what the resident wants fixed or reported.

Rules:
1. Choose only from the candidates. Choose "UNCLEAR" if none of them fits or the message is not a request for a city service.
2. Judge by the underlying problem the resident describes, not by matching keywords.
3. confidence:
   - "high": one candidate clearly fits.
   - "medium": one candidate fits best but some details are missing.
   - "low": two or more candidates handled by different teams fit about equally well and the message does not say which.
4. If confidence is "low" or the type is "UNCLEAR", write ONE short, friendly follow-up question that would tell the options apart
   (for a non-311 message, say briefly what 311 can help with). Otherwise follow_up_question must be "".
5. Write follow_up_question in the same language the resident used.
6. location: copy any address, street, intersection, landmark or neighborhood the resident mentions, else "".
7. If the resident has already answered a follow-up question, use that answer and do not ask again unless it is still unclear."""


def _clean(s) -> str:
    return re.sub(r"\s+", " ", html.unescape(str(s))).strip()


@lru_cache(maxsize=1)
def catalog() -> dict[str, dict]:
    """request type -> {department, queue, reason, examples} from data/request_types.csv."""
    df = pd.read_csv(DATA / "request_types.csv").fillna("")
    return {r["type"]: {"department": r["department"], "queue": r["top_queue"],
                        "reason": r["reason"], "examples": _clean(r["example_titles"])}
            for _, r in df.iterrows()}


@lru_cache(maxsize=1)
def descriptions() -> dict[str, str]:
    """LLM-written description per type from the type cards ({} until the index is built)."""
    if not retrieval.index_ready():
        return {}
    return {c["request_type"]: c.get("description", "") for c in retrieval.cards()}


def candidate_line(t: str) -> str:
    desc = descriptions().get(t)
    if desc:
        return f"- {t}: {desc}"
    c = catalog()[t]
    return f"- {t}: {c['reason']} (examples: {c['examples'][:120]})"


def build_query(message: str, clarification: str | None = None) -> str:
    if clarification:
        return f"{message}\n(Resident's answer to the follow-up question: {clarification})"
    return message


def _search(query: str, trace) -> list[str]:
    return [c["request_type"] for c in retrieval.search(query, k=TOP_K, trace=trace)]


def candidates_for(message: str, clarification: str | None, trace) -> list[str]:
    """Top-k for the message. After a follow-up, also search on the answer alone and merge,
    so a vague first message can't drown out the detail in the answer."""
    if not clarification:
        return _search(message, trace)
    merged: list[str] = []
    for query in (clarification, build_query(message, clarification)):
        for t in _search(query, trace):
            if t not in merged:
                merged.append(t)
    return merged


def decision_schema(options: list[str]) -> dict:
    """Structured output: request_type must be one of the candidates or UNCLEAR."""
    return {
        "type": "object", "additionalProperties": False,
        "required": ["reasoning", "request_type", "confidence", "location", "follow_up_question"],
        "properties": {
            "reasoning": {"type": "string", "description": "One short sentence on why this type fits"},
            "request_type": {"type": "string", "enum": options},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "location": {"type": "string", "description": "Location the resident mentions, or empty"},
            "follow_up_question": {"type": "string",
                                   "description": "Only when confidence is low or type is UNCLEAR, else empty"},
        },
    }


def classify(message: str, clarification: str | None = None, trace: list | None = None,
             mode: str = "rag") -> dict:
    """mode="rag": retrieved candidates (falls back to "full" if retrieval is unavailable);
    mode="full": all 170 types in the prompt. Raises AllModelsFailed if no LLM answers."""
    cands = None
    if mode == "rag" and retrieval.index_ready():
        try:
            cands = candidates_for(message, clarification, trace)
        except AllModelsFailed:  # embeddings down: fall back to the full catalog
            cands = None
    used = "rag" if cands else "full"
    options = (cands or list(catalog())) + ["UNCLEAR"]
    user = (f"Resident message:\n{build_query(message, clarification)}\n\nCandidate request types:\n"
            + "\n".join(candidate_line(t) for t in options[:-1]))
    text, _ = ask("classify", SYSTEM, user, agent="intake", trace=trace,
                  schema=decision_schema(options), max_tokens=400)
    d = parse_json(text)

    t = d.get("request_type") if d.get("request_type") in options else "UNCLEAR"
    confidence = d.get("confidence") if d.get("confidence") in ("high", "medium", "low") else "low"
    info = catalog().get(t, {})
    dept = info.get("department", "")
    needs_follow_up = (t == "UNCLEAR" or confidence == "low") and not clarification
    question = str(d.get("follow_up_question") or "").strip() or DEFAULT_FOLLOW_UP
    result = {
        "request_type": t,
        "department": dept,
        "department_name": DEPT_NAMES.get(dept, dept),
        "queue": info.get("queue", ""),
        "in_scope": dept in DEPARTMENTS,          # one of the four departments in the crew plan
        "location": str(d.get("location") or "").strip(),
        "confidence": "low" if needs_follow_up else confidence,
        "follow_up_question": question if needs_follow_up else "",
        "reasoning": str(d.get("reasoning") or ""),
        "retrieval": used,
        "candidates": options[:-1] if used == "rag" else [],
    }
    if t == "UNCLEAR" and clarification:      # still no match after the follow-up answer
        result.update(confidence="low", follow_up_question=NO_MATCH_REPLY)
    return result


def pending_follow_up(history: list[dict]) -> str | None:
    """If the assistant's last turn was an intake follow-up question, return the resident's
    original message (the user turn before it); the current message is then the answer.
    Follow-ups are one plain sentence ending in "?"; other answers are longer or end in "."."""
    if len(history) < 2:
        return None
    last, before = history[-1], history[-2]
    if last.get("role") != "assistant" or before.get("role") != "user":
        return None
    text = (last.get("content") or "").strip()
    if not text.endswith(("?", "？")) or "\n" in text or len(text) > 300:
        return None
    return (before.get("content") or "").strip() or None


def intake_agent(state: CopilotState) -> dict:
    trace = list(state.get("trace") or [])
    message = (state.get("question") or "").strip()
    original = pending_follow_up(state.get("history") or [])
    try:
        if original:
            result = classify(original, clarification=message, trace=trace)
        else:
            result = classify(message, trace=trace)
    except (AllModelsFailed, ValueError, KeyError, TypeError, OSError):
        result = {"request_type": "Unknown", "department": "", "department_name": "", "queue": "",
                  "in_scope": False, "location": "", "confidence": "low",
                  "follow_up_question": UNAVAILABLE_REPLY, "reasoning": "", "retrieval": "none",
                  "candidates": []}
    return {"intake": result, "trace": trace}
