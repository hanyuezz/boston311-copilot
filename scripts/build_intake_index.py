"""Build the Intake Agent's RAG index (run once, then commit the two output files).

Owner: Weihe. Ported from the Module 7 hackathon notebook (03_intake_assistant.ipynb, Part C);
AI-assisted with Claude (Anthropic), reviewed by Weihe.

1. Type cards. 91 of the 170 request types have example titles that only repeat the type name
   ("Parking Enforcement"), which gives retrieval nothing to match a resident's wording. So an
   LLM writes, for each type, a 1-2 sentence description and 4 short messages a resident might
   send (same prompt as the hackathon, batches of 10, JSON schema). About 17 gpt-4o-mini calls.
   --cards FILE reuses the hackathon's type_cards.json (dict: type -> {description,
   resident_phrases}) instead, so no LLM calls are made for this step.
2. Index. One text per type (catalog fields + description + phrasings) is embedded once with
   text-embedding-3-small (1 call) and saved as data/type_vectors.npy + data/type_cards.json.

Usage (from the repo root):  python scripts/build_intake_index.py [--cards type_cards.json]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from core.llm import ask, parse_json  # noqa: E402
from core.retrieval import build_index  # noqa: E402

# Department names as written in the hackathon cards (kept identical so the index matches).
CARD_DEPT_NAMES = {
    "PWDx": "Public Works",
    "BTDT": "Transportation (parking & traffic)",
    "PARK": "Parks & Recreation",
    "ISD": "Inspectional Services",
    "BWSC": "Boston Water & Sewer Commission",
    "INFO": "311 general information / referral form",
    "GEN": "Needle pickup program",
    "PROP": "Property Management (graffiti removal)",
}

CARD_PROMPT = """You are building the intake catalog for Boston 311, the city's service request system.
For EACH request type below, write a plain-English description and 4 short messages a resident could realistically send.

Rules:
- Copy the type name exactly.
- Base the description on the department, category, queue and example case titles given.
- If a type looks internal or administrative (used by city staff, follow-ups, notifications), say so in the description.
- Make the resident phrases sound like real people: casual, varied, sometimes vague. Do not mention other request types.

Request types:
{block}"""


def clean(s) -> str:
    """Unescape HTML codes like &amp; and collapse whitespace."""
    return re.sub(r"\s+", " ", html.unescape(str(s))).strip()


def load_catalog() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "request_types.csv").fillna("")
    df["example_titles"] = df["example_titles"].map(clean)
    assert df["type"].is_unique and len(df) == 170, "expected 170 unique request types"
    return df


def type_line(r) -> str:
    return (f"- type: {r['type']} | department: {r['department']} "
            f"({CARD_DEPT_NAMES.get(r['department'], '')}) | category: {r['reason']} | "
            f"queue: {r['top_queue']} | example case titles: {r['example_titles'][:200]}")


def batch_schema(names: list[str]) -> dict:
    card = {"type": "object", "additionalProperties": False,
            "required": ["type", "description", "resident_phrases"],
            "properties": {
                "type": {"type": "string", "enum": names},
                "description": {"type": "string"},
                "resident_phrases": {"type": "array", "items": {"type": "string"}}}}
    return {"type": "object", "additionalProperties": False, "required": ["cards"],
            "properties": {"cards": {"type": "array", "items": card}}}


def write_cards(df: pd.DataFrame) -> dict[str, dict]:
    """LLM-written description + 4 resident phrasings per type; retries skipped types twice."""
    rows = {r["type"]: r for _, r in df.iterrows()}
    cards: dict[str, dict] = {}
    for attempt in range(3):
        todo = [t for t in rows if t not in cards]
        if not todo:
            break
        for i in range(0, len(todo), 10):
            batch = todo[i:i + 10]
            prompt = CARD_PROMPT.format(block="\n".join(type_line(rows[t]) for t in batch))
            try:
                text, model = ask("classify", "You write concise, accurate catalog entries.", prompt,
                                  agent="build_index", schema=batch_schema(batch), max_tokens=3000)
                for c in parse_json(text).get("cards", []):
                    if c.get("type") in batch and c.get("description"):
                        cards[c["type"]] = {"description": clean(c["description"]),
                                            "resident_phrases": [clean(p) for p in
                                                                 c.get("resident_phrases", [])][:4]}
            except Exception as exc:  # retried in the next round
                print(f"  batch failed, will retry: {type(exc).__name__}: {str(exc)[:120]}")
        print(f"round {attempt + 1}: {len(cards)}/{len(rows)} cards")
    missing = [t for t in rows if t not in cards]
    if missing:
        raise SystemExit(f"no card for {len(missing)} types: {missing[:5]} ...")
    return cards


def card_text(r, card: dict) -> str:
    """The text that gets embedded (the hackathon's 'enriched' variant)."""
    return "\n".join([
        f"Request type: {r['type']}",
        f"Category: {r['reason']}",
        f"Department: {CARD_DEPT_NAMES.get(r['department'], r['department'])}",
        f"Example case titles: {r['example_titles']}",
        f"Description: {card['description']}",
        "Residents say: " + " / ".join(card["resident_phrases"]),
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cards", type=Path, help="reuse the hackathon's type_cards.json")
    args = ap.parse_args()

    df = load_catalog()
    if args.cards:
        cards = json.loads(args.cards.read_text(encoding="utf-8"))
        missing = [t for t in df["type"] if t not in cards]
        if missing:
            raise SystemExit(f"{args.cards} has no card for {len(missing)} types: {missing[:5]}")
        print(f"reusing {len(cards)} cards from {args.cards}")
    else:
        cards = write_cards(df)

    index_cards = [{"request_type": r["type"], "department": r["department"],
                    "queue": r["top_queue"], "description": cards[r["type"]]["description"],
                    "resident_phrases": cards[r["type"]]["resident_phrases"],
                    "card": card_text(r, cards[r["type"]])} for _, r in df.iterrows()]
    build_index(index_cards)
    print(f"saved {len(index_cards)} cards: data/type_vectors.npy, data/type_cards.json")


if __name__ == "__main__":
    main()
