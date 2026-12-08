"""Tiny vector search for the Intake Agent's RAG (no FAISS needed for 170 request types).

Owner: Weihe.
1. Once, offline:  build_index(cards)  -> embeds the type cards and saves
   data/type_vectors.npy + data/type_cards.json
2. Per question:   search(message, k=5) -> the 5 most similar request types (cosine similarity)
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from core.llm import embed

DATA = Path(__file__).resolve().parent.parent / "data"
VECTORS = DATA / "type_vectors.npy"
CARDS = DATA / "type_cards.json"


def build_index(cards: list[dict], text_key: str = "card") -> None:
    """cards: [{"request_type", "department", "queue", "card": description text}, ...]"""
    vectors = embed([c[text_key] for c in cards], agent="build_index")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(VECTORS, vectors)
    CARDS.write_text(json.dumps(cards, indent=1))


@lru_cache(maxsize=1)
def _load():
    return np.load(VECTORS), json.loads(CARDS.read_text())


def index_ready() -> bool:
    return VECTORS.exists() and CARDS.exists()


def cards() -> list[dict]:
    """The saved type cards, in the same order as the vectors."""
    return _load()[1]


def search(message: str, k: int = 5, trace: list | None = None) -> list[dict]:
    vectors, cards = _load()
    q = embed([message], trace=trace)[0]
    q /= np.linalg.norm(q)
    scores = vectors @ q
    top = np.argsort(-scores)[:k]
    return [{**cards[i], "score": round(float(scores[i]), 3)} for i in top]
