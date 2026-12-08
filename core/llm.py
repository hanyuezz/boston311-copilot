"""One place to call all three LLMs, with task-based routing and automatic fallback.

Owner: Weihe (routing rules, model comparison). Everyone calls `ask()` (chat) or `embed()`
(vectors); nobody calls an SDK directly, so switching or adding a model only changes this file.

Routing rationale (put this table in the report):
  classify   -> GPT-4o-mini first: cheap, fast, reliable JSON for intent/entity extraction
  reason     -> GPT-4.1 first: stronger multi-step reasoning for staffing and what-if trade-offs
  summarize  -> Gemini 3.5 Flash first: long context, fast table-to-text summaries
Note: GPT-4o-mini and GPT-4.1 are deprecated and shut down in the API on Jan 14, 2027;
gemini-2.5-flash was shut down on Oct 16, 2026. Change the names here if a model stops working.
If the first model fails (no key, timeout, API error, empty or invalid output), the next one
in the list is tried.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Optional

def _load_local_secrets() -> None:
    """Read API keys from .streamlit/secrets.toml when they are not set as environment
    variables, so the tests and notebook use the same keys as the Streamlit app."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        ".streamlit", "secrets.toml")
    if not os.path.exists(path):
        return
    try:
        import tomllib
        with open(path, "rb") as f:
            secrets = tomllib.load(f)
    except Exception:
        return
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        value = str(secrets.get(key, "")).strip()
        if value and not value.endswith("...") and not os.getenv(key):
            os.environ[key] = value


_load_local_secrets()

# ---- model names: change here only ------------------------------------------------
MINI_MODEL = os.getenv("MINI_MODEL", "gpt-4o-mini")
LARGE_MODEL = os.getenv("LARGE_MODEL", "gpt-4.1")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

ROUTES = {
    "classify": ["mini", "gemini", "large"],
    "reason": ["large", "mini", "gemini"],
    "summarize": ["gemini", "large", "mini"],
}

MODEL_LABEL = {"mini": f"OpenAI {MINI_MODEL}", "large": f"OpenAI {LARGE_MODEL}",
               "gemini": f"Google {GEMINI_MODEL}"}

# Set FORCE_MODEL=mini|large|gemini to send every task to one model.
# Used for the "single model vs. routing" comparison in the report.
FORCE_MODEL = os.getenv("FORCE_MODEL", "").strip().lower() or None


class AllModelsFailed(RuntimeError):
    pass


def available() -> dict[str, bool]:
    """Which models have a key configured (shown in the app sidebar)."""
    openai_key = bool(os.getenv("OPENAI_API_KEY"))
    return {"mini": openai_key, "large": openai_key,
            "gemini": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))}


# ---- one function per provider ----------------------------------------------------
def _is_reasoning_model(model: str) -> bool:
    """GPT-5 and o-series models reject temperature and use max_completion_tokens."""
    return model.startswith(("gpt-5", "o1", "o3", "o4"))


def _call_openai(model: str, system: str, user: str, json_mode: bool, max_tokens: int,
                 schema: Optional[dict] = None) -> str:
    from openai import OpenAI
    client = OpenAI(timeout=60)
    if schema:  # structured output: the API guarantees JSON that matches the schema
        kwargs = {"response_format": {"type": "json_schema", "json_schema": {
            "name": "answer", "schema": schema, "strict": True}}}
    else:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    if _is_reasoning_model(model):
        kwargs["max_completion_tokens"] = max_tokens * 4  # leave room for hidden reasoning
    else:
        kwargs.update(temperature=0, max_tokens=max_tokens)
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system},
                               {"role": "user", "content": user}], **kwargs)
    return resp.choices[0].message.content or ""


def _call_gemini(system: str, user: str, json_mode: bool, max_tokens: int,
                 schema: Optional[dict] = None) -> str:
    from google import genai
    from google.genai import types
    # 60 s timeout like the OpenAI calls: without it a hung Gemini request froze the app (Dec 7)
    # instead of falling back to the next model.
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
                          http_options=types.HttpOptions(timeout=60_000))
    extra = {}
    if "2.5-flash" in GEMINI_MODEL:
        # 2.5 Flash "thinks" by default and thinking tokens count against max_output_tokens,
        # which can leave an empty answer; it allows turning thinking off.
        extra["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        extra["temperature"] = 0
    elif GEMINI_MODEL.startswith("gemini-3"):
        # Gemini 3.x: Google recommends leaving temperature at its default and using
        # thinking_level (not thinking_budget). "low" keeps summaries fast.
        extra["thinking_config"] = types.ThinkingConfig(thinking_level="low")
    if schema:
        extra["response_json_schema"] = schema
    cfg = types.GenerateContentConfig(
        system_instruction=system, max_output_tokens=max(max_tokens, 4096),
        response_mime_type="application/json" if json_mode else "text/plain", **extra)
    resp = client.models.generate_content(model=GEMINI_MODEL, contents=user, config=cfg)
    return resp.text or ""


_CALLERS = {
    "mini": lambda *a: _call_openai(MINI_MODEL, *a),
    "large": lambda *a: _call_openai(LARGE_MODEL, *a),
    "gemini": _call_gemini,
}


def ask(task: str, system: str, user: str, *, agent: str, trace: Optional[list] = None,
        json_mode: bool = False, max_tokens: int = 800,
        schema: Optional[dict] = None) -> tuple[str, str]:
    """Send one prompt, routed by task. Returns (text, model key). Raises AllModelsFailed.

    Every attempt (success or failure) is appended to `trace`, so the UI can show which
    model answered and the report can measure speed and failure rate per model.
    schema: optional JSON Schema for structured output (implies json_mode). OpenAI enforces it
    (strict mode: every property required, additionalProperties false); Gemini is asked to
    follow it. Callers should still validate values, e.g. enums, since a fallback may differ.
    """
    json_mode = json_mode or schema is not None
    order = [FORCE_MODEL] if FORCE_MODEL else ROUTES.get(task, ROUTES["summarize"])
    keys = available()
    errors = []
    for model in order:
        if not keys.get(model):
            errors.append(f"{model}: no API key")
            continue
        start = time.time()
        try:
            text = _CALLERS[model](system, user, json_mode, max_tokens, schema).strip()
            if not text:
                raise ValueError("empty response")
            if json_mode:
                parse_json(text)  # make sure it parses, otherwise try the next model
            _log(trace, agent, task, model, True, start)
            return text, model
        except Exception as exc:  # network error, rate limit, bad JSON ...
            msg = f"{type(exc).__name__}: {str(exc)[:160]}"
            errors.append(f"{model}: {msg}")
            _log(trace, agent, task, model, False, start, msg)
    raise AllModelsFailed("; ".join(errors))


def embed(texts: list[str], *, agent: str = "intake", trace: Optional[list] = None):
    """Embedding vectors (numpy array, one row per text) with OpenAI. Raises AllModelsFailed.

    For RAG over the 170 request types: embed the type cards once, save them to data/
    (see core/retrieval.py), and embed only the user's message at question time.
    """
    import numpy as np
    if not os.getenv("OPENAI_API_KEY"):
        raise AllModelsFailed("embed: no OpenAI API key")
    start = time.time()
    try:
        from openai import OpenAI
        resp = OpenAI(timeout=60).embeddings.create(model=EMBED_MODEL, input=texts)
        vectors = np.array([d.embedding for d in resp.data], dtype=np.float32)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {str(exc)[:160]}"
        if trace is not None:
            trace.append({"agent": agent, "task": "embed", "model": f"OpenAI {EMBED_MODEL}",
                          "ok": False, "seconds": round(time.time() - start, 2), "error": msg})
        raise AllModelsFailed(msg) from exc
    if trace is not None:
        trace.append({"agent": agent, "task": "embed", "model": f"OpenAI {EMBED_MODEL}",
                      "ok": True, "seconds": round(time.time() - start, 2), "error": ""})
    return vectors


def _log(trace, agent, task, model, ok, start, error=""):
    if trace is not None:
        trace.append({"agent": agent, "task": task, "model": MODEL_LABEL[model],
                      "first_choice": model == (FORCE_MODEL or ROUTES.get(task, ROUTES["summarize"])[0]),
                      "ok": ok, "seconds": round(time.time() - start, 2), "error": error})


def parse_json(text: str) -> dict:
    """Parse a JSON object even if the model wrapped it in ``` fences or extra words."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])
