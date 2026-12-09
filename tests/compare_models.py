"""Model comparison: task-based routing vs. one model for every task (costs API calls).

Owner: Weihe. AI-assisted with Claude (Anthropic), reviewed by Weihe.

Runs every question in tests/data/test_questions.csv through the whole app pipeline
(graph.run, with one earlier turn for follow-ups) once per configuration:
  routing  the normal routing table in core/llm.py
  length   routing + LENGTH_ROUTING_TOKENS: summaries with a short prompt go to gpt-4o-mini
  mini     FORCE_MODEL=mini   (gpt-4o-mini for every task)
  large    FORCE_MODEL=large  (gpt-4.1 for every task)
  gemini   FORCE_MODEL=gemini (Gemini for every task)
Embeddings (Intake retrieval) always use OpenAI text-embedding-3-small.

Measured per question:
- routing correct: every checked Router field matches (same rules as tests/eval_router.py)
- intake correct: the filed request type is one of `intake_types` (intake questions only)
- unsupported numbers: numbers in an LLM-written answer that are not in the computed facts
  (after rounding), the question, a year, or 1-12. This flags invented or LLM-computed figures.
- seconds, LLM calls, failed calls, answered by a fallback model, errors
- tokens and estimated cost per question (list prices in core/llm.py PRICE_PER_M)
Each configuration runs in its own process because core/llm.py reads FORCE_MODEL at import.

Usage (repo root):
  python tests/compare_models.py                      # all four configurations
  python tests/compare_models.py --configs routing    # one configuration
  python tests/compare_models.py --limit 6            # quick trial on the first 6 questions
  python tests/compare_models.py --every 4            # cheap trial: every 4th question
A result saved as tests/results/compare_keywords.csv (run with no API keys: keyword routing and
template answers) is the no-LLM baseline; it is added to the summary when present.
Writes tests/results/compare_<config>.csv and tests/results/compare_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pandas as pd  # noqa: E402

QUESTIONS = ROOT / "tests" / "data" / "test_questions.csv"
OUT_DIR = ROOT / "tests" / "results"
# Environment per configuration ("length" = task routing + short summaries to gpt-4o-mini).
CONFIGS = {"routing": {}, "mini": {"FORCE_MODEL": "mini"}, "large": {"FORCE_MODEL": "large"},
           "gemini": {"FORCE_MODEL": "gemini"}, "length": {"LENGTH_ROUTING_TOKENS": "1500"}}
# (?<![\d.]) and not (?<![\w.]): fact keys such as "cost_with_default_90%_target_$M" hold numbers too
NUM_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")


def numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals) for every number in the text; "13,254" -> (13254, 0), "2.79" -> (2.79, 2)."""
    out = []
    for whole, frac in NUM_RE.findall(text or ""):
        out.append((float(whole.replace(",", "") + (frac or "")), len(frac) - 1 if frac else 0))
    return out


def unsupported_numbers(answer: str, facts: dict, question: str) -> list[str]:
    """Numbers in the answer that cannot be traced to the facts (allowing rounding, % vs share
    and $M vs $), the question, a year, a small count (1-12) or "311". A number equal to the
    total of the forecast rows is returned as "sum=<n>": correct, but computed by the LLM
    (CLAUDE.md: numbers must come from the agents, not from LLM arithmetic)."""
    known = [v for v, _ in numbers(json.dumps(facts))] + [v for v, _ in numbers(question)]
    variants = set()
    for v in known:
        variants.update({v, v * 100, v / 100, v * 1e6, v / 1e6})
    rows = facts.get("forecast_2025") or []
    base = lambda r: r.get("requests_2025_forecast", r.get("requests", 0))  # key renamed Dec 8
    totals = {sum(base(r) for r in rows), sum(r.get("scenario_requests", base(r)) for r in rows)}
    bad = []
    for value, dec in numbers(answer):
        if 2023 <= value <= 2027 or (dec == 0 and 0 <= value <= 12) or value == 311:
            continue
        if any(abs(round(k, dec) - value) < 1e-9 or abs(k - value) < 1e-9 for k in variants):
            continue
        bad.append(f"sum={value:g}" if value in totals else f"{value:g}")
    return bad


def run_question(c: dict) -> dict:
    from eval_router import check_case
    from graph import run
    from agents.report_agent import build_facts

    history = []
    if c["prev_question"]:
        history = [{"role": "user", "content": c["prev_question"]},
                   {"role": "assistant", "content": c["prev_answer"]}]
    start = time.time()
    error = ""
    try:
        s = run(c["question"], history)
    except Exception as exc:  # the app should never raise; count it
        s, error = {}, f"{type(exc).__name__}: {str(exc)[:150]}"
    seconds = round(time.time() - start, 2)
    trace = s.get("trace") or []
    calls = [r for r in trace if r.get("task") not in ("embed", "-")]
    checks = check_case(c, s) if s else {"intent": False}
    intake_types = [t for t in c["intake_types"].split("|") if t]
    filed = (s.get("intake") or {}).get("request_type", "")
    report_llm = any(r.get("agent") == "report" and r.get("ok") for r in calls)
    bad_numbers = (unsupported_numbers(s.get("answer", ""), build_facts(s), c["question"])
                   if report_llm and s.get("intent") in ("forecast", "staffing", "whatif") else [])
    return {
        "id": c["id"], "category": c["category"], "question": c["question"],
        "routing_correct": all(checks.values()),
        "routing_wrong_fields": "|".join(k for k, v in checks.items() if not v),
        "intent": s.get("intent", ""),
        "intake_correct": (filed in intake_types) if intake_types else None,
        "intake_type": filed,
        "answer_ok": bool((s.get("answer") or "").strip()),
        "llm_answer": report_llm,
        "unsupported_numbers": "|".join(bad_numbers),
        "seconds": seconds,
        "llm_calls": len(calls),
        "failed_calls": sum(not r.get("ok") for r in trace),
        "call_errors": " || ".join(f"{r.get('model')}: {r.get('error', '')[:90]}"
                                   for r in trace if not r.get("ok")),
        "fallback_used": any(r.get("first_choice") is False and r.get("ok") for r in calls),
        "cost_usd": round(sum(r.get("cost_usd") or 0 for r in trace), 6),
        "tokens_in": sum(r.get("tokens_in") or 0 for r in calls),
        "tokens_out": sum(r.get("tokens_out") or 0 for r in calls),
        "max_prompt_tokens": max([r.get("tokens_in") or 0 for r in calls] or [0]),
        "report_prompt_tokens": next((r.get("tokens_in") or 0 for r in calls
                                      if r.get("agent") == "report" and r.get("ok")), 0),
        "models": "|".join(sorted({r["model"] for r in calls if r.get("ok")})),
        "answer": (s.get("answer") or "")[:4000],  # full answers for the blind advice check
        "error": error,
    }


def child(config: str, limit: int | None, workers: int, delay: float, every: int = 1) -> None:
    cases = pd.read_csv(QUESTIONS, dtype=str, keep_default_na=False).to_dict("records")
    cases = cases[:limit] if limit else cases
    cases = cases[::every] if every > 1 else cases

    def one(c):
        row = run_question(c)
        time.sleep(delay)  # stay under per-minute rate limits (Gemini free tier)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        df = pd.DataFrame(pool.map(one, cases))
    df.insert(0, "config", config)
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / f"compare_{config}.csv", index=False, encoding="utf-8")


def load(config: str) -> pd.DataFrame:
    """Read a result CSV back with real booleans (CSV stores them as "True"/"False"/"")."""
    df = pd.read_csv(OUT_DIR / f"compare_{config}.csv", keep_default_na=False)
    for col in ("routing_correct", "answer_ok", "llm_answer", "fallback_used"):
        df[col] = df[col].astype(str) == "True"
    for col in ("cost_usd", "max_prompt_tokens"):  # older result files have no cost columns
        if col not in df:
            df[col] = 0
    return df


def summarize(df: pd.DataFrame) -> dict:
    intake = df.loc[df.intake_correct.astype(str) != "", "intake_correct"].astype(str) == "True"
    flagged = [str(x).split("|") for x in df.loc[df.llm_answer, "unsupported_numbers"]]
    untraceable = sum(any(n and not n.startswith("sum=") for n in f) for f in flagged)
    self_sums = sum(any(n.startswith("sum=") for n in f) for f in flagged)
    return {
        "questions": len(df),
        "routing correct": f"{df.routing_correct.mean():.0%}",
        "intake correct": f"{intake.mean():.0%} ({int(intake.sum())}/{len(intake)})" if len(intake) else "n/a",
        "LLM answers with untraceable numbers": f"{untraceable}/{len(flagged)}",
        "LLM answers that add up numbers itself": f"{self_sums}/{len(flagged)}",
        "mean s / question": round(df.seconds.mean(), 1),
        "p90 s / question": round(df.seconds.quantile(0.9), 1),
        "LLM calls": int(df.llm_calls.sum()),
        "failed calls": int(df.failed_calls.sum()),
        "questions with fallback": int(df.fallback_used.sum()),
        "errors": int((df.error != "").sum()),
        "cost per question (USD)": f"{df.cost_usd.astype(float).mean():.5f}",
        "cost for all questions (USD)": f"{df.cost_usd.astype(float).sum():.4f}",
        "max prompt tokens (one call)": int(df.max_prompt_tokens.astype(int).max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="routing,mini,large,gemini,length")
    ap.add_argument("--length-threshold", default="1500",
                    help="LENGTH_ROUTING_TOKENS for the 'length' configuration")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel questions; keep 1: the MILP solver crashed when two ran at once")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait after each question")
    ap.add_argument("--every", type=int, default=1, help="only every n-th question (cheap trial)")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args.child, args.limit, args.workers, args.delay, args.every)

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for config in configs:
        if config not in CONFIGS:
            raise SystemExit(f"unknown config {config!r}; use {list(CONFIGS)}")
        extra = dict(CONFIGS[config])
        if config == "length":
            extra["LENGTH_ROUTING_TOKENS"] = args.length_threshold
        env = {**os.environ, "FORCE_MODEL": "", "LENGTH_ROUTING_TOKENS": "", **extra}
        cmd = [sys.executable, __file__, "--child", config, "--workers", str(args.workers),
               "--delay", str(args.delay if config != "gemini" else max(args.delay, 4.0))]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.every > 1:
            cmd += ["--every", str(args.every)]
        print(f"running {config} ...", flush=True)
        subprocess.run(cmd, env=env, check=True)

    shown = configs + (["keywords"] if (OUT_DIR / "compare_keywords.csv").exists() else [])
    rows = {c: summarize(load(c)) for c in shown if (OUT_DIR / f"compare_{c}.csv").exists()}
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "compare_summary.csv", encoding="utf-8")
    print("\n" + summary.to_string())
    for c in configs:
        df = load(c)
        misses = df[~df.routing_correct | (df.intake_correct.astype(str) == "False")
                    | (df.unsupported_numbers != "") | (df.error != "")]
        if len(misses):
            print(f"\n[{c}] problems:")
            for r in misses.itertuples():
                print(f"  {r.id} {r.question[:55]!r}: routing wrong={r.routing_wrong_fields or '-'} "
                      f"intake={r.intake_type or '-'} unsupported={r.unsupported_numbers or '-'} "
                      f"{('ERROR ' + r.error) if r.error else ''}")


if __name__ == "__main__":
    main()
