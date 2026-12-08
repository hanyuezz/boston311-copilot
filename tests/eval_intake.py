"""Evaluate the Intake Agent on the hackathon's 45-message test set (costs API calls).

Owner: Weihe. Scoring is the same as the hackathon notebook (03_intake_assistant.ipynb, Section 5);
AI-assisted with Claude (Anthropic), reviewed by Weihe.

tests/data/intake_test_set.csv (v2): 30 clear, 9 ambiguous, 5 other-department, 1 not-311 message.
- A message counts as correct if the final type is in `acceptable_types`.
- If the agent asks a follow-up and the row has a scripted `clarification`, the answer after the
  clarification is scored (one follow-up round, like the app); otherwise the first answer is.
- "asks when it should" / "asks when it shouldn't" use `expected_follow_up`.
About 55 classify calls + 60 embedding calls with the default set-up (gpt-4o-mini, cents).

Usage (repo root):  python tests/eval_intake.py [--mode rag|full] [--limit N] [--workers 4]
Writes tests/results/intake_eval_<mode>.csv (one row per message) and prints the summary.
Use FORCE_MODEL=mini|large|gemini to evaluate a single model (model comparison).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from agents.intake_agent import catalog, classify  # noqa: E402
from core.llm import FORCE_MODEL  # noqa: E402

TEST_SET = ROOT / "tests" / "data" / "intake_test_set.csv"
OUT_DIR = ROOT / "tests" / "results"


def dept_of(t: str) -> str:
    return catalog().get(t, {}).get("department", "NONE")


def run_row(row: dict, mode: str) -> dict:
    trace: list = []
    start = time.time()
    try:
        first = classify(row["message"], trace=trace, mode=mode)
        asked = bool(first["follow_up_question"])
        second = (classify(row["message"], clarification=row["clarification"], trace=trace, mode=mode)
                  if asked and row["clarification"] else None)
        error = ""
    except Exception as exc:  # count as wrong, keep going
        first, second, asked, error = {"request_type": "ERROR", "candidates": []}, None, False, repr(exc)[:150]
    final = second or first
    ok = set(row["acceptable"])
    cands = final.get("candidates") or []
    calls = [r for r in trace if r.get("task") != "embed"]
    return {
        "id": row["id"], "category": row["category"], "message": row["message"],
        "pred_first": first["request_type"], "pred_final": final["request_type"],
        "acceptable": "|".join(row["acceptable"]),
        "type_correct": final["request_type"] in ok,
        "dept_correct": dept_of(final["request_type"]) in {dept_of(t) for t in ok},
        "retrieval_hit": (bool(ok & set(cands)) if cands and "UNCLEAR" not in ok else None),
        "asked_follow_up": asked, "expected_follow_up": bool(int(row["expected_follow_up"])),
        "follow_up_question": first.get("follow_up_question", ""),
        "seconds": round(time.time() - start, 2),
        "models": "|".join(sorted({r["model"] for r in calls if r.get("ok")})),
        "fallback_used": any(r.get("first_choice") is False and r.get("ok") for r in calls),
        "failed_calls": sum(not r.get("ok") for r in trace),
        "candidates": "|".join(cands), "error": error,
    }


def summarize(s: pd.DataFrame) -> dict:
    hits = s["retrieval_hit"].dropna().astype(float)
    return {
        "type accuracy (all)": s.type_correct.mean(),
        "type accuracy (clear)": s[s.category == "clear"].type_correct.mean(),
        "department accuracy (all)": s.dept_correct.mean(),
        "retrieval recall (top-5)": hits.mean() if len(hits) else float("nan"),
        "asks when it should": s[s.expected_follow_up].asked_follow_up.mean(),
        "asks when it shouldn't": s[~s.expected_follow_up].asked_follow_up.mean(),
        "seconds per message (mean)": s.seconds.mean(),
        "messages with a fallback model": int(s.fallback_used.sum()),
        "failed calls": int(s.failed_calls.sum()),
        "errors": int((s.error != "").sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rag", "full"], default="rag",
                    help="rag = retrieval top-5 (default); full = all 170 types in the prompt")
    ap.add_argument("--limit", type=int, help="only the first N messages (quick check)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    test = pd.read_csv(TEST_SET).fillna("")
    test["acceptable"] = test["acceptable_types"].str.split("|")
    if args.limit:
        test = test.head(args.limit)
    rows = test.to_dict("records")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        scored = pd.DataFrame(pool.map(lambda r: run_row(r, args.mode), rows))

    OUT_DIR.mkdir(exist_ok=True)
    tag = args.mode + (f"_{FORCE_MODEL}" if FORCE_MODEL else "")
    out = OUT_DIR / f"intake_eval_{tag}.csv"
    scored.to_csv(out, index=False, encoding="utf-8")
    print(f"\nIntake eval: {len(scored)} messages, mode={args.mode}, "
          f"model={'routing' if not FORCE_MODEL else FORCE_MODEL}  ->  {out.relative_to(ROOT)}")
    for k, v in summarize(scored).items():
        print(f"  {k:<32} {v:.0%}" if isinstance(v, float) and k != "seconds per message (mean)"
              else f"  {k:<32} {v:.1f}" if isinstance(v, float) else f"  {k:<32} {v}")
    wrong = scored[~scored.type_correct | (scored.asked_follow_up != scored.expected_follow_up)]
    if len(wrong):
        print("\nMisses (wrong type, or asked/did not ask when it should have):")
        for r in wrong.itertuples():
            print(f"  {r.id} [{r.category}] {r.message[:60]!r} -> {r.pred_final} "
                  f"(ok: {r.acceptable[:60]}; asked={r.asked_follow_up}){' ERROR ' + r.error if r.error else ''}")


if __name__ == "__main__":
    main()
