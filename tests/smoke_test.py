"""End-to-end check: runs test questions and FAILS (exit code 1) if anything is wrong.

Usage: python tests/smoke_test.py
- Without API keys it checks the pipeline (keyword routing + template answers).
- With API keys it also fails if any model call failed or if a step was answered by a
  fallback model instead of the first choice in the routing table, so a broken model
  can no longer hide behind the fallback.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.llm import available  # noqa: E402
from graph import run  # noqa: E402

# (question, allowed intents)
CASES = [
    ("How many crews does Transportation need in 2025?", {"staffing"}),
    ("What if a snowstorm doubles Public Works requests in February?", {"whatif"}),
    ("How many requests will Parks get in July?", {"forecast"}),
    ("There's a huge pothole on Centre St near Jackson Square.", {"intake"}),
    ("What's the weather tomorrow?", {"other"}),
    ("", {"other"}),
    ("How many potholes in Dorchester next week?", {"forecast", "other"}),
]

keys_on = any(available().values())
failures = []
for question, allowed in CASES:
    start = time.time()
    s = run(question)
    seconds = time.time() - start
    problems = []
    if not (s.get("answer") or "").strip():
        problems.append("empty answer")
    if s.get("intent") not in allowed:
        problems.append(f"intent {s.get('intent')!r}, expected {sorted(allowed)}")
    if s.get("intent") == "whatif" and not s.get("scenario"):
        problems.append("what-if without a scenario")
    if s.get("intent") in ("staffing", "whatif") and not (s.get("staffing") or {}).get("totals"):
        problems.append("no staffing result")
    if keys_on:
        for row in s.get("trace", []):
            if not row.get("ok"):
                problems.append(f"{row['agent']}: {row['model']} failed ({row['error']})")
            elif row.get("first_choice") is False:
                problems.append(f"{row['agent']}: answered by fallback {row['model']}")
    status = "PASS" if not problems else "FAIL"
    print(f"[{status}] {question!r}  intent={s.get('intent')}  {seconds:.1f}s")
    for row in s.get("trace", []):
        print(f"        {row['agent']:<8} {row['model']:<26} ok={row['ok']} {row['seconds']}s")
    for p in problems:
        print(f"        -> {p}")
    if problems:
        failures.append(question)

mode = "with API keys" if keys_on else "WITHOUT API keys (fallback mode only)"
print(f"\n{len(CASES) - len(failures)}/{len(CASES)} passed, {mode}.")
sys.exit(1 if failures else 0)
