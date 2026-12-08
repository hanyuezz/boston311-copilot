"""Evaluate the Router Agent on tests/data/router_cases.csv (one LLM call per case, cents).

Owner: Weihe. AI-assisted with Claude (Anthropic), reviewed by Weihe.

Each case is one question, optionally after one earlier turn (prev_question / prev_answer), so
follow-ups like "And Parks?" can be tested. Columns with the expected router output:
  intents      allowed intents, "|"-separated
  departments  codes "|"-separated; empty = all four (an explicit list of all four also counts);
               "*" = not checked
  months       "|"-separated; empty = all months; "*" = not checked
  expect_note  1 = must add a caveat note, 0 = must not, * = not checked
  scenario     what-if multipliers "DEPT:month:factor|..." (must match exactly); empty = none;
               "ALL" = every department, month 0 = every month
  service_target, budget_m   expected value; empty = must be absent
A case passes only if every checked field matches.

Usage (repo root):  python tests/eval_router.py [--workers 4]
Writes tests/results/router_eval[_<FORCE_MODEL>].csv and prints accuracy and misses.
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

from agents.router_agent import router_agent  # noqa: E402
from core.llm import FORCE_MODEL  # noqa: E402
from core.state import DEPARTMENTS  # noqa: E402

CASES = ROOT / "tests" / "data" / "router_cases.csv"
OUT_DIR = ROOT / "tests" / "results"
ALL_DEPTS = set(DEPARTMENTS)


def _list(cell: str) -> list[str]:
    return [x for x in str(cell).split("|") if x]


def check_case(c: dict, out: dict) -> dict:
    """Return {field: True/False} for every checked field."""
    got_depts = set(out.get("departments") or [])
    got_depts = set() if got_depts == ALL_DEPTS else got_depts
    res = {"intent": out.get("intent") in _list(c["intents"])}
    if c["departments"] != "*":
        res["departments"] = got_depts == set(_list(c["departments"]))
    if c["months"] != "*":
        res["months"] = sorted(out.get("months") or []) == sorted(int(m) for m in _list(c["months"]))
    if c["expect_note"] != "*":
        real_notes = [n for n in out.get("notes") or [] if "keyword fallback" not in n]
        res["notes"] = bool(real_notes) == (c["expect_note"] == "1")
    expected_sc: dict = {}
    for item in _list(c["scenario"]):  # "ALL" = every department, month 0 = every month
        d, m, f = item.split(":")
        for dept in (sorted(ALL_DEPTS) if d == "ALL" else [d]):
            for month in (range(1, 13) if int(m) == 0 else [int(m)]):
                expected_sc.setdefault(dept, {})[month] = float(f)
    got_sc = {d: {int(m): round(float(f), 3) for m, f in v.items()} for d, v in (out.get("scenario") or {}).items()}
    if expected_sc or "whatif" in _list(c["intents"]):
        res["scenario"] = got_sc == expected_sc
    for key in ("service_target", "budget_m"):
        want = c[key]
        res[key] = (key not in out) if want == "" else abs(float(out.get(key, -1)) - float(want)) < 1e-6
    return res


def run_case(c: dict) -> dict:
    history = []
    if c["prev_question"]:
        history = [{"role": "user", "content": c["prev_question"]},
                   {"role": "assistant", "content": c["prev_answer"]}]
    start = time.time()
    out = router_agent({"question": c["question"], "history": history, "trace": []})
    checks = check_case(c, out)
    calls = out.get("trace") or []
    return {
        "id": c["id"], "category": c["category"], "question": c["question"],
        "passed": all(checks.values()), "failed_fields": "|".join(k for k, v in checks.items() if not v),
        "intent": out.get("intent"), "departments": "|".join(out.get("departments") or []),
        "months": "|".join(map(str, out.get("months") or [])), "notes": " / ".join(out.get("notes") or []),
        "scenario": str(out.get("scenario") or ""), "service_target": out.get("service_target", ""),
        "budget_m": out.get("budget_m", ""), "seconds": round(time.time() - start, 2),
        "model": "|".join(r["model"] for r in calls if r.get("ok")),
        "fallback_used": any(r.get("first_choice") is False and r.get("ok") for r in calls)
                         or any("keyword fallback" in n for n in out.get("notes") or []),
        **{f"ok_{k}": v for k, v in checks.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cases = pd.read_csv(CASES, dtype=str, keep_default_na=False).to_dict("records")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        df = pd.DataFrame(pool.map(run_case, cases))

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"router_eval{'_' + FORCE_MODEL if FORCE_MODEL else ''}.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"\nRouter eval: {len(df)} cases, model={'routing' if not FORCE_MODEL else FORCE_MODEL} "
          f"-> {out.relative_to(ROOT)}")
    print(f"  all fields correct        {df.passed.mean():.0%}  ({int(df.passed.sum())}/{len(df)})")
    for col in [c for c in df.columns if c.startswith("ok_")]:
        s = df[col].dropna().astype(bool)
        print(f"  {col[3:]:<25} {s.mean():.0%}  ({int(s.sum())}/{len(s)})")
    print("  by category:", df.groupby("category").passed.mean().map("{:.0%}".format).to_dict())
    print(f"  seconds per case (mean)   {df.seconds.mean():.1f}   fallback used: {int(df.fallback_used.sum())}")
    misses = df[~df.passed]
    if len(misses):
        print("\nMisses:")
        for r in misses.itertuples():
            print(f"  {r.id} [{r.category}] {r.question!r} -> intent={r.intent} depts={r.departments or 'all'} "
                  f"months={r.months or 'all'} notes={r.notes[:70]!r} scenario={r.scenario} "
                  f"target={r.service_target} budget={r.budget_m}  (wrong: {r.failed_fields})")


if __name__ == "__main__":
    main()
