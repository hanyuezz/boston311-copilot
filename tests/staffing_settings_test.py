"""Offline checks for user-set service targets and budget caps (no API calls, no cost).

Usage: python tests/staffing_settings_test.py   (exits 1 on any failure)
Covers the Router (keyword fallback + validation of LLM output), the Staffing Agent's budget
search, the Report Agent's facts/template, and the whole pipeline with every LLM switched off.
AI-assisted: drafted with Claude (Anthropic), reviewed by the team.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import core.llm  # noqa: E402

core.llm.available = lambda: {"mini": False, "large": False, "gemini": False}  # offline

from agents.report_agent import _pct  # noqa: E402
from agents.router_agent import _validate, keyword_route  # noqa: E402
from agents.staffing_agent import _base_cost_m, staffing_agent  # noqa: E402
from graph import run  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures.append(name)


# ---- Router: keyword fallback ----------------------------------------------------------
r = keyword_route("What if we aim for 95%?")
check("fallback: 'aim for 95%' is a target, not a demand change",
      r["intent"] == "staffing" and r.get("service_target") == 0.95 and not r["scenario"], r)
r = keyword_route("What if demand rises 60% in July and we aim for 95%?")
check("fallback: demand +60% and target 95% are told apart",
      r["intent"] == "whatif" and r.get("service_target") == 0.95
      and r["scenario"]["PWDx"] == {7: 1.6}, r)
for text, budget in [("We only have $14.6M for crews", 14.6), ("Budget is 14.6 million", 14.6),
                     ("We have $14,600,000", 14.6), ("Parks budget $500k", 0.5)]:
    r = keyword_route(text)
    check(f"fallback budget: {text!r} -> {budget}", r.get("budget_m") == budget, r)
check("fallback: plain staffing question has no settings",
      "service_target" not in keyword_route("How many crews does Transportation need?"))

# ---- Router: validation of LLM output --------------------------------------------------
check("validate: 95 -> 0.95", _validate({"intent": "staffing", "service_target": 95}).get("service_target") == 0.95)
check("validate: out-of-range target dropped", "service_target" not in _validate({"intent": "staffing", "service_target": 1.5}))
check("validate: dollars -> $M", _validate({"intent": "staffing", "budget_m": 14_600_000}).get("budget_m") == 14.6)
check("validate: negative / text budget dropped",
      "budget_m" not in _validate({"intent": "staffing", "budget_m": -3})
      and "budget_m" not in _validate({"intent": "staffing", "budget_m": "abc"}))
v = _validate({"intent": "staffing", "service_target": 1.0, "notes": []})
check("validate: 100% target becomes 99% with a note",
      v.get("service_target") == 0.99 and any("99%" in n for n in v["notes"]), v)
r = keyword_route("What if we aim for 100% on time?")
check("fallback: 100% target becomes 99% with a note",
      r.get("service_target") == 0.99 and any("99%" in n for n in r["notes"]), r)
check("validate: $1 budget kept (not rounded to 0)",
      _validate({"intent": "staffing", "budget_m": 0.000001}).get("budget_m") == 0.000001)
check("money display: $1 and $14.6M", __import__("agents.report_agent", fromlist=["_money"])._money(0.000001) == "$1"
      and __import__("agents.report_agent", fromlist=["_money"])._money(14.6) == "$14.60M")
check("validate: budget turns 'other' into staffing", _validate({"intent": "other", "budget_m": 14.6})["intent"] == "staffing")

# ---- Staffing Agent ----------------------------------------------------------------------
default = staffing_agent({"intent": "staffing"})["staffing"]
check("default plan still uses 90%", default["target"] == 0.9)
s95 = staffing_agent({"intent": "staffing", "service_target": 0.95})["staffing"]
check("95% target costs more than 90%",
      s95["target"] == 0.95 and s95["totals"]["base_cost_m"] > default["totals"]["base_cost_m"])
check("default-target cost given for comparison",
      s95["settings"]["default_target_cost_m"] == default["totals"]["base_cost_m"])

key = tuple(["PWDx", "BTDT", "PARK", "ISD"])
fit = staffing_agent({"intent": "staffing", "budget_m": 14.6})["staffing"]
t = fit["target"]
check("budget $14.6M: plan fits", fit["settings"]["budget_fits"] and fit["totals"]["base_cost_m"] <= 14.6, fit["totals"])
check("budget $14.6M: highest target that fits",
      t is not None and (_base_cost_m(key, round(t + 0.01, 2)) or 1e9) > 14.6, t)
check("budget $14.6M: still 86% (numbers in report, slides and video)", t == 0.86, t)

# Dec 9: a budget above the 90% plan's cost searches upward too ($15M used to stop at 90%)
big = staffing_agent({"intent": "staffing", "budget_m": 15.0})["staffing"]
check("budget $15M: higher than the 90% default", big["target"] > 0.9, big["target"])
check("budget $15M: highest target that fits",
      big["totals"]["base_cost_m"] <= 15.0
      and (_base_cost_m(key, round(big["target"] + 0.01, 2)) or 1e9) > 15.0, big["target"])
check("budget $20M: capped at 99%", staffing_agent({"intent": "staffing", "budget_m": 20.0})["staffing"]["target"] == 0.99)
both = staffing_agent({"intent": "staffing", "service_target": 0.95, "budget_m": 15.0})["staffing"]
check("target 95% + budget $15M: keeps the user's 95% (no search above it)", both["target"] == 0.95, both["target"])

short = staffing_agent({"intent": "staffing", "budget_m": 14.0})["staffing"]
ss = short["settings"]
check("budget $14M: reported as not enough, with the gap",
      ss["budget_fits"] is False and ss["budget_gap_m"] == round(ss["min_cost_m"] - 14.0, 2) > 0, ss)
check("staffing output is JSON-serializable", bool(json.dumps([default, s95, fit, short])))

# ---- Report Agent + whole pipeline, no LLM -----------------------------------------------
check("percent display: 57% stays 57%", _pct(0.57) == "57%")
a = run("We only have $14M. How should we staff crews?")
check("pipeline (no LLM): too-small budget explained", "not enough" in a["answer"] and "14.12" in a["answer"], a["answer"])
a = run("We only have $14.6M. How should we staff crews?")
check("pipeline (no LLM): budget plan explained", "Budget $14.60M" in a["answer"], a["answer"])
a = run("What if we aim for 95%?")
check("pipeline (no LLM): target plan explained", "Service target 95%" in a["answer"], a["answer"])
a = run("What if a snowstorm doubles Public Works requests in February?")
st = a.get("staffing") or {}
check("pipeline (no LLM): what-if unchanged (90%, no budget, re-planned)",
      a["intent"] == "whatif" and st.get("target") == 0.9
      and st["settings"]["requested_target"] is None and st["settings"]["budget_m"] is None
      and "scenario_new_plan_cost_m" in st["totals"], st.get("settings"))

print(f"\n{'All passed' if not failures else f'{len(failures)} FAILED'}.")
sys.exit(1 if failures else 0)
