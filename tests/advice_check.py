"""Blind advice check for staffing / what-if answers (no API calls).

Owner: Weihe. Script written with Claude (Anthropic); the 55 judgements in
tests/results/advice_judgements.txt were made by Claude with configuration names hidden
(A-D shuffled per question, key in advice_blind_key.json), then unblinded by "score".
Usage (repo root, after tests/compare_models.py):
  python tests/advice_check.py prepare   # writes advice_blind_answers.md + advice_blind_key.json
  python tests/advice_check.py score     # reads advice_judgements.txt -> compare_advice_check.csv
Rubric: "specific" = gives the figures asked for and any advice is tied to plan numbers
(crews, month, $); "consistent" = nothing contradicts the facts; sound = both.

Run from the repo root. Step "prepare": computes the true facts for every staffing / what-if
test question from its labels (Forecast + Staffing agents, offline), shuffles the 4 configs'
answers per question and writes a blinded file plus a separate key. Step "score": reads the
judgements file (one line per answer: "<id> <letter> <specific 0/1> <consistent 0/1> <reason>")
and unblinds them.
"""
import json
import os
import random
import sys

sys.path[:0] = [os.getcwd()]
import core.llm as llm  # noqa: E402  (loads secrets; dropped below so nothing calls an API)

for k in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
    os.environ.pop(k, None)

import pandas as pd  # noqa: E402

SCRATCH = os.path.join(os.getcwd(), "tests", "results")
CONFIGS = ["routing", "mini", "large", "gemini"]


def labels_to_state(c: dict) -> dict:
    split = lambda s: [x for x in str(s).split("|") if x and x != "*"]
    scenario = {}
    for item in split(c["scenario"]):
        d, m, f = item.split(":")
        depts = ["PWDx", "BTDT", "PARK", "ISD"] if d == "ALL" else [d]
        for dd in depts:
            for mm in (range(1, 13) if m == "0" else [int(m)]):
                scenario.setdefault(dd, {})[mm] = float(f)
    intent = split(c["intents"])[0]
    s = {"question": c["question"], "intent": intent, "departments": split(c["departments"]),
         "months": [int(m) for m in split(c["months"])], "scenario": scenario, "notes": [],
         "trace": [], "history": []}
    if c["service_target"]:
        s["service_target"] = float(c["service_target"])
    if c["budget_m"]:
        s["budget_m"] = float(c["budget_m"])
    return s


def prepare() -> None:
    from agents.forecast_agent import forecast_agent
    from agents.staffing_agent import staffing_agent
    from agents.report_agent import build_facts

    q = pd.read_csv("tests/data/test_questions.csv", dtype=str, keep_default_na=False)
    q = q[q.intents.str.contains("staffing|whatif")]
    answers = {c: pd.read_csv(f"tests/results/compare_{c}.csv", keep_default_na=False).set_index("id")
               for c in CONFIGS}
    rng = random.Random(20261208)
    key, out = {}, []
    for c in q.to_dict("records"):
        s = labels_to_state(c)
        if c["prev_question"]:  # follow-up: the labels already hold the merged settings
            s["question"] = c["prev_question"] + " / " + c["question"]
        s.update(forecast_agent(s))
        s.update(staffing_agent(s))
        facts = build_facts(s)
        facts.pop("forecast_2025", None)  # long monthly rows; totals and plans stay
        order = CONFIGS[:]
        rng.shuffle(order)
        key[c["id"]] = dict(zip("ABCD", order))
        out.append(f"## {c['id']}: {c['question']}\n")
        if c["prev_question"]:
            out.append(f"(follow-up to: {c['prev_question']})\n")
        out.append("FACTS:\n```\n" + json.dumps(facts, indent=0)[:6000] + "\n```\n")
        for letter, cfg in zip("ABCD", order):
            out.append(f"**{letter}:** " + answers[cfg].loc[c["id"], "answer"].replace("\n", " ") + "\n")
        out.append("\n")
    with open(os.path.join(SCRATCH, "advice_blind_answers.md"), "w", encoding="utf-8") as f:
        f.write("".join(out))
    with open(os.path.join(SCRATCH, "advice_blind_key.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    print(len(key), "questions written")


def score() -> None:
    key = json.load(open(os.path.join(SCRATCH, "advice_blind_key.json"), encoding="utf-8"))
    rows = []
    for line in open(os.path.join(SCRATCH, "advice_judgements.txt"), encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        qid, letter, spec, cons, *reason = line.split()
        rows.append({"id": qid, "config": key[qid][letter], "specific": int(spec),
                     "consistent": int(cons), "reason": " ".join(reason)})
    df = pd.DataFrame(rows)
    df["sound"] = df.specific & df.consistent
    df.to_csv("tests/results/compare_advice_check.csv", index=False, encoding="utf-8")
    summary = df.groupby("config")[["specific", "consistent", "sound"]].sum().reindex(CONFIGS)
    summary["answers"] = df.groupby("config").size().reindex(CONFIGS)
    print(summary)
    print(df[df.consistent == 0][["id", "config", "reason"]].to_string())


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()
