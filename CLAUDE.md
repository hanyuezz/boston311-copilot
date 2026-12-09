# CLAUDE.md: project context for Claude Code

## Project
Boston 311 Operations Copilot, the final project for IE 5374 Applied Generative AI
(Northeastern University, Prof. Mohammad Dehghani). Team 8: Ruoxi Chen, Weihe Pan, Hanyue Zhu.
A multi-agent assistant: users ask open-ended questions about 2025 demand forecasts, crew plans and
what-if scenarios, or report a 311 problem as a resident.
Built on the team's Module 7 hackathon (Boston 311 topic): A = data + 2025 demand forecast,
B = MILP crew-staffing model, C = RAG intake assistant over 170 request types.

**Final deadline: Sat Dec 12, 2026, 11:59 PM ET (8:59 PM PT). Team plans to submit Saturday afternoon PT.**

## Course project requirements (from the proposal brief)
1. Handles open-ended queries: interprets user input, extracts key insights, generates relevant responses
2. Multi-agent architecture: multiple agents with distinct roles (reasoning, generation, decision-making, optimization)
3. Interactive user interface: real-time engagement, dynamic content, intuitive navigation
4. Multiple LLMs: at least three different LLMs with intelligent routing to pick the best model per task
5. Scalability and adaptability: modular design for future expansion and integrations

## What the proposal (submitted Nov 22) promised
Router, Intake (RAG), Forecast, Staffing (MILP, what-if re-planning) and Report agents in LangGraph;
three LLMs routed by task type, input length and cost with fallback on failure; Streamlit chat panel
next to live forecast and crew-plan charts; modular agents; demo of (1) a resident request classified
and routed, (2) a manager asking for next year's crew plan, (3) a what-if question updating the plan
and charts. The proposal listed GPT-4o-mini, Claude and Gemini; Claude was later replaced by GPT-4.1
(see "Models"). Explain this change in the report as an iteration decision.

## Required deliverables (one zip on Canvas)
- Working application: functional multi-agent system with 2+ LLMs and an interactive UI.
  Demo link: if deployed, include the URL and any credentials needed.
- Python Colab notebook: well-documented code with markdown explanations and executable demos;
  submit the entire notebook + a shared link set to "Anyone with the link can view".
- Project report and technical documentation (PDF), 3-5 pages: process, decisions, results,
  system architecture diagrams, agent roles, and model selection criteria.
- Presentation slides (PDF or PowerPoint), 8-12 slides: problem statement, approach, demo,
  and a Contributions slide.
- Recorded presentation, 10 minutes max: product walk-through, architecture, main insight.

## Grading rubric (100 pts)
1. Technical implementation (25): multi-agent architecture functional and clearly structured (5);
   at least 2 LLMs with explicit routing or model-selection rationale (5); code quality: modular,
   readable, reusable, minimal duplication (5); end-to-end pipeline runs reliably, no broken
   dependencies or missing steps (5); handles edge cases, invalid input and failure modes gracefully (5)
2. User experience (25): interactive UI clear, usable, visually clean (6); AI output coherent,
   accurate, grounded, useful (7); handles open-ended queries without collapsing or hallucinating (6);
   responsiveness and output formatting (6)
3. Innovation and complexity (20): originality of problem framing or approach (6); technical depth
   beyond baseline: RAG, agents, tool-calling, structured output, memory (7); creative problem-solving:
   non-obvious design choices, novel features, real-world grounding or external validation (7)
4. Documentation and presentation (15): written report 3-5 pages (5); architecture diagram + model
   selection rationale + agent roles (3); slides 8-12 with Contributions slide (4); recorded demo (3)
5. Project management (15): deadlines met (5); equal contribution documented in the Contributions
   slide (5); iteration and response to feedback, evidence of refinement (5)
Success strategies from the brief: iterative testing with diverse queries; performance metrics
(response quality, processing time, user satisfaction); model comparison showing how routing
improves performance; user-centered, responsive interface.

## Team division of work
Teammates using Claude Code: tell it who you are ("I am Weihe") so it works on your own tasks and files.
**Hanyue**
- Done: system skeleton (architecture, starter versions of all agents, LLM routing layer, LangGraph
  flow, Streamlit UI, smoke test), Staffing agent with what-if re-planning, API keys
- Done: ran end to end with real keys and fixed errors; GitHub repo; staffing enhancements
  (user-set service target "aim for 95%" and budget cap "only $14.6M")
- Add teammates to the GitHub repo
- UI: what-if before/after chart and crew-plan chart; deploy to Streamlit Community Cloud
  (before Thu Dec 10: the video is recorded on the deployed app)
- Thu Dec 10: merge teammates' code, make the whole app run
- Merge the report (single PDF, 3-5 pages)
- Video: one continuous live demo of the web app, staffing + what-if results, Contributions slide
**Weihe**
- Replace the starter Intake agent with the hackathon RAG (type cards, top-5 retrieval, enum
  structured output); improve the Router (follow-up questions using chat history)
- Write 30-40 test questions; run the model comparison (single model vs routing: accuracy, speed,
  failures) using FORCE_MODEL; final numbers on the merged code after Thu Dec 10
- The proposal promised routing by task type, input length and cost; core/llm.py routes by task
  type only. Add input-length/cost rules, or explain the change in the report as an iteration decision
- Merge the slides
- Video: architecture, model routing, intake assistant, comparison results
**Ruoxi**
- Forecast agent: add 2023-2024 actuals for comparisons; Report agent: better prompts and
  edge-case replies (off-topic, district/weekly data, other years)
- Colab notebook explaining each agent with runnable demos and a public view link (build it now,
  run it on the merged code after Thu Dec 10; keys via Colab Secrets, never in a cell)
- Edit the final video and add subtitles
- Video: problem background, demand forecast, answer generation
**Everyone**: write their own sections of the report and slides; log every improvement
(what changed, before/after effect) in the shared sheet as iteration evidence.
**Coordination**: Report edge-case replies (Ruoxi) depend on the Router's intent and notes (Weihe):
announce Router output changes in the group. Forecast: add new fields only, never rename existing
ones (app charts and Staffing use them). Announce changes to shared files (core/state.py,
core/llm.py, graph.py, app.py) before making them. Router and Report contain the service-target /
budget parts added by Hanyue: keep them (tests/staffing_settings_test.py checks them).
Past years (done Dec 8): the Forecast Agent adds 2023-2024 actuals (Ruoxi) and the Router prompt
lists them, so "How many Parks requests were there in 2024?" is intent "forecast" with no
"no data" note (Weihe). Only years after 2025 (or before 2023) get a note.

## Report, slides and video division
Each person's report section, slides and video segment cover the same content (their own part).
Shared files: one Google Doc for the report (Hanyue merges), one Google Slides deck (Weihe merges;
template and the single architecture diagram fixed by Wed Dec 9), one Google Sheet for the iteration log.

| Order | Who | Report (~4.5 pages total) | Slides (10 total) | Video (one segment each, ~9.5 min total) |
|---|---|---|---|---|
| 1 | Ruoxi | Problem background, demand forecast, answer generation (~1.5 p) | Problem background; data and demand forecast; answer generation (numbers only from computed facts) | ~3 min |
| 2 | Weihe | Architecture, model routing and selection rationale, intake RAG, model comparison (~1.5 p) | Architecture; model routing; intake assistant; model comparison results | ~3 min |
| 3 | Hanyue | Staffing, what-if, budget/target; iteration; limitations and AI use (~1.5 p) | Staffing / what-if / budget; iteration and lessons; Contributions slide | ~3.5 min, ends on the Contributions slide |

Each video segment = own slides first, then a screen recording of the deployed web app showing
their own feature. Together these cover the three demo scenarios promised in the proposal:
- Ruoxi: "How many requests will Parks get in July?" (forecast)
- Weihe: "There's a big pothole on Centre St." (resident report classified and routed)
- Hanyue: "How many crews does Transportation need?" then "What if a snowstorm doubles Public
  Works requests in February?" (crew plan, what-if re-planning and charts)
The app must be deployed before Thu Dec 10 so everyone can record and send their segment to
Ruoxi by Fri Dec 11 afternoon.

## Timeline
- Wed Dec 9 night: each person's code done and pushed
- Thu Dec 10: merge and test together, fix problems the same day
- Fri Dec 11 afternoon: own video segment recorded and sent to Ruoxi
- Fri Dec 11 night: own report and slide sections written
- Sat Dec 12 afternoon: merged report, slides and video; zip and submit

## Architecture
```
question -> Router --intake----------> Intake ---------------------> Report -> answer
                   --forecast--------> Forecast -------------------> Report
                   --staffing/whatif-> Forecast -> Staffing -------> Report
                   --other-----------------------------------------> Report
```
| File | Owner | Role |
|---|---|---|
| core/state.py | all | Shared state keys (CopilotState TypedDict) |
| core/llm.py | Weihe | `ask()` routing + fallback + trace (optional `schema=` for structured output); `embed()`; reads .streamlit/secrets.toml |
| core/retrieval.py | Weihe | numpy cosine top-k over pre-embedded request-type cards |
| core/staffing_model.py | Hanyue | Hackathon MILP (scipy.optimize.milp) + FIFO backlog simulation |
| agents/router_agent.py | Weihe | LLM JSON extraction + validation + keyword fallback; data-limit questions -> forecast/staffing + notes; follow-up answers -> intake |
| agents/intake_agent.py | Weihe | Hackathon RAG: top-5 retrieval over 170 request types, enum structured output, one follow-up round; department/queue from data/request_types.csv |
| scripts/build_intake_index.py | Weihe | Builds data/type_cards.json + data/type_vectors.npy (run once; already committed) |
| agents/forecast_agent.py | Ruoxi | 2025 forecast from data/forecast_2025.csv, applies what-if multipliers |
| agents/staffing_agent.py | Hanyue | 90% service-target plan; what-if: old plan under new demand + re-optimized plan |
| agents/report_agent.py | Ruoxi | Grounded answer from a FACTS json only; template fallback |
| graph.py | Hanyue | LangGraph StateGraph; `run(question, history)`; plain-Python fallback if langgraph missing |
| app.py | Hanyue | Streamlit UI: chat left, charts/tables/trace right |
| charts.py | Hanyue | Altair charts: what-if before/after (on-time, cost) and crews per month by department |
| tests/smoke_test.py | all | 7 questions; exits 1 on failure; with keys also fails on any model failure or fallback |
| tests/staffing_settings_test.py | Hanyue | Offline (no API cost): service target / budget extraction, budget search, report facts |
| tests/eval_intake.py | Weihe | Intake accuracy on the 45-message hackathon test set (tests/data/intake_test_set.csv); costs API calls |
| tests/eval_router.py | Weihe | Router accuracy on tests/data/router_cases.csv (30 cases incl. follow-ups and past years); costs API calls |
| tests/compare_models.py | Weihe | Model comparison on tests/data/test_questions.csv (36 questions): routing vs FORCE_MODEL=mini/large/gemini, plus a no-LLM keyword baseline; routing / intake accuracy, untraceable numbers, latency, failures; costs API calls; run with 1 worker (two MILP solves at once crashed the process) |
| tests/advice_check.py | Weihe | Blind advice check of staffing / what-if answers from compare_models (offline): shuffles configs, scores "specific" and "consistent with the plan" from tests/results/advice_judgements.txt |

Data: data/forecast_2025.csv (2025 monthly forecast by department) and data/monthly_demand.csv
(2023-2024 actuals), from Analyze Boston 311 data. Monthly, citywide by department (PWDx, BTDT,
PARK, ISD): no district, weekly or daily data. Staffing model parameters come from the hackathon
brief (crew capacity per day, 21 working days, annual crew cost, 1-month hiring lead, 25% release
cost, Parks seasonal crews Apr-Oct at 1.3x, $20 overdue + $100 if 30+ days late).

## Models and routing (core/llm.py)
| Task | First choice | Fallback | Reason |
|---|---|---|---|
| classify | gpt-4o-mini | gemini, gpt-4.1 | cheap, fast, reliable JSON |
| reason | gpt-4.1 | gpt-4o-mini, gemini | stronger trade-off reasoning (staffing, what-if) |
| summarize | gemini-3.5-flash | gpt-4.1, gpt-4o-mini | long context, fast table-to-text |
Embeddings: text-embedding-3-small. `FORCE_MODEL=mini|large|gemini` sends every task to one model
(for the routing-vs-single-model comparison). Every call is logged in `state["trace"]`, with
tokens_in / tokens_out / cost_usd (list prices in `PRICE_PER_M`: gpt-4o-mini $0.15/$0.60,
gpt-4.1 $2/$8, gemini-3.5-flash $1.50/$9 per 1M tokens, from public pricing tables Dec 7).
Proposal item "routing by input length and cost" (iteration decision, Dec 7): a model is skipped
when the prompt does not fit its context window (`CONTEXT_TOKENS`), but the longest prompt is
~4K tokens, so this never fires in our workload. Optional `LENGTH_ROUTING_TOKENS` (off) sends
short summaries to gpt-4o-mini: 38% cheaper and 24% faster on the 36 test questions, but
gpt-4o-mini added numbers up itself in 4/25 answers and got one wrong (8,082 written as 7,082), so
task routing stays the default (results: tests/results/item31_compare_*.csv). Cost is handled by
sending the high-volume task (classify) to the cheapest model; ~$0.003 per question overall.
Keys: OpenAI + Gemini only, shared by the team; each member fills their own local
.streamlit/secrets.toml. Budget is limited: avoid large repeated test loops.

Known API facts (verified Dec 2026; re-check docs before changing models):
- Claude was dropped: it rejected the temperature parameter we used. Do not re-add without testing.
- gpt-4o-mini and gpt-4.1 are deprecated; OpenAI API shutdown is Jan 14, 2027 (after our deadline).
- GPT-5 / o-series reject `temperature` and need `max_completion_tokens` (handled in `_call_openai`).
  Older GPT-5 snapshots are removed from the API on Dec 11, 2026: avoid them.
- gemini-2.5-flash was shut down Oct 16, 2026. Gemini 3.x: do not set temperature; use
  `ThinkingConfig(thinking_level="low")`, not thinking_budget. Needs google-genai >= 1.51.
- Streamlit: `use_container_width` is deprecated; do not use it.

## Rules
- Agents are `def x_agent(state) -> dict` returning only the keys they change. Do not rename state
  keys or agent functions; adding new optional keys is fine (document them in core/state.py).
- All LLM calls go through `core.llm.ask()` / `embed()`, never a provider SDK directly.
- Every LLM call must have a fallback (`except AllModelsFailed`), so the app never crashes.
- Numbers in answers must come from agents (forecast data, MILP), never from the LLM.
- Never commit `.streamlit/secrets.toml` or print API keys. GitHub web drag-and-drop upload ignores
  .gitignore; always check `git status` before committing.
- Run `python tests/smoke_test.py` before every push; with keys it must show 7/7 passed.
  Also run `python tests/staffing_settings_test.py` (offline, free); it must show "All passed".
- Mark AI-generated code in docstrings/README (course academic-integrity requirement).

## Status (Dec 7)
Verified with real keys: `pip install -r requirements.txt` (Python 3.13, LangGraph in use),
smoke test 7/7 with every call answered by its first-choice model (gpt-4o-mini, gpt-4.1 and
gemini-3.5-flash all exercised), Streamlit UI for all intents (charts, tables, metrics, empty and
over-long input), what-if numbers in the answer match the agent output.
Fixed: router crashed on the what-if case because gpt-4o-mini returns `{"PWDx": 2.0}` instead of
`{"PWDx": {"2": 2.0}}`; `_validate` now accepts that shorthand (6/7 -> 7/7). Iteration log item.
Repo: private GitHub repo hanyuezz/boston311-copilot (branch main).
Deployed app (Streamlit Community Cloud, redeploys on every push to main): https://boston311-copilot-earasnnbmxpobt6gatsmgd.streamlit.app/
Keys live in the app's Secrets settings, never in the repo. The app must be public when we
submit (graders cannot log in); Hanyue may keep it private until then. Prepaid API balances with
auto-recharge off cap the cost. Checked in a real browser on Dec 7: all 3 models available,
staffing / what-if / intake answers in 6-7 s. That browser test found squeezed bar charts that
the Streamlit test runner could not see (fixed: chart height and theme=None).
Done (Dec 7, Hanyue): user-set service target and budget cap. Optional state keys
`service_target` / `budget_m` (core/state.py): Router extracts them (LLM + validation + keyword
fallback that tells "aim for 95%" apart from "demand +60%"); Staffing uses the target, or with a
budget picks the highest target that fits (1-point steps; if even the cheapest plan is over budget
it reports the gap); Report gets labelled facts with every difference precomputed, so the LLM does
no arithmetic. Iteration log item: the first version let GPT-4.1 mix up the 90% and 95% plan costs
("95% costs $14.77M, less than $14.95M"); labelled facts + precomputed differences fixed it.
Key numbers (all 4 departments): cheapest plan $14.12M (87.2% yearly on time); 90% target $14.77M;
95% target $14.95M; a $14.6M budget buys an 86% target. A $14M budget is $0.12M short.
Also when editing Router or Report, keep these parts (see tests/staffing_settings_test.py).
Done (Dec 7, Hanyue): UI charts (charts.py): what-if before/after and crews per month by
department (dashed = current plan, solid = re-planned), crew table and trace expander kept;
.streamlit/config.toml forces the light theme (charts are designed for a light surface).
Fixed: Gemini calls had no timeout, so one hung request froze the app for minutes instead of
falling back (now 60 s like OpenAI; verified the fallback). requirements.txt pinned to the
tested versions and checked in a fresh virtual environment. Edge cases checked live: prompt
injection, gibberish, Chinese input, 100% target (planned as 99% with a note), $1 budget,
tripled demand. Router asks the LLM for the budget in whole dollars (it turned "$1" into
$1,000 when asked for millions); target/budget costs use the same rounding as the totals.
Done (Dec 7, Weihe; branch weihe/rag-intake-router): Intake = hackathon RAG (45-message test set:
type 91%, clear 97%, department 96%, retrieval recall 95%, asks-when-it-should 50% vs 70% in the
hackathon, likely because the type cards were regenerated). Router: questions beyond the data
(neighborhood, week, one request type, 2026) now give forecast/staffing + notes, not "other"
(Ruoxi's edge-case replies can rely on the notes); follow-up answers go back to Intake; guard for
"aim for 95%" read as demand x0.95. tests/eval_router.py: 79% -> 100% (28/28, two runs; tuned
on these cases, so the new test questions are the held-out check). All 4 items are in the shared
Iteration Log sheet (Drive folder ie5374final).
Done (Dec 7, Weihe): 36 held-out test questions (tests/data/test_questions.csv) and
tests/compare_models.py. Held-out first run with routing: router 94% (34/36), intake 7/7, 3.2 s
per question; keyword-only baseline 58% and 0/7. The 2 router misses were fixed: a "who handles
what" line (street lights -> Public Works) and crew questions always go to Staffing; what-if
factors of 1.0 are ignored. After the fixes 97% (no longer held-out); about 1 random miss per run
remains (gpt-4o-mini run-to-run variance). 9-question trial of all configs: GPT models sometimes
add up monthly numbers themselves, and gpt-4o-mini once called citywide numbers "Back Bay"
(Report agent: precompute totals in the facts and say "citywide" when the notes say no
neighborhood data). Full four-config comparison: run on the merged code on Thu Dec 10.
Done (Dec 8, Weihe): Router prompt updated for Ruoxi's 2023-2024 actuals. Before, gpt-4o-mini
added "no data for 2024" or "no monthly breakdown" notes to past-year questions; a no-note example
and "yearly totals / cheapest plan ARE available" fixed it (6 questions x3 runs, all clean). A
12-month list is stored as [] (whole year). tests/eval_router.py 30/30 (2 new past-year cases).
Test question Q33 ("Parks in 2024") relabelled: category forecast, no note expected, since the
data now exists. compare_models.py reads the renamed fact key requests_2025_forecast.
Rehearsal of the 4-config comparison (Dec 8, main 2b8ff97, before the fixes below): router
routing 34/36, mini 35/36, gpt-4.1 36/36, Gemini 36/36 (routing and mini share the gpt-4o-mini
router, so their gap is run-to-run variance); intake 7/7 everywhere; 0/25 answers with untraceable
or self-added numbers in every config (Report facts now carry precomputed totals); $/question
routing 0.0038, mini 0.0004, gpt-4.1 0.0055, Gemini 0.0070; longest prompt 6.4K tokens (8.4K for
Gemini). gpt-4o-mini's staffing advice was generic and once contradicted the plan ("consider more
staffing" when the plan already beats the target); gpt-4.1's advice used the plan numbers.
Router fixes from the rehearsal: no "2025 only" note when no other year is asked (Q08); street
lights are Public Works, not Transportation (Q30); a service target is kept only if the user wrote
a percent (R27 got 95% copied from the prompt in 2/5 runs). eval_router 30/30, smoke 7/7.
Keyword baseline rerun with the Q33 label: 22/36 (61%). The official run must be redone after these fixes.
Final run (Dec 8, main 9d19691, results tests/results/compare_*.csv): router routing 35/36, mini 36/36,
gpt-4.1 36/36, Gemini 36/36, keywords 22/36; intake 7/7 for every LLM config; answers with numbers the
code did not compute 0/25, 0/25, 0/25, 1/24 (Gemini added a correct 2023 total itself); s/question 2.7,
2.6, 2.3, 3.8; $/question 0.0038, 0.0004, 0.0056, 0.0074; longest prompt 6.4K (8.4K Gemini). Routing's
miss (Q11) was a wrong gpt-4o-mini note; Gemini had 2 network errors (Q12) answered by the template.
Blind advice check of the 14 staffing/what-if answers (tests/advice_check.py, judged by Claude with
names hidden; sound = specific and consistent with the plan): routing 11/14, mini 5/14, gpt-4.1 14/14,
Gemini 11/13. Takeaway used in the slides/report: every LLM setup routes 97-100% and none invents numbers;
the gap is crew advice, where routing (gpt-4.1 for reasoning) is 11/14 at a third less cost than gpt-4.1
everywhere; Gemini is the slowest and priciest for our short prompts (the next routing rule to revisit).
compare_models.py now keeps 4000 answer characters (was 600) so the advice check sees whole answers. The
mini child process once hung at 100% CPU after writing its CSV; run configs one at a time if that recurs.
Final run 2 (Dec 9, main a2f1a6f, after Ruoxi's report fixes; replaces the Dec 8 numbers above, which
stay in git history 6cec3c9): router routing 35/36, mini 35/36, gpt-4.1 36/36, Gemini 36/36, keywords 22/36;
intake 7/7; numbers the code did not compute 0/25 in every config (2023 totals now precomputed);
s/question 3.2, 2.8, 2.1, 3.8; $/question 0.0043, 0.0004, 0.0056, 0.0077; longest prompt 6.5K (8.5K Gemini).
Blind advice check (new shuffle seed 20261209): routing 13/14, mini 4/14, gpt-4.1 12/14, Gemini 12/14.
Routing and gpt-4.1-only use gpt-4.1 for these answers, so 13 vs 12 (and 11 vs 14 on Dec 8) is run-to-run
variance. Takeaway now: routing gives gpt-4.1-quality crew advice at about a quarter less cost; gpt-4o-mini
alone is ten times cheaper but sound in only 4/14. Routing's miss is again Q11 (a wrong gpt-4o-mini note).
Fixed (Dec 9, Hanyue; found by a teammate): a budget with no target searched only from the 90% default
down, so "$15M" got 90% ($14.77M) although 96% ($14.99M) fits. It now searches from 99% down (about 2 s
for all 14 targets); with a user target it still starts at that target. Budgets below $14.77M are
unchanged ($14.6M -> 86%, $14M -> $0.12M short). staffing_settings_test.py: 4 new checks.

## AI use
Starter code was drafted with Claude (Anthropic) and reviewed by the team.
