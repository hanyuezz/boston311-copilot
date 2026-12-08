# CLAUDE.md: project context for Claude Code

## Project
Boston 311 Operations Copilot, the final project for IE 5374 Applied Generative AI (Northeastern),
Team 8: Ruoxi Chen, Weihe Pan, Hanyue Zhu.
A multi-agent assistant: users ask open-ended questions about 2025 demand forecasts, crew plans and
what-if scenarios, or report a 311 problem as a resident.
**Deadline: Sat Dec 12, 2026, 11:59 PM ET (team plans to submit Saturday afternoon PT).**
Built on the team's Module 7 hackathon work (data/forecast, MILP staffing model, RAG intake).

## Grading rubric (what matters)
- Multi-agent architecture is functional and clearly structured (agents, roles, communication)
- 2+ LLMs with explicit routing / model-selection rationale, plus a comparison showing routing helps
- Modular, readable code; end-to-end pipeline runs reliably; no broken dependencies
- Handles edge cases, invalid input and failures gracefully; no hallucinated numbers
- Clean interactive UI (Streamlit); grounded, well-formatted answers
- Evidence of iteration (log what changed and the before/after effect)
- Deliverables: Colab notebook (+ public view link), 3-5 page report PDF, deployed demo URL,
  8-12 slides incl. a Contributions slide, recorded demo (<=10 min), all in one zip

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
| core/llm.py | Weihe | `ask()` routing + fallback + trace; `embed()`; reads .streamlit/secrets.toml |
| core/retrieval.py | Weihe | numpy cosine top-k over pre-embedded request-type cards |
| core/staffing_model.py | Hanyue | Hackathon MILP (scipy.optimize.milp) + FIFO backlog simulation |
| agents/router_agent.py | Weihe | LLM JSON extraction + validation + keyword fallback |
| agents/intake_agent.py | Weihe | Starter classifier; TODO replace with hackathon RAG |
| agents/forecast_agent.py | Ruoxi | 2025 forecast from data/forecast_2025.csv, applies what-if multipliers |
| agents/staffing_agent.py | Hanyue | 90% service-target plan; what-if: old plan under new demand + re-optimized plan |
| agents/report_agent.py | Ruoxi | Grounded answer from a FACTS json only; template fallback |
| graph.py | Hanyue | LangGraph StateGraph; `run(question, history)`; plain-Python fallback if langgraph missing |
| app.py | Hanyue | Streamlit UI: chat left, charts/tables/trace right |
| tests/smoke_test.py | all | 7 questions; exits 1 on failure; with keys also fails on any model failure or fallback |

## Models and routing (core/llm.py)
| Task | First choice | Fallback | Reason |
|---|---|---|---|
| classify | gpt-4o-mini | gemini, gpt-4.1 | cheap, fast, reliable JSON |
| reason | gpt-4.1 | gpt-4o-mini, gemini | stronger trade-off reasoning (staffing, what-if) |
| summarize | gemini-3.5-flash | gpt-4.1, gpt-4o-mini | long context, fast table-to-text |
Embeddings: text-embedding-3-small. `FORCE_MODEL=mini|large|gemini` sends every task to one model
(for the routing-vs-single-model comparison). Every call is logged in `state["trace"]`.

Known API facts (verified Dec 2026, re-check docs before changing models):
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
- Never commit `.streamlit/secrets.toml` or print API keys. Note: GitHub web drag-and-drop upload
  ignores .gitignore, so check that secrets.toml is not uploaded.
- Run `python tests/smoke_test.py` before every push; with keys it must show 7/7 passed.
- Mark AI-generated code in docstrings/README (course academic-integrity requirement).

## Status (Dec 7)
Verified offline: whole pipeline, keyword fallback, routing/fallback logic with mocked models,
input validation, retrieval with mocked embeddings, staffing + what-if numbers.
NOT yet verified: real OpenAI/Gemini calls, Streamlit UI rendering, LangGraph install.
First thing to do: `pip install -r requirements.txt`, run the smoke test with keys, then
`streamlit run app.py`, and fix whatever breaks.

## Hanyue's remaining tasks (owner of this checkout)
1. Run end to end with real keys and fix any errors (smoke test 7/7 with keys, UI works).
2. Staffing agent enhancements: let users set their own service target ("what if we aim for 95%?")
   and a budget cap ("we only have $14M"). Router must extract them into new optional state keys
   (e.g. `service_target`, `budget_m`); staffing_agent uses them; Report explains trade-offs.
   Budget cap idea: search the highest service target whose total cost fits the budget.
3. UI: what-if before/after chart (old plan vs re-optimized: on-time and cost), crew-plan chart by
   month and department; keep the trace expander.
4. Deploy to Streamlit Community Cloud (keys go in the app's Secrets settings, not in the repo).
5. Thursday Dec 10: merge teammates' changes, run the smoke test, fix conflicts.
Other owners: Weihe = RAG intake, router follow-ups, test-question set, model comparison;
Ruoxi = forecast with 2023-2024 actuals, report agent edge cases, Colab notebook, video editing.

## AI use
Starter code was drafted with Claude (Anthropic) and reviewed by the team.
