# Boston 311 Operations Copilot

IE 5374 Applied Generative AI · Final Project · Team 8 (Ruoxi Chen, Weihe Pan, Hanyue Zhu)

A multi-agent assistant for Boston 311 managers and residents. Users ask open-ended questions
(demand forecasts, crew plans, what-if scenarios, or reporting a problem). A Router Agent sends
each question to the right agents, and three LLMs (GPT-4o-mini, GPT-4.1, Gemini 3.5 Flash) are routed by task.

## Quick start

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your API keys
streamlit run app.py
```

Check the pipeline without any API key (keyword routing + template answers):

```bash
python tests/smoke_test.py
```

## Architecture

```
question -> Router --intake----------> Intake ---------------------> Report -> answer
                   --forecast--------> Forecast -------------------> Report
                   --staffing/whatif-> Forecast -> Staffing -------> Report
                   --other-----------------------------------------> Report
```

| Agent | File | Owner | Role | LLM task |
|---|---|---|---|---|
| Router | `agents/router_agent.py` | Weihe | Intent, departments, months, what-if multipliers | classify |
| Intake | `agents/intake_agent.py` | Weihe | Resident message -> request type, department, queue | classify |
| Forecast | `agents/forecast_agent.py` | Ruoxi | 2025 monthly demand (+ scenario demand) | none (data) |
| Staffing | `agents/staffing_agent.py` | Hanyue | MILP crew plan, what-if re-planning | none (optimization) |
| Report | `agents/report_agent.py` | Ruoxi | Grounded answer from computed facts only | reason / summarize |

Shared code: `core/state.py` (state keys), `core/llm.py` (all LLM and embedding calls),
`core/retrieval.py` (numpy vector search for RAG), `core/staffing_model.py`
(hackathon MILP), `graph.py` (LangGraph workflow), `app.py` (Streamlit UI).

## Model routing (`core/llm.py`)

| Task | 1st choice | Fallback order | Why |
|---|---|---|---|
| classify | GPT-4o-mini | Gemini, GPT-4.1 | Fast, cheap, reliable JSON |
| reason | GPT-4.1 | GPT-4o-mini, Gemini | Stronger multi-step reasoning for staffing and what-if |
| summarize | Gemini 3.5 Flash | GPT-4.1, GPT-4o-mini | Long context, fast table-to-text summaries |

GPT-4o-mini and GPT-4.1 work until OpenAI shuts them down on Jan 14, 2027; `gemini-2.5-flash`
was already shut down (Oct 16, 2026), so we use `gemini-3.5-flash`. Model names can be changed
with environment variables (`MINI_MODEL`, `LARGE_MODEL`, `GEMINI_MODEL`).

If a model has no key, times out, errors, or returns invalid JSON, the next model is tried.
Every attempt is logged in `state["trace"]` (agent, task, model, ok, seconds, error) and shown in
the app under "Agent and model trace".

**Model comparison for the report:** set `FORCE_MODEL=mini` (or `large`, `gemini`) to send every
task to one model, run the shared test questions, and compare with normal routing.

## How to work on your part

1. Only edit the files you own (table above). Keep the function name and the state keys it returns.
2. An agent is `def xxx_agent(state) -> dict` and returns **only the keys it changes**.
3. Call LLMs only through `core.llm.ask(task, system, user, agent=..., trace=trace)`.
4. Wrap LLM calls in `try/except AllModelsFailed` and return a sensible fallback.
5. Run `python tests/smoke_test.py` before you push. With keys set, it fails if any model call
   fails or a step falls back to a backup model, so check the printed trace.
6. Log every change that improves results (what changed, before/after) in the shared sheet:
   this is our "iteration" evidence for the report and slides.

### TODO by owner

- **Weihe:** replace the starter Intake classifier with the hackathon RAG (type cards embedded
  once with `core.retrieval.build_index`, top-5 with `search`, enum structured output); improve the Router prompt and use chat history
  for follow-ups; build the test-question set and run the routing vs. single-model comparison.
- **Ruoxi:** add 2023–2024 actuals to the Forecast Agent; tune Report prompts and templates;
  edge-case replies (off-topic, no district/weekly data, other years); Colab notebook; report PDF lead.
- **Hanyue:** Staffing Agent (done: plan + what-if), LangGraph workflow, Streamlit UI and
  deployment to Streamlit Community Cloud; slides and demo video lead.

## Data

`data/forecast_2025.csv` and `data/monthly_demand.csv` come from the Module 7 hackathon (Analyze
Boston 311 data, 2023–2024). Forecasts are monthly and citywide by department: there is no
district, weekly or daily data.

## AI use

The starter code was drafted with Claude (Anthropic) and reviewed by the team.
