"""Streamlit interface: chat on the left, live charts and tables on the right.

Owner: Hanyue.   Run:  streamlit run app.py
API keys: set them as environment variables, or in .streamlit/secrets.toml locally /
the app's Secrets settings on Streamlit Community Cloud (see secrets.toml.example).
"""
import os

import pandas as pd
import streamlit as st

# Copy keys from Streamlit secrets into the environment before importing the agents.
try:
    for key in ["OPENAI_API_KEY", "GEMINI_API_KEY"]:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = st.secrets[key]
except Exception:  # no secrets file: environment variables are used instead
    pass

import charts  # noqa: E402
from core.llm import MODEL_LABEL, available  # noqa: E402
from core.state import DEPARTMENTS  # noqa: E402
from graph import run  # noqa: E402

MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
EXAMPLES = [
    "How many crews does Transportation need in 2025?",
    "What if a snowstorm doubles Public Works requests in February?",
    "How many requests will Parks get each month?",
    "There's a big pothole on Centre St near Jackson Square.",
]

st.set_page_config(page_title="Boston 311 Operations Copilot", layout="wide")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("last", None)

# ---- sidebar ------------------------------------------------------------------------
with st.sidebar:
    st.header("Boston 311 Copilot")
    st.caption("Multi-agent assistant for 2025 crew planning. Team 8, IE 5374.")
    st.subheader("Models")
    for provider, ok in available().items():
        st.write(("🟢 " if ok else "⚪ ") + MODEL_LABEL[provider] + ("" if ok else " (no key)"))
    st.subheader("Try asking")
    for q in EXAMPLES:
        if st.button(q):
            st.session_state["pending"] = q
    if st.button("Clear chat", type="secondary"):
        st.session_state["messages"], st.session_state["last"] = [], None
        st.rerun()

chat_col, result_col = st.columns([1, 1], gap="large")

# ---- handle a new question ------------------------------------------------------------
question = st.chat_input("Ask about demand, crews, a what-if scenario, or report a problem")
question = question or st.session_state.pop("pending", None)
if question is not None:
    question = question.strip()
    if not question:
        st.toast("Please type a question.")
    elif len(question) > 1000:
        st.toast("That message is too long. Please keep it under 1,000 characters.")
    else:
        history = st.session_state["messages"][-6:]
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.spinner("Agents are working..."):
            result = run(question, history)
        st.session_state["messages"].append({"role": "assistant", "content": result.get("answer", "")})
        st.session_state["last"] = result

# ---- chat column ----------------------------------------------------------------------
with chat_col:
    st.subheader("Chat")
    if not st.session_state["messages"]:
        st.info("Ask a question, or pick an example on the left.")
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# ---- results column -------------------------------------------------------------------
with result_col:
    st.subheader("Results")
    last = st.session_state["last"]
    if not last:
        st.caption("Charts and tables for the latest answer appear here.")
    else:
        st.caption(f"Route: **{last.get('intent', '-')}** · departments: "
                   f"{', '.join(last.get('departments') or []) or 'all'} · months: "
                   f"{', '.join(MONTH[m - 1] for m in last.get('months') or []) or 'all'}"
                   + (f" · target: {round(last['service_target'] * 100)}%"
                      if last.get("service_target") else "")
                   + (f" · budget: ${last['budget_m']}M" if last.get("budget_m") else ""))

        if last.get("forecast"):
            df = pd.DataFrame(last["forecast"])
            df["Month"] = df["month"].map(lambda m: f"{m:02d} {MONTH[m - 1]}")
            df["Department"] = df["department"].map(DEPARTMENTS)
            if (df["scenario_requests"] != df["requests"]).any():
                st.markdown("**2025 demand forecast (requests per month)**")
                both = df.groupby("Month")[["requests", "scenario_requests"]].sum()
                both.columns = ["Forecast", "Scenario"]
                st.line_chart(both)
            else:
                st.markdown("**Requests per month: 2025 forecast vs 2024 actual**")
                demand_chart = charts.forecast_vs_2024(last["forecast"])
                if demand_chart is not None:
                    st.altair_chart(demand_chart, width="stretch", theme=None)

        staffing = last.get("staffing")
        if staffing:
            rows, kpis = [], []
            for dept, entry in staffing["departments"].items():
                for key, label in [("base", "Recommended"), ("scenario_old_plan", "Scenario, old plan"),
                                   ("scenario_new_plan", "Scenario, new plan")]:
                    if key in entry:
                        p = entry[key]
                        crews = [f"{c}+{s}S" if s else str(c) for c, s in zip(p["crews"], p["seasonal"])]
                        rows.append({"Department": DEPARTMENTS[dept], "Plan": label, **dict(zip(MONTH, crews)),
                                     "Cost ($M)": p["cost_m"], "On time": f"{p['on_time']:.1%}"})
            t = staffing["totals"]
            cols = st.columns(3)
            cols[0].metric("Recommended cost", f"${t.get('base_cost_m', 0):.2f}M")
            cols[1].metric("On time", f"{t.get('base_on_time', 0):.1%}")
            if "scenario_new_plan_cost_m" in t:
                cols[2].metric("Scenario, re-planned", f"${t['scenario_new_plan_cost_m']:.2f}M",
                               f"{t['scenario_new_plan_on_time']:.1%} on time", delta_color="off")
            is_whatif = "scenario_new_plan_cost_m" in t
            pair = charts.whatif_comparison(t) if is_whatif else None
            if pair:
                st.markdown("**What-if: before and after**")
                for chart in pair:
                    st.altair_chart(chart, width="stretch", theme=None)  # keep charts.py styling
            crew_chart = charts.crew_plan(staffing, is_whatif)
            if crew_chart is not None:
                st.markdown("**Crews per month by department**"
                            + (" (dashed = current plan, solid = re-planned)" if is_whatif else ""))
                st.altair_chart(crew_chart, width="stretch", theme=None)
            st.markdown("**Crew plan table** (S = Parks seasonal crews)")
            st.dataframe(pd.DataFrame(rows), hide_index=True)

        if last.get("intake"):
            st.markdown("**Ticket**")
            st.json(last["intake"])

        with st.expander("Agent and model trace"):
            trace = last.get("trace") or []
            if trace:
                st.dataframe(pd.DataFrame(trace), hide_index=True)
            else:
                st.caption("No LLM calls (rule-based fallback or no keys configured).")
