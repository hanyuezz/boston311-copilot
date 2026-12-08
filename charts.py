"""Altair charts for the Streamlit app (staffing results).

Owner: Hanyue. AI-assisted: drafted with Claude (Anthropic), reviewed by the team.
- whatif_comparison(): what-if before/after - normal demand vs. the scenario with the current
  plan vs. the scenario re-planned; on-time rate and cost as two separate charts (two measures
  with different scales never share an axis).
- crew_plan(): crews per month by department (Parks seasonal crews included); in a what-if,
  the current plan (dashed) next to the re-planned one (solid).
Every number comes from state["staffing"]; nothing is computed or estimated here.
Colors: the validated default categorical palette (dataviz skill), one fixed color per
department so a department keeps its color whatever is filtered.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

from core.state import DEPARTMENTS

MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DEPT_COLOR = {"Public Works": "#257de0", "Transportation": "#f47230",
              "Parks and Recreation": "#00b894", "Inspectional Services": "#f2a600"}
SHORT = {"PWDx": "Public Works", "BTDT": "Transportation", "PARK": "Parks", "ISD": "Inspectional"}
BAR = "#257de0"
INK, INK_2, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PLAN_LABEL = {"base": "Normal demand", "scenario_old_plan": "Scenario, keep plan",
              "scenario_new_plan": "Scenario, re-planned"}


def _style(chart: alt.Chart) -> alt.Chart:
    return (chart.configure_view(stroke=None)
            .configure_axis(labelColor=INK_2, titleColor=INK_2, gridColor=GRID,
                            domainColor=BASELINE, tickColor=BASELINE, labelFontSize=12,
                            titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=INK_2, titleColor=INK_2, labelFontSize=12,
                              titleFontSize=12, titleFontWeight="normal", orient="bottom")
            .configure_title(color=INK, fontSize=13, anchor="start", fontWeight="bold"))


def whatif_comparison(totals: dict) -> tuple[alt.Chart, alt.Chart] | None:
    """Two small horizontal bar charts (stacked in the app): yearly on-time rate and total cost."""
    rows = [{"Plan": label, "on_time": totals[f"{k}_on_time"], "cost": totals[f"{k}_cost_m"]}
            for k, label in PLAN_LABEL.items() if f"{k}_cost_m" in totals]
    if len(rows) < 3:
        return None
    df = pd.DataFrame(rows)
    df["on_time_label"] = df["on_time"].map(lambda v: f"{v:.1%}")
    df["cost_label"] = df["cost"].map(lambda v: f"${v:.2f}M")
    order = list(PLAN_LABEL.values())

    def bars(field, label_field, title, domain_max, axis, inside):
        # In Streamlit (width="stretch") the height is the WHOLE chart incl. title and axis,
        # so 110 px squeezed the three bars into one row; 190 px leaves ~40 px per bar.
        base = alt.Chart(df, title=title, height=190).encode(
            y=alt.Y("Plan:N", sort=order, title=None, axis=alt.Axis(labelLimit=160)))
        bar = base.mark_bar(color=BAR, size=18, cornerRadiusEnd=4).encode(
            x=alt.X(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, domain_max]), axis=axis),
            tooltip=[alt.Tooltip("Plan:N"), alt.Tooltip(f"{label_field}:N", title=title)])
        # values inside the bar end (white) when the axis stops at the maximum, else just outside
        text = base.mark_text(align="right" if inside else "left", dx=-6 if inside else 4,
                              color="#ffffff" if inside else INK, fontSize=12).encode(
            x=f"{field}:Q", text=f"{label_field}:N")
        return bar + text

    on_time = bars("on_time", "on_time_label", "On time (whole year)", 1.0,
                   alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1.0]), inside=True)
    cost = bars("cost", "cost_label", "Total cost", float(df["cost"].max()) * 1.3,
                alt.Axis(tickCount=4, labelExpr="'$' + datum.value + 'M'"), inside=False)
    return _style(on_time), _style(cost)


def forecast_vs_2024(forecast: list[dict]) -> alt.Chart | None:
    """Requests per month by department: 2025 forecast (solid) next to the 2024 actual (dashed),
    the same solid/dashed convention as crew_plan(). Several months: lines; one month: bars.
    Values come straight from state["forecast"] (requests, actual_2024); a missing actual is
    simply not drawn."""
    rows = []
    for r in forecast:
        base = {"Department": DEPARTMENTS[r["department"]], "Short": SHORT[r["department"]],
                "Month": MONTH[r["month"] - 1]}
        rows.append({**base, "Series": "2025 forecast", "Requests": r["requests"]})
        if r.get("actual_2024") is not None:
            rows.append({**base, "Series": "2024 actual", "Requests": r["actual_2024"]})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    depts = [DEPARTMENTS[d] for d in DEPARTMENTS if DEPARTMENTS[d] in set(df["Department"])]
    series = [s for s in ["2024 actual", "2025 forecast"] if s in set(df["Series"])]
    color = alt.Color("Department:N", title=None, sort=depts,
                      scale=alt.Scale(domain=depts, range=[DEPT_COLOR[d] for d in depts]),
                      legend=alt.Legend(columns=2) if len(depts) > 1 else None)
    y = alt.Y("Requests:Q", title="Requests", scale=alt.Scale(zero=True),
              axis=alt.Axis(tickCount=5, format=",d"))
    tooltip = [alt.Tooltip("Department:N"), alt.Tooltip("Series:N", title="Series"),
               alt.Tooltip("Month:O"), alt.Tooltip("Requests:Q", format=",d")]

    if df["Month"].nunique() == 1:  # one month: bars per department, 2024 (light) next to 2025
        chart = alt.Chart(df).mark_bar(
            size=16, cornerRadiusEnd=3).encode(
            y=alt.Y("Short:N", title=None, sort=[SHORT[d] for d in DEPARTMENTS]),
            yOffset=alt.YOffset("Series:N", sort=series),
            x=alt.X("Requests:Q", title=f"Requests in {df['Month'].iloc[0]}",
                    scale=alt.Scale(zero=True), axis=alt.Axis(tickCount=4, format=",d")),
            color=color,
            opacity=alt.Opacity("Series:N", sort=series, title=None,
                                scale=alt.Scale(domain=series, range=[0.4, 1.0][-len(series):]),
                                legend=alt.Legend(symbolFillColor=INK_2, symbolStrokeColor=INK_2)),
            tooltip=tooltip,
        ).properties(height=70 + 45 * len(depts))
        return _style(chart)

    x = alt.X("Month:O", sort=MONTH, title=None, axis=alt.Axis(labelAngle=0, grid=False))
    dash = alt.StrokeDash("Series:N", title=None, sort=series,
                          scale=alt.Scale(domain=series, range=[[5, 4], [1, 0]][-len(series):]),
                          legend=alt.Legend())
    base = alt.Chart(df).encode(x=x, y=y, color=color)
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["Month"], empty=False,
                                  clear="pointerout")
    lines = base.mark_line(strokeWidth=2).encode(strokeDash=dash, detail="Series:N")
    hover_targets = base.mark_point(size=400, opacity=0).encode(tooltip=tooltip).add_params(nearest)
    points = base.mark_point(size=64, filled=True, stroke="white", strokeWidth=2).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)), detail="Series:N")
    rule = alt.Chart(df).mark_rule(color=BASELINE, strokeWidth=1).encode(x=x).transform_filter(nearest)
    last_month = MONTH[max(r["month"] for r in forecast) - 1]
    end = df[(df["Month"] == last_month) & (df["Series"] == "2025 forecast")]
    labels = alt.Chart(end).mark_text(align="left", dx=6, fontSize=12, color=INK_2).encode(
        x=x, y=y, text="Short:N")
    layers = [rule, lines, hover_targets, points]
    if len(depts) == 1:  # several departments: the legend names them (end labels would collide)
        layers.append(labels)
    chart = alt.layer(*layers).properties(
        height=280, padding={"left": 5, "top": 10, "bottom": 5, "right": 55})
    return _style(chart)


def crew_plan(staffing: dict, whatif: bool) -> alt.Chart | None:
    """Crews per month and department, with a hover crosshair and tooltip."""
    rows = []
    plans = [("base", "Current plan" if whatif else "Recommended plan")]
    if whatif:
        plans.append(("scenario_new_plan", "Re-planned"))
    for dept, entry in (staffing.get("departments") or {}).items():
        for key, label in plans:
            if key not in entry:
                continue
            p = entry[key]
            for m, (c, s) in enumerate(zip(p["crews"], p["seasonal"])):
                rows.append({"Department": DEPARTMENTS[dept], "Short": SHORT[dept], "Plan": label,
                             "Month": MONTH[m], "Crews": c + s, "Seasonal": s})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    depts = [DEPARTMENTS[d] for d in DEPARTMENTS if DEPARTMENTS[d] in set(df["Department"])]
    color = alt.Color("Department:N", title=None, sort=depts,
                      scale=alt.Scale(domain=depts, range=[DEPT_COLOR[d] for d in depts]),
                      legend=alt.Legend(columns=2) if len(depts) > 1 else None)  # one line: its end label is enough
    x = alt.X("Month:O", sort=MONTH, title=None, axis=alt.Axis(labelAngle=0, grid=False))
    y = alt.Y("Crews:Q", title="Crews (incl. Parks seasonal)", scale=alt.Scale(zero=True),
              axis=alt.Axis(tickCount=5))
    dash = alt.StrokeDash("Plan:N", title=None, sort=[p[1] for p in plans],
                          scale=alt.Scale(domain=[p[1] for p in plans],
                                          range=[[5, 4], [1, 0]] if whatif else [[1, 0]]),
                          legend=alt.Legend() if whatif else None)
    base = alt.Chart(df).encode(x=x, y=y, color=color)
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["Month"], empty=False,
                                  clear="pointerout")
    lines = base.mark_line(strokeWidth=2).encode(
        strokeDash=dash, detail="Plan:N")
    hover_targets = base.mark_point(size=400, opacity=0).encode(
        tooltip=[alt.Tooltip("Department:N"), alt.Tooltip("Plan:N"), alt.Tooltip("Month:O"),
                 alt.Tooltip("Crews:Q"), alt.Tooltip("Seasonal:Q", title="of which seasonal")]
    ).add_params(nearest)
    points = base.mark_point(size=64, filled=True, stroke="white", strokeWidth=2).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)), detail="Plan:N")
    rule = alt.Chart(df).mark_rule(color=BASELINE, strokeWidth=1).encode(x=x).transform_filter(nearest)
    end = df[(df["Month"] == "Dec") & (df["Plan"] == plans[-1][1])]
    labels = alt.Chart(end).mark_text(align="left", dx=6, fontSize=12, color=INK_2).encode(
        x=x, y=y, text="Short:N")
    chart = alt.layer(rule, lines, hover_targets, points, labels).properties(
        height=280, padding={"left": 5, "top": 10, "bottom": 5, "right": 55})  # room for end labels
    return _style(chart)
