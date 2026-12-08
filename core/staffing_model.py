"""Hackathon Part B crew-planning model (simulation + MILP), reused by the Staffing Agent.
AI-assisted: drafted with Claude (Anthropic), reviewed by the team."""
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

DEPTS = ["PWDx", "BTDT", "PARK", "ISD"]
PARAMS = pd.DataFrame({
    "dept": DEPTS,
    "daily_cap": [12, 15, 6, 4],                # requests per crew per day (brief)
    "annual_cost": [130_000, 110_000, 120_000, 140_000],
    "crews_jan": [50, 18, 10, 16],              # crews in January 2025 (brief)
}).set_index("dept")
WORK_DAYS = 21
OVERDUE_COST = 20       # each request that misses its target
LATE30_COST = 100       # extra, once, if still open 30+ days after target
RELEASE_FRAC = 0.25     # release cost = 25% of annual crew cost
SEASONAL_MULT = 1.3     # Parks seasonal crew: 1.3x monthly cost, no training, no release cost
SEASON_MONTHS = range(4, 11)  # April-October


def monthly_capacity(dept):
    return PARAMS.loc[dept].daily_cap * WORK_DAYS


def simulate(demand, crews, dept, seasonal=None):
    """Monthly first-in-first-out backlog simulation for one department.
    Assumptions: no backlog at the start of 2025; a request not closed in the month it
    arrives misses its target (overdue, $20); one still open at the end of the next month
    is 30+ days past target ($100, charged once)."""
    demand = np.asarray(demand, float)
    crews = np.asarray(crews, float)
    seasonal = np.zeros(12) if seasonal is None else np.asarray(seasonal, float)
    mcap = monthly_capacity(dept)
    cohorts = []            # [arrival_month, open_requests], oldest first
    rows = []
    for t in range(12):
        cap = (crews[t] + seasonal[t]) * mcap
        cohorts.append([t, demand[t]])
        left = cap
        for c in cohorts:                          # serve oldest first
            take = min(c[1], left); c[1] -= take; left -= take
        served = cap - left
        cohorts = [c for c in cohorts if c[1] > 1e-9]
        overdue = sum(c[1] for c in cohorts if c[0] == t)        # this month's arrivals left open
        late30 = sum(c[1] for c in cohorts if c[0] == t - 1)     # last month's arrivals still open
        backlog = sum(c[1] for c in cohorts)
        rows.append(dict(month=t + 1, demand=demand[t], crews=crews[t], seasonal=seasonal[t],
                         capacity=cap, served=served, backlog=backlog, overdue=overdue,
                         late30=late30, on_time_rate=1 - overdue / demand[t],
                         utilization=served / cap if cap else 0.0))
    return pd.DataFrame(rows)


def plan_cost(sim, dept, hires, releases):
    """hires[t]: crews that start working in month t (paid one training month before).
    releases[t]: crews gone from month t (notice given in month t-1, release fee 25%)."""
    p = PARAMS.loc[dept]
    m = p.annual_cost / 12
    out = dict(
        crew_cost=(sim.crews.sum() + np.sum(hires)) * m,
        seasonal_cost=sim.seasonal.sum() * m * SEASONAL_MULT,
        release_cost=np.sum(releases) * p.annual_cost * RELEASE_FRAC,
        overdue_cost=sim.overdue.sum() * OVERDUE_COST + sim.late30.sum() * LATE30_COST,
    )
    out["total"] = sum(out.values())
    return out


def optimize(demand, dept, min_on_time=None, allow_seasonal=None, allow_release=True, n_max=None):
    """Mixed-integer program for one department's 2025 plan.
    Decision per month t: n (active full-time crews), h (crews starting), r (crews released),
    s (Parks seasonal crews, Apr-Oct). Helper: served, B (open backlog), O (backlog older than
    one month). Objective = crew + training + release + seasonal + overdue costs.
    In the optimiser the $100 late charge is applied to every month a request stays 30+ days late
    (a slightly conservative stand-in that keeps the model linear); reported costs come from
    simulate(), which charges it once as the brief says. Plans with a service target keep that
    backlog near zero, so the two agree.
    min_on_time: optional monthly service target (share of each month's requests closed that month),
    applied Feb-Dec because January's crews are already fixed."""
    p = PARAMS.loc[dept]
    m = p.annual_cost / 12
    mcap = monthly_capacity(dept)
    demand = np.asarray(demand, float)
    T = 12
    if allow_seasonal is None:
        allow_seasonal = dept == "PARK"
    n_max = n_max or int(p.crews_jan * 2 + 10)
    names = ["n", "h", "r", "s", "srv", "B", "O"]
    idx = {k: np.arange(T) + i * T for i, k in enumerate(names)}
    N = len(names) * T

    c = np.zeros(N)
    c[idx["n"]] = m
    c[idx["h"]] = m                               # paid training month
    c[idx["r"]] = p.annual_cost * RELEASE_FRAC
    c[idx["s"]] = m * SEASONAL_MULT
    c[idx["B"]] = OVERDUE_COST                    # newly late (B - O) at $20 ...
    c[idx["O"]] = LATE30_COST - OVERDUE_COST      # ... and old backlog O at $100
    c[idx["srv"]] = -1e-3                         # tie-break: serve whenever capacity allows

    A, lo, hi = [], [], []
    for t in range(T):
        a = np.zeros(N); a[idx["n"][t]] = 1; a[idx["h"][t]] = -1; a[idx["r"][t]] = 1
        if t == 0:
            A.append(a); lo.append(p.crews_jan); hi.append(p.crews_jan)
        else:
            a[idx["n"][t - 1]] = -1; A.append(a); lo.append(0); hi.append(0)
        a = np.zeros(N); a[idx["B"][t]] = 1; a[idx["srv"][t]] = 1
        if t > 0: a[idx["B"][t - 1]] = -1
        A.append(a); lo.append(demand[t]); hi.append(demand[t])
        a = np.zeros(N); a[idx["srv"][t]] = 1; a[idx["n"][t]] = -mcap; a[idx["s"][t]] = -mcap
        A.append(a); lo.append(-np.inf); hi.append(0)
        if t > 0:
            a = np.zeros(N); a[idx["O"][t]] = 1; a[idx["B"][t - 1]] = -1
            a[idx["n"][t]] = mcap; a[idx["s"][t]] = mcap
            A.append(a); lo.append(0); hi.append(np.inf)
        if min_on_time is not None and t > 0:
            a = np.zeros(N); a[idx["B"][t]] = 1
            A.append(a); lo.append(-np.inf); hi.append((1 - min_on_time) * demand[t])

    lb, ub = np.zeros(N), np.full(N, np.inf)
    ub[idx["n"]] = n_max
    ub[idx["h"][0]] = 0; ub[idx["r"][0]] = 0      # January is fixed: decisions start in January
    if not allow_release:
        ub[idx["r"]] = 0
    for t in range(T):
        if not (allow_seasonal and (t + 1) in SEASON_MONTHS):
            ub[idx["s"][t]] = 0
    integ = np.zeros(N); integ[np.r_[idx["n"], idx["h"], idx["r"], idx["s"]]] = 1

    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=integ,
               bounds=Bounds(lb, ub), options={"time_limit": 60})
    if not res.success:
        raise ValueError(f"{dept}: {res.message}")
    get = lambda k: np.round(res.x[idx[k]]).astype(int)
    return dict(crews=get("n"), hires=get("h"), releases=get("r"), seasonal=get("s"))


def evaluate(demand, dept, plan):
    sim = simulate(demand, plan["crews"], dept, plan["seasonal"])
    return sim, plan_cost(sim, dept, plan["hires"], plan["releases"])


def status_quo(dept):
    z = np.zeros(12, int)
    return dict(crews=np.full(12, PARAMS.loc[dept].crews_jan), hires=z, releases=z, seasonal=z)
