"""Clairvoyant LP for one simulated day (upper bound on any non-anticipative policy).

Model (battery-side kWh, which EV2Gym both meters and bills; so the site is lossless):

  max  sum_t -p_t sum_i x_it  -  lam sum_i s_i
  s.t. e_i,t+1 = e_it + x_it                        (implicit via cumulative sums)
       -d_i <= x_it <= c_i                           (rate limits at full command)
       x_it <= alpha_k + beta_k e_it   for all k     (taper: tangents of the concave max-charge curve)
       e_min_i <= e_it <= E_i
       e_i,after last step + s_i >= desired_i,  s_i >= 0
       lower_t <= sum_i x_it / DT <= upper_t         (site limit; duals = congestion prices)

Every constraint is implied by the simulator's physics (tangents lie above the
concave taper curve), so the LP relaxes the true problem: its value bounds any
policy from above.

EV2Gym rounds the battery energy *up* to 0.01 kWh after every non-idle step. Near
full charge the taper only approaches 100% asymptotically, so without modelling
this the LP cannot reach a full-battery request that the simulator does reach,
and the "bound" falls below real policies. Each EV-step therefore gets a free
energy variable eps in [0, CEIL] that enters the state but not the bill or the
site limit; this relaxes the rounding and keeps the LP a valid upper bound.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .energy_model import step_energy

DT_H = 0.25
CEIL = 0.01  # kWh, EV2Gym's per-step ceil


@dataclass
class EVParams:
    port: int
    a: int            # first step the EV can act
    d: int            # last step the EV can act
    e0: float
    E: float
    e_min: float
    desired: float
    c: float          # max charge kWh/step (below the taper)
    dis: float        # max discharge kWh/step (positive number)
    taper: list       # [(alpha, beta)]: x <= alpha + beta * e


def taper_tangents(ev, cs, n: int = 14) -> tuple[float, list]:
    """Max charge rate and tangent lines of the max-charge curve g(e) in its taper region."""
    ev = copy.deepcopy(ev)
    E = ev.battery_capacity
    es = np.linspace(max(ev.min_battery_capacity, 0.0), E, 600)
    g = np.empty_like(es)
    for k, e in enumerate(es):
        ev.current_capacity = e
        g[k] = step_energy(ev, 1.0, cs)
    rate = g.max()
    taper = np.where(g < rate - 1e-9)[0]
    lines = []
    if len(taper):
        idx = np.unique(np.linspace(max(taper[0] - 1, 1), len(es) - 2, n).astype(int))
        for k in idx:
            slope = (g[k + 1] - g[k - 1]) / (es[k + 1] - es[k - 1])
            lines.append((g[k] - slope * es[k], slope))
        lines.append((E, -1.0))  # cannot exceed full: x <= E - e
    return float(rate), lines


def ev_params_for_day(site) -> list[EVParams]:
    """All EVs of the current day (clairvoyant: includes future arrivals)."""
    out = []
    T = site.cfg.n_steps
    for ev in site.env.EVs_profiles:
        ev = copy.deepcopy(ev)
        ev.reset()
        cs = site.cs[ev.location]
        rate, lines = taper_tangents(ev, cs)
        ev.current_capacity = ev.battery_capacity
        dis = -step_energy(ev, -1.0, cs)
        out.append(EVParams(port=ev.location, a=ev.time_of_arrival, d=min(ev.time_of_departure, T - 1),
                            e0=ev.battery_capacity_at_arrival, E=ev.battery_capacity,
                            e_min=ev.min_battery_capacity, desired=ev.desired_capacity,
                            c=rate, dis=dis, taper=lines))
    return out


def solve_day(evs: list[EVParams], prices: np.ndarray, upper: np.ndarray, lower: np.ndarray,
              lam: float, taper: bool = True, v2g: bool = True, ceil: bool = True,
              tol: float = 0.0) -> dict:
    """Solve the day LP. Returns value (EUR), per-EV planned energies and site duals."""
    T = len(prices)
    var = []  # (ev index, t) for x; then one s per EV
    for i, ev in enumerate(evs):
        for t in range(ev.a, ev.d + 1):
            var.append((i, t))
    nx = len(var)
    n = 2 * nx + len(evs)  # x, eps, s
    col = {v: j for j, v in enumerate(var)}
    ecol = {v: nx + j for j, v in enumerate(var)}
    cost = np.zeros(n)
    lb, ub = np.zeros(n), np.zeros(n)
    for j, (i, t) in enumerate(var):
        cost[j] = prices[t]
        lb[j] = -evs[i].dis if v2g else 0.0
        ub[j] = evs[i].c
    ub[nx:2 * nx] = CEIL if ceil else 0.0
    cost[2 * nx:] = lam
    ub[2 * nx:] = np.inf

    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(entries, b):
        nonlocal r
        for j, v in entries:
            rows.append(r); cols.append(j); vals.append(v)
        rhs.append(b); r += 1

    for i, ev in enumerate(evs):
        steps = list(range(ev.a, ev.d + 1))
        for m, t in enumerate(steps):
            prefix = [(col[(i, tau)], 1.0) for tau in steps[: m + 1]] + \
                     [(ecol[(i, tau)], 1.0) for tau in steps[: m + 1]]
            add(prefix, ev.E - ev.e0)                                   # e after step <= E
            add([(j, -v) for j, v in prefix], ev.e0 - ev.e_min)         # e after step >= e_min
            if taper:
                before = [(col[(i, tau)], 1.0) for tau in steps[:m]] + \
                         [(ecol[(i, tau)], 1.0) for tau in steps[:m]]
                for alpha, beta in ev.taper:                            # x_t - beta*sum_{<t} x <= alpha + beta*e0
                    add([(col[(i, t)], 1.0)] + [(j, -beta * v) for j, v in before], alpha + beta * ev.e0)
        add([(col[(i, t)], -1.0) for t in steps] + [(ecol[(i, t)], -1.0) for t in steps]
            + [(2 * nx + i, -1.0)], ev.e0 - ev.desired + tol)  # e_dep + s >= desired - tol
    site_rows = {}
    for t in range(T):
        ent = [(col[(i, t)], 1.0) for i, ev in enumerate(evs) if ev.a <= t <= ev.d]
        if ent:
            site_rows[t] = (r, r + 1)
            add(ent, upper[t] * DT_H)
            add([(j, -v) for j, v in ent], -lower[t] * DT_H)

    A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
    for method in ("highs", "highs-ipm", "highs-ds"):  # rare HiGHS "Not Set" failures: retry another algorithm
        res = linprog(cost, A_ub=A, b_ub=np.array(rhs), bounds=list(zip(lb, ub)), method=method)
        if res.status == 0:
            break
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = res.x
    plan = []
    for i, ev in enumerate(evs):
        traj = np.full(T + 1, np.nan)
        e = ev.e0
        for t in range(ev.a, ev.d + 1):
            traj[t] = e
            e += x[col[(i, t)]] + x[ecol[(i, t)]]
        traj[ev.d + 1] = e
        plan.append(traj)
    # congestion price per step: EUR per kWh of EV energy (>=0 upper, >=0 lower)
    marg = res.ineqlin.marginals
    mu_up, mu_low = np.zeros(T), np.zeros(T)
    for t, (ru, rl) in site_rows.items():
        mu_up[t], mu_low[t] = -marg[ru], -marg[rl]
    return dict(value=-res.fun, profit=-(cost[:nx] @ x[:nx]), shortfall=float(x[2 * nx:].sum()),
                plan=plan, x=x, var=var, mu_up=mu_up, mu_low=mu_low)
