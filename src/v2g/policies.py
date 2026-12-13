"""Non-anticipative baseline controllers. Each maps an observation to {port: target kW}.

Information available at step t (enforced by using only `obs` and the EVs
currently connected): connected EVs' state, departure and request; the day's
prices (day-ahead, known); the realised capacity now; the *forecast* capacity
for later steps. Future arrivals are unknown.
"""
from __future__ import annotations

import numpy as np

from .energy_model import step_energy
from .lp import EVParams, solve_day, taper_tangents

DT_H = 0.25


class AFAP:
    """Charge every connected EV as fast as possible (the projection shares capacity)."""
    name = "afap"

    def reset(self, site):
        pass

    def __call__(self, obs, site):
        return {e["port"]: 1e3 for e in obs["evs"]}


class MPC:
    """Receding-horizon LP over the connected EVs.

    rho = 0: certainty-equivalent (treats the PV forecast as exact).
    rho > 0: robust; plans future steps with PV forecast scaled by (1 - rho),
             i.e. keeps headroom for forecast errors.
    margin_kw: further headroom on future steps (also hedges unseen arrivals).
    (rho, margin) are tuned on training days only.
    """

    def __init__(self, rho: float = 0.0, margin_kw: float = 0.0, taper: bool = True):
        self.rho, self.margin, self.taper = rho, margin_kw, taper
        self.name = "mpc" if rho == 0 and margin_kw == 0 else f"rmpc_r{rho:g}_m{margin_kw:g}"
        self._tangents = {}

    def reset(self, site):
        self._tangents = {}

    def _params(self, site, port, t):
        ev = site.cs[port].evs_connected[0]
        key = (port, ev.time_of_arrival)
        if key not in self._tangents:
            full = ev.current_capacity
            ev.current_capacity = ev.battery_capacity
            dis = -step_energy(ev, -1.0, site.cs[port])
            ev.current_capacity = full
            self._tangents[key] = (*taper_tangents(ev, site.cs[port]), dis)
        rate, lines, dis = self._tangents[key]
        T = site.cfg.n_steps
        e0 = ev.current_capacity
        return EVParams(port=port, a=t, d=min(ev.time_of_departure, T - 1), e0=e0, E=ev.battery_capacity,
                        e_min=min(ev.min_battery_capacity, e0), desired=ev.desired_capacity,
                        c=rate, dis=dis, taper=lines)

    def __call__(self, obs, site):
        t = obs["t"]
        if not obs["evs"]:
            return {}
        evs = [self._params(site, e["port"], t) for e in obs["evs"]]
        exo = site.exo
        # future capacity from the forecast only; the current step is metered
        pv_plan = (1 - self.rho) * exo["pv_forecast"]
        upper = np.maximum(site.cfg.P_kw - exo["load"] + pv_plan - self.margin, 0.0)
        lower = -site.cfg.P_kw - exo["load"] + pv_plan
        upper[t], lower[t] = obs["upper_now"], obs["lower_now"]
        # a real controller must not count on EV2Gym's rounding gains (ceil=False);
        # only the upper bound relaxes them
        sol = solve_day(evs, site.prices, upper, lower, site.cfg.lam, taper=self.taper, ceil=False)
        x = sol["x"]
        out = {}
        for j, (i, tt) in enumerate(sol["var"]):
            if tt == t:
                out[evs[i].port] = x[j] / DT_H
        return out


def run_day(site, policy, date, seed) -> dict:
    obs = site.reset(date, seed)
    policy.reset(site)
    while obs is not None:
        obs, _ = site.step(policy(obs, site))
    return site.summary()
