"""Price-coordinated MPC: a learned coordinator sets a *hedging price* on future energy.

At step t the coordinator observes site-level features and outputs (mu0, kappa) >= 0.
Every future step t+k (k >= 1) is priced at p_{t+k} + mu0 + kappa * k * DT_H, so
deferring charging becomes more expensive; the connected EVs then follow the MPC
LP (which still plans against the forecast capacity). mu0 = kappa = 0 is exactly
certainty-equivalent MPC. The learned object is a price; the per-EV response is
optimisation. Features use only information available at t.
"""
from __future__ import annotations

import numpy as np

from .lp import solve_day
from .policies import MPC

DT_H = 0.25
MU0_SCALE = 0.3     # EUR/kWh
KAPPA_SCALE = 0.1   # EUR/kWh per hour of delay
N_FEATURES = 18
ACT_DIM = 2


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def action_to_price(u: np.ndarray) -> tuple[float, float]:
    """Unbounded PPO sample -> (mu0, kappa) >= 0; u = 0 gives a small premium."""
    u = np.asarray(u, dtype=float)
    return MU0_SCALE * softplus(u[0] - 2.0), KAPPA_SCALE * softplus(u[1] - 2.0)


# decentral actions. Diagnosis (LOG, Day 6): beta > 1 makes the posted price exceed the
# shortfall penalty and EVs sell everything (about -50,000 EUR/day), a cliff that wrecked PPO.
# So beta is bounded to (0, 1] and kappa to (0, KAPPA_D_MAX); u = 0 gives the
# best fixed rule (KAPPA_D_INIT, beta about 0.98). The posted price is also capped (decentral.CAP).
KAPPA_D_MAX = 0.3
KAPPA_D_INIT = 0.1
BETA_SHIFT = 7.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def action_to_decentral(u: np.ndarray) -> tuple[float, float]:
    u = np.asarray(u, dtype=float)
    c = np.log(KAPPA_D_INIT / (KAPPA_D_MAX - KAPPA_D_INIT))
    return KAPPA_D_MAX * _sigmoid(u[0] + c), _sigmoid(u[1] + BETA_SHIFT)


def features(obs: dict, site) -> np.ndarray:
    """Site summary at step t (no future arrivals, no realised future PV)."""
    t, T, c = obs["t"], obs["n_steps"], site.cfg
    P = c.P_kw
    hour = (c.start_hour + t * DT_H) % 24
    evs = obs["evs"]
    need = np.array([max(0.0, e["desired"] - e["energy"]) for e in evs]) if evs else np.zeros(0)
    steps = np.array([e["steps_left"] for e in evs], dtype=float) if evs else np.zeros(0)
    rate = np.array([max(e["rate_kwh"], 1e-3) for e in evs]) if evs else np.zeros(0)
    min_steps = need / rate if len(evs) else np.zeros(0)
    laxity = steps - min_steps if len(evs) else np.zeros(0)
    H = int(steps.max()) if len(evs) else 1
    up_fc = obs["upper_forecast"][t + 1:t + 1 + H]
    cap_ahead = float(np.clip(up_fc, 0, None).sum() * DT_H) + obs["upper_now"] * DT_H
    p = obs["prices"]
    fut = p[t:t + 32]
    # how today's PV has deviated from its forecast so far (metered, so known)
    if t > 0:
        past_err = float((site.log["upper"][:t] - site.exo["upper_forecast"][:t]).mean()) / P
    else:
        past_err = 0.0
    f = [
        t / T, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        len(evs) / c.n_ports,
        need.sum() / 100.0,
        (min_steps / np.maximum(steps, 1)).max() if len(evs) else 0.0,   # most urgent EV
        (min_steps / np.maximum(steps, 1)).mean() if len(evs) else 0.0,
        laxity.min() / 16.0 if len(evs) else 1.0,
        need.sum() / max(cap_ahead, 1e-3) if len(evs) else 0.0,           # crunch indicator
        obs["upper_now"] / P,
        float(np.mean(obs["upper_forecast"][t + 1:t + 17])) / P if t + 1 < T else 0.0,
        float(np.min(obs["upper_forecast"][t + 1:t + 17])) / P if t + 1 < T else 0.0,
        float(np.mean(site.exo["pv_forecast"][t:t + 16])) / max(c.pv_peak_kw, 1e-3),
        past_err,
        p[t] * 10, float(fut.mean()) * 10, (p[t] - float(fut.mean())) * 10,
        float(fut.std()) * 10,
    ]
    return np.nan_to_num(np.asarray(f, dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)


class PriceCoordinatedMPC(MPC):
    """MPC whose future prices carry a hedging premium (mu0, kappa)."""

    def __init__(self, premium_fn=None, mu0: float = 0.0, kappa: float = 0.0):
        super().__init__(rho=0.0, margin_kw=0.0)
        self.premium_fn = premium_fn  # obs, site -> (mu0, kappa); None = fixed (mu0, kappa)
        self.fixed = (mu0, kappa)
        self.name = "pcmpc" if premium_fn else f"fixedprem_m{mu0:g}_k{kappa:g}"
        self.last = (0.0, 0.0)

    def __call__(self, obs, site):
        t = obs["t"]
        if not obs["evs"]:
            self.last = (0.0, 0.0)
            return {}
        mu0, kappa = self.premium_fn(obs, site) if self.premium_fn else self.fixed
        self.last = (mu0, kappa)
        evs = [self._params(site, e["port"], t) for e in obs["evs"]]
        exo = site.exo
        upper = site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        lower = -site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        upper[t], lower[t] = obs["upper_now"], obs["lower_now"]
        k = np.arange(len(site.prices)) - t
        prices = site.prices + np.where(k >= 1, mu0 + kappa * k * DT_H, 0.0)
        sol = solve_day(evs, prices, upper, lower, site.cfg.lam, taper=True, ceil=False)
        x = sol["x"]
        return {evs[i].port: x[j] / DT_H for j, (i, tt) in enumerate(sol["var"]) if tt == t}


class ArrivalOracleMPC(PriceCoordinatedMPC):
    """Diagnostic only (anticipative): price-coordinated MPC that also knows every future
    arrival of the day (time, energy, departure, request). PV is still forecast.
    Gap(non-oracle) - Gap(oracle) = the loss attributable to not foreseeing arrivals."""

    def __init__(self, mu0: float = 0.0, kappa: float = 0.0):
        super().__init__(mu0=mu0, kappa=kappa)
        self.name = f"arroracle_m{mu0:g}_k{kappa:g}"
        self._future = None

    def reset(self, site):
        super().reset(site)
        from .lp import ev_params_for_day
        self._future = ev_params_for_day(site)

    def __call__(self, obs, site):
        t = obs["t"]
        mu0, kappa = self.fixed
        evs = [self._params(site, e["port"], t) for e in obs["evs"]]
        n_now = len(evs)
        evs += [e for e in self._future if e.a > t]
        if not evs:
            return {}
        exo = site.exo
        upper = site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        lower = -site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        upper[t], lower[t] = obs["upper_now"], obs["lower_now"]
        k = np.arange(len(site.prices)) - t
        prices = site.prices + np.where(k >= 1, mu0 + kappa * k * DT_H, 0.0)
        sol = solve_day(evs, prices, upper, lower, site.cfg.lam, taper=True, ceil=False)
        x = sol["x"]
        return {evs[i].port: x[j] / DT_H for j, (i, tt) in enumerate(sol["var"]) if tt == t and i < n_now}


# ---------------------------------------------------------------- private-information setting
# The coordinator sees only aggregate, operator-observable signals: no EV's energy,
# request, departure or battery curve. It posts mu directly:
#   mu_t = a_now (surcharge on the current step; > 0 defers, < 0 attracts charging)
#   mu_{t+k} = kappa * k * DT_H for k >= 1 (delay premium; > 0 hurries charging)
# u = 0 gives the best information-free fixed rule (a_now = 0, kappa = PRIV_KAPPA_INIT).
N_FEATURES_AGG = 17
A_NOW_MAX = 1.0
PRIV_KAPPA_MAX = 0.5
PRIV_KAPPA_INIT = 0.2


def action_to_private(u: np.ndarray) -> tuple[float, float]:
    u = np.asarray(u, dtype=float)
    c = np.log(PRIV_KAPPA_INIT / (PRIV_KAPPA_MAX - PRIV_KAPPA_INIT))
    return A_NOW_MAX * np.tanh(u[0]), PRIV_KAPPA_MAX * _sigmoid(u[1] + c)


def features_agg(obs: dict, site) -> np.ndarray:
    t, T, c = obs["t"], obs["n_steps"], site.cfg
    P = c.P_kw
    hour = (c.start_hour + t * DT_H) % 24
    L = site.log
    p = obs["prices"]
    fut = p[t:t + 32]
    prev = slice(max(t - 4, 0), t)
    f = [
        t / T, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        len(obs["evs"]) / c.n_ports,                               # occupied ports (meter-visible)
        (L["ev_power"][t - 1] / P) if t > 0 else 0.0,              # last-step site EV power
        (L["curtailed_kwh"][prev].sum() / (P * DT_H)) if t > 0 else 0.0,  # recent curtailment
        L["curtailed_kwh"][:t].sum() / 50.0,
        L["shortfall"][:t].sum() / 10.0,                           # unmet energy at departures so far
        float(len(site.departed)) / c.n_ports,
        obs["upper_now"] / P,
        float(np.mean(obs["upper_forecast"][t + 1:t + 17])) / P if t + 1 < T else 0.0,
        float(np.min(obs["upper_forecast"][t + 1:t + 17])) / P if t + 1 < T else 0.0,
        (float((L["upper"][:t] - site.exo["upper_forecast"][:t]).mean()) / P) if t > 0 else 0.0,
        p[t] * 10, float(fut.mean()) * 10, (p[t] - float(fut.mean())) * 10, float(fut.std()) * 10,
    ]
    return np.nan_to_num(np.asarray(f, dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
