"""Decentralised price coordination.

Each connected EV re-optimises *its own* charging every step against the posted
price p_t + mu_t (day-ahead energy price plus the coordinator's surcharge) and its
own departure penalty. EVs know nothing of the site limit or of each other; if
their sum exceeds the realised capacity the site curtails them proportionally
(SiteEnv projection). The coordinator's only lever is the surcharge curve mu.
mu steers; the site's reward still uses the real prices (mu is not a cash flow).

A price function maps (obs, site) -> mu, an array over the day's steps (only
steps >= t matter). EV response: single-EV LP (same constraints as lp.solve_day, no site rows),
plus a strictly convex private cost of power (battery wear), approximated by
K_SEG linear segments with marginal cost rising to DELTA at full power. Without it
the response to a common price is all-or-nothing (EVs are indifferent at the dual
prices and herd); with it the response is a monotone, near-smooth function of price,
as in the decentralised-charging literature. The wear cost is private to the EV and
not part of the site reward.
"""
from __future__ import annotations

import numpy as np

from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .lp import EVParams, solve_day, ev_params_for_day
from .policies import MPC

DT_H = 0.25
BIG = 1e6
K_SEG = 4
CAP = 5.0     # EUR/kWh tariff cap on the posted surcharge (see DualMPCPrice)
DELTA = 0.05  # EUR/kWh marginal wear cost at full power


def ev_response(ev: EVParams, prices: np.ndarray, lam: float, t: int, delta: float = DELTA, K: int = K_SEG,
                full: bool = False):
    """Energy (kWh, signed) the EV takes in step t when it minimises
    sum_s prices_s x_s + wear(x_s) + lam * shortfall over its remaining stay."""
    steps = list(range(t, ev.d + 1))
    H = len(steps)
    # columns: charge segs [H*K], discharge segs [H*K], s
    nc = H * K
    n = 2 * nc + 1
    mc = delta * (np.arange(K) + 0.5) / K  # segment marginal wear cost
    cost = np.empty(n)
    ub = np.empty(n)
    for h, tt in enumerate(steps):
        cost[h * K:(h + 1) * K] = prices[tt] + mc
        cost[nc + h * K:nc + (h + 1) * K] = -prices[tt] + mc
        ub[h * K:(h + 1) * K] = ev.c / K
        ub[nc + h * K:nc + (h + 1) * K] = ev.dis / K
    cost[-1], ub[-1] = lam, np.inf
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def xcoef(h, sign=1.0):  # entries for x_h = sum c - sum d
        return [(h * K + k, sign) for k in range(K)] + [(nc + h * K + k, -sign) for k in range(K)]

    for m in range(H):
        pre = [e for h in range(m + 1) for e in xcoef(h)]
        for j, v in pre:
            rows.append(r); cols.append(j); vals.append(v)
        rhs.append(ev.E - ev.e0); r += 1
        for j, v in pre:
            rows.append(r); cols.append(j); vals.append(-v)
        rhs.append(ev.e0 - ev.e_min); r += 1
        before = [e for h in range(m) for e in xcoef(h)]
        for alpha, beta in ev.taper:
            for j, v in xcoef(m):
                rows.append(r); cols.append(j); vals.append(v)
            for j, v in before:
                rows.append(r); cols.append(j); vals.append(-beta * v)
            rhs.append(alpha + beta * ev.e0); r += 1
    for j, v in [e for h in range(H) for e in xcoef(h)] + [(n - 1, 1.0)]:
        rows.append(r); cols.append(j); vals.append(-v)
    rhs.append(ev.e0 - ev.desired); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
    for method in ("highs", "highs-ipm", "highs-ds"):
        res = linprog(cost, A_ub=A, b_ub=np.array(rhs), bounds=list(zip(np.zeros(n), ub)), method=method)
        if res.status == 0:
            break
    if res.status != 0:
        raise RuntimeError(f"EV LP failed: {res.message}")
    x_t = float(res.x[:K].sum() - res.x[nc:nc + K].sum())
    return (x_t, res.fun) if full else x_t


class DecentralPolicy(MPC):
    def __init__(self, price_fn, name: str, delta: float = DELTA):
        super().__init__(rho=0.0, margin_kw=0.0)
        self.price_fn, self.name, self.delta = price_fn, name, delta
        self.last_mu = None

    def reset(self, site):
        super().reset(site)
        if hasattr(self.price_fn, "reset"):
            self.price_fn.reset(site)

    def __call__(self, obs, site):
        t = obs["t"]
        if not obs["evs"]:
            return {}
        mu = np.asarray(self.price_fn(obs, site), dtype=float)
        self.last_mu = mu
        prices = site.prices + mu
        T = len(prices)
        out = {}
        for e in obs["evs"]:
            ev = self._params(site, e["port"], t)
            out[ev.port] = ev_response(ev, prices, site.cfg.lam, t, self.delta) / DT_H
        return out


# ------------------------------------------------------------------ price functions
class ZeroPrice:
    def __call__(self, obs, site):
        return np.zeros(len(site.prices))


class DelayPremium:
    """mu_{t+k} = mu0 + kappa * k * DT_H for k >= 1 (same family as the centralised premium)."""
    def __init__(self, mu0=0.0, kappa=0.0):
        self.mu0, self.kappa = mu0, kappa

    def __call__(self, obs, site):
        k = np.arange(len(site.prices)) - obs["t"]
        return np.where(k >= 1, self.mu0 + self.kappa * k * DT_H, 0.0)


class DualMPCPrice(MPC):
    """Non-anticipative: solve the central forecast LP (connected EVs, forecast capacity,
    optional delay premium) and post its congestion duals plus the premium as mu.
    cap: posted surcharge is clipped to [-cap, cap] EUR/kWh (a tariff cap). Without it,
    on days where shortfall is unavoidable the duals approach lambda, EVs become
    indifferent between charging and shortfall, and they herd/discharge."""
    def __init__(self, kappa=0.0, cap=None):
        super().__init__()
        self.kappa, self.cap = kappa, cap

    def _post(self, mu):
        return mu if self.cap is None else np.clip(mu, -self.cap, self.cap)

    def __call__(self, obs, site):
        t = obs["t"]
        evs = [self._params(site, e["port"], t) for e in obs["evs"]]
        exo = site.exo
        upper = site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        lower = -site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        upper[t], lower[t] = obs["upper_now"], obs["lower_now"]
        k = np.arange(len(site.prices)) - t
        prem = np.where(k >= 1, self.kappa * k * DT_H, 0.0)
        sol = solve_day(evs, site.prices + prem, upper, lower, site.cfg.lam, taper=True, ceil=False)
        return self._post(prem + sol["mu_up"] - sol["mu_low"])


class ClairvoyantDualPrice:
    """Anticipative reference: the day's clairvoyant LP duals, posted from the start."""
    def reset(self, site):
        evs = ev_params_for_day(site)
        sol = solve_day(evs, site.prices, site.exo["upper"], site.exo["lower"], site.cfg.lam)
        self.mu = sol["mu_up"] - sol["mu_low"]

    def __call__(self, obs, site):
        return self.mu


class LearnedDualPrice(DualMPCPrice):
    """mu = premium(kappa_t) + beta_t * duals of the central forecast LP solved with that premium.
    (kappa_t, beta_t) come from a callback (obs, site) -> (kappa, beta), e.g. a PPO policy.
    beta = 1, kappa = 0: plain dual prices; beta = 1, kappa = 0.05: dual prices with premium."""
    def __init__(self, control_fn, cap=CAP):
        super().__init__(0.0, cap)
        self.control_fn = control_fn
        self.last = (0.0, 1.0)

    def __call__(self, obs, site):
        kappa, beta = self.control_fn(obs, site)
        self.last = (kappa, beta)
        t = obs["t"]
        evs = [self._params(site, e["port"], t) for e in obs["evs"]]
        exo = site.exo
        upper = site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        lower = -site.cfg.P_kw - exo["load"] + exo["pv_forecast"]
        upper[t], lower[t] = obs["upper_now"], obs["lower_now"]
        k = np.arange(len(site.prices)) - t
        prem = np.where(k >= 1, kappa * k * DT_H, 0.0)
        sol = solve_day(evs, site.prices + prem, upper, lower, site.cfg.lam, taper=True, ceil=False)
        return self._post(prem + beta * (sol["mu_up"] - sol["mu_low"]))


class PrivatePrice:
    """Private-information price: (a_now, kappa) from a callback on aggregate features.
    mu_t = a_now, mu_{t+k} = kappa * k * DT_H; capped at CAP."""
    def __init__(self, control_fn, cap=CAP):
        self.control_fn, self.cap = control_fn, cap
        self.last = (0.0, 0.0)

    def __call__(self, obs, site):
        a_now, kappa = self.control_fn(obs, site)
        self.last = (a_now, kappa)
        k = np.arange(len(site.prices)) - obs["t"]
        mu = np.where(k >= 1, kappa * k * DT_H, 0.0)
        mu = np.where(k == 0, a_now, mu)
        return np.clip(mu, -self.cap, self.cap)
