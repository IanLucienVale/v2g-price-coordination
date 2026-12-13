"""W2: the clairvoyant LP bounds real policies from above on every day."""
import numpy as np
from v2g.site_env import SiteConfig, SiteEnv, weekdays
from v2g.lp import ev_params_for_day, solve_day


def run(site, policy, rng):
    obs = site.observe()
    while obs is not None:
        obs, _ = site.step(policy(obs, rng))
    return site.summary()["reward"]


def afap(obs, rng):
    return {e["port"]: 1e3 for e in obs["evs"]}


def rand(obs, rng):
    return {e["port"]: rng.uniform(-22, 22) for e in obs["evs"]}


def test_lp_value_upper_bounds_policies():
    rng = np.random.default_rng(5)
    days = weekdays(2022)
    site = SiteEnv(SiteConfig(P_kw=50, sigma=1.0))
    for k in range(8):
        d, s = days[rng.integers(len(days))], int(rng.integers(1e6))
        site.reset(d, s)
        sol = solve_day(ev_params_for_day(site), site.prices, site.exo["upper"], site.exo["lower"], site.cfg.lam)
        for pol in (afap, rand):
            site.reset(d, s)
            r = run(site, pol, rng)
            # tolerance: EV2Gym's 0.01 kWh ceil per EV-step can add a few cents
            assert sol["value"] >= r - 0.05, (d, pol.__name__, sol["value"], r)
