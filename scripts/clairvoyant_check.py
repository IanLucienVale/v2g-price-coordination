"""W2 acceptance: clairvoyant LP replayed in the simulator.

Done when: replay shortfall < 0.1 kWh/day and replay profit within 2% of the LP value.
Also answers the pilot question: LP without the taper -> replay shortfall.
Writes results/clairvoyant_check.csv.
"""
import os, sys, csv, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from v2g.site_env import SiteConfig, SiteEnv, weekdays
from v2g.lp import ev_params_for_day, solve_day
from v2g.replay import replay_plan

rng = np.random.default_rng(1)
days = [weekdays(2022)[i] for i in rng.choice(len(weekdays(2022)), 20, replace=False)]
seeds = rng.integers(1e6, size=20)
rows = []
for P in [50, 45]:
    site = SiteEnv(SiteConfig(P_kw=P, sigma=1.0))
    for d, s in zip(days, seeds):
        for taper in (True, False):
            site.reset(d, int(s))
            evs = ev_params_for_day(site)
            t0 = time.time()
            sol = solve_day(evs, site.prices, site.exo["upper"], site.exo["lower"], site.cfg.lam, taper=taper)
            secs = time.time() - t0
            rep = replay_plan(site, evs, sol["plan"])
            rows.append(dict(P_kw=P, date=str(d), seed=int(s), taper=taper, n_ev=len(evs), lp_value=sol["value"],
                             lp_profit=sol["profit"], lp_shortfall=sol["shortfall"], replay_profit=rep["profit"],
                             replay_shortfall=rep["shortfall_kwh"], replay_reward=rep["reward"],
                             max_overload_kw=rep["max_overload_kw"], lp_seconds=secs,
                             mu_max=float(sol["mu_up"].max())))
os.makedirs("results", exist_ok=True)
with open("results/clairvoyant_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

for P in [50, 45]:
    for taper in (True, False):
        r = [x for x in rows if x["P_kw"] == P and x["taper"] == taper]
        g = lambda k: np.array([x[k] for x in r])
        gap = (g("lp_profit") - g("replay_profit")) / np.abs(g("lp_profit"))
        print(f"P={P} taper={taper!s:5}: LP value {g('lp_value').mean():7.2f} (LP shortfall {g('lp_shortfall').mean():.3f}) | "
              f"replay profit {g('replay_profit').mean():7.2f} shortfall mean {g('replay_shortfall').mean():.3f} max {g('replay_shortfall').max():.3f} kWh | "
              f"|profit gap| mean {100*np.abs(gap).mean():.2f}% max {100*np.abs(gap).max():.2f}% | overload {g('max_overload_kw').max():.1e} | LP {g('lp_seconds').mean():.2f}s | mu_max {g('mu_max').max():.2f}")
