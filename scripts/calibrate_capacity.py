"""Day-1 calibration: how often does the limit bind, and what does it cost charge-as-fast-as-possible?

Runs AFAP (every connected EV at its max rate) through the enforced limit for a grid of
connection sizes P, on 40 random 2022 weekdays, sigma = 1. Writes results/calibration.csv.
"""
import os, sys, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from v2g.site_env import SiteConfig, SiteEnv, weekdays, DT_H
from v2g.exogenous import pv_actual_and_forecast

rng = np.random.default_rng(0)
days = [weekdays(2022)[i] for i in rng.choice(len(weekdays(2022)), 40, replace=False)]
seeds = rng.integers(1e6, size=40)
rows = []
for P in [45, 50, 55, 60, 70, 90]:
    env = SiteEnv(SiteConfig(P_kw=P, load_peak_kw=40, pv_peak_kw=30, sigma=1.0))
    bind, present, out = 0, 0, []
    for d, s in zip(days, seeds):
        obs = env.reset(d, int(s))
        while obs is not None:
            if obs["evs"]:
                demand = sum(e["max_charge_kwh"] for e in obs["evs"]) / DT_H
                present += 1
                bind += demand > obs["upper_now"] + 1e-9
            obs, _ = env.step({e["port"]: 1e3 for e in (obs["evs"] if obs else [])})
        out.append(env.summary())
    m = {k: np.mean([o[k] for o in out]) for k in ("n_ev", "requested_kwh", "profit", "shortfall_kwh", "unmet_pct", "curtailed_kwh", "peak_ev_kw")}
    rows.append(dict(P_kw=P, bind_frac=bind / present, **m))
    print(f"P={P:3d}  binds {100*bind/present:5.1f}% of EV steps | AFAP shortfall {m['shortfall_kwh']:6.2f} kWh ({m['unmet_pct']:.2f}%) | curtailed {m['curtailed_kwh']:6.1f} kWh | profit {m['profit']:7.2f} | peak {m['peak_ev_kw']:5.1f} kW")
os.makedirs("results", exist_ok=True)
with open("results/calibration.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

# PV forecast quality at sigma = 1 (daily energy error, daytime only)
errs = []
for d in weekdays(2022):
    a, fc = pv_actual_and_forecast(d, 5, 96)
    if fc.sum() > 0:
        errs.append((a.sum() - fc.sum()) / fc.sum())
errs = np.array(errs)
print(f"PV daily energy error vs forecast: mean {100*errs.mean():.1f}%, std {100*errs.std():.1f}%, p10/p90 {100*np.percentile(errs,10):.0f}%/{100*np.percentile(errs,90):.0f}%")
