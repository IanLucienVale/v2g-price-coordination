"""Day 3 / Figure 1 data: gap to the clairvoyant bound as PV forecast error (sigma) grows.

Train days (2022) are used only to pick the robust-MPC headroom rho; test days (2023)
are held out. Every (sigma, day) runs all policies on the same EV arrivals and PV.
Writes results/sigma_sweep.csv (one row per sigma, split, day, policy).
"""
import os, sys, csv, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
import multiprocessing as mp
import numpy as np

SIGMAS = [0.0, 0.25, 0.5, 1.0, 1.5]
RHOS = [0.0, 0.5, 1.0]
MARGINS = [0.0, 5.0, 10.0, 20.0]
P_KW = 50.0
_SITES = {}


def work(task):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    from v2g.policies import AFAP, MPC, run_day
    from v2g.lp import ev_params_for_day, solve_day
    sigma, split, date, seed = task
    if sigma not in _SITES:
        _SITES[sigma] = SiteEnv(SiteConfig(P_kw=P_KW, sigma=sigma), workdir=f"results/_env/{os.getpid()}")
    site = _SITES[sigma]
    site.reset(date, seed)
    evs = ev_params_for_day(site)
    b0 = solve_day(evs, site.prices, site.exo["upper"], site.exo["lower"], site.cfg.lam)
    b1 = solve_day(evs, site.prices, site.exo["upper"], site.exo["lower"], site.cfg.lam, tol=0.05)
    rows = []
    base = dict(sigma=sigma, split=split, date=str(date), seed=seed, bound=b0["value"], bound_tol=b1["value"],
                bound_profit=b0["profit"], bound_shortfall=b0["shortfall"])
    for pol in [AFAP()] + [MPC(r, m) for r in RHOS for m in MARGINS]:
        t0 = time.time()
        r = run_day(site, pol, date, seed)
        rows.append(dict(base, policy=pol.name, reward=r["reward"], reward_tol=r["reward_tol"], profit=r["profit"],
                         shortfall=r["shortfall_kwh"], shortfall_tol=r["shortfall_tol_kwh"], unmet_pct=r["unmet_pct"],
                         n_ev=r["n_ev"], requested=r["requested_kwh"], max_overload=r["max_overload_kw"],
                         seconds=time.time() - t0))
    return rows


if __name__ == "__main__":
    from v2g.site_env import weekdays
    rng = np.random.default_rng(2026)
    tr, te = weekdays(2022), weekdays(2023)
    train = [(tr[i], int(s)) for i, s in zip(rng.choice(len(tr), 16, replace=False), rng.integers(1e6, size=16))]
    test = [(te[i], int(s)) for i, s in zip(rng.choice(len(te), 30, replace=False), rng.integers(1e6, size=30))]
    tasks = [(sg, sp, d, s) for sg in SIGMAS for sp, days in (("train", train), ("test", test)) for d, s in days]
    t0 = time.time()
    with mp.get_context("spawn").Pool(8) as pool:
        out = [r for rows in pool.imap_unordered(work, tasks) for r in rows]
    os.makedirs("results", exist_ok=True)
    with open("results/sigma_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)
    print(f"{len(out)} rows in {time.time() - t0:.0f}s -> results/sigma_sweep.csv")
