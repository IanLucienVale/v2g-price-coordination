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


POLICIES = None  # set per run: list of (rho, margin); None = full grid


def work(task):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    from v2g.policies import AFAP, MPC, run_day
    from v2g.lp import ev_params_for_day, solve_day
    sigma, split, date, seed, pols = task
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
    grid = pols if pols is not None else [(r, m) for r in RHOS for m in MARGINS]
    for pol in [AFAP()] + [MPC(r, m) for r, m in grid]:
        t0 = time.time()
        r = run_day(site, pol, date, seed)
        rows.append(dict(base, policy=pol.name, reward=r["reward"], reward_tol=r["reward_tol"], profit=r["profit"],
                         shortfall=r["shortfall_kwh"], shortfall_tol=r["shortfall_tol_kwh"], unmet_pct=r["unmet_pct"],
                         n_ev=r["n_ev"], requested=r["requested_kwh"], max_overload=r["max_overload_kw"],
                         seconds=time.time() - t0))
    return rows


if __name__ == "__main__":
    import argparse
    from v2g.site_env import weekdays
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--chosen-only", action="store_true",
                    help="test days only; AFAP, MPC and the robust config chosen on train (results/fig1_table.csv)")
    ap.add_argument("--out", default="results/sigma_sweep.csv")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    tr, te = weekdays(2022), weekdays(2023)
    train = [(tr[i], int(s)) for i, s in zip(rng.choice(len(tr), 16, replace=False), rng.integers(1e6, size=16))]
    test = [(te[i], int(s)) for i, s in zip(rng.choice(len(te), 30, replace=False), rng.integers(1e6, size=30))]
    if args.chosen_only:
        import pandas as pd
        tab = pd.read_csv("results/fig1_table.csv")
        chosen = {r.sigma: r.config for r in tab[tab.policy == "robust"].itertuples()}
        parse = lambda c: (float(c.split("_r")[1].split("_m")[0]), float(c.split("_m")[1]))
        rng2 = np.random.default_rng(2027)
        idx = rng2.choice(len(te), args.n_test, replace=False)
        test = [(te[i], int(s)) for i, s in zip(idx, rng2.integers(1e6, size=args.n_test))]
        tasks = [(sg, "test", d, s, [(0.0, 0.0), parse(chosen[sg])]) for sg in SIGMAS for d, s in test]
    else:
        tasks = [(sg, sp, d, s, None) for sg in SIGMAS for sp, days in (("train", train), ("test", test)) for d, s in days]
    # incremental + resumable: rows are appended as each (sigma, day) finishes
    done = set()
    if os.path.exists(args.out):
        import pandas as pd
        prev = pd.read_csv(args.out)
        done = {(float(a), b, c) for a, b, c in prev[["sigma", "split", "date"]].drop_duplicates().itertuples(index=False)}
    tasks = [tk for tk in tasks if (float(tk[0]), tk[1], str(tk[2])) not in done]
    print(f"{len(done)} (sigma, day) already done, {len(tasks)} to run with {args.workers} workers", flush=True)
    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n_rows = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, rows in enumerate(pool.imap_unordered(work, tasks), 1):
            new_file = not os.path.exists(args.out)
            with open(args.out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                if new_file:
                    w.writeheader()
                w.writerows(rows)
            n_rows += len(rows)
            if k % 25 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} tasks, {time.time() - t0:.0f}s", flush=True)
    print(f"{n_rows} new rows in {time.time() - t0:.0f}s -> {args.out}")
