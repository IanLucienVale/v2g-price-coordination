"""Screen candidate settings for headroom of a *state-dependent* price over the best constant one.

For each setting and day (48 validation 2022 days + 150 test 2023 days, the RL split):
  * clairvoyant bound (LP, ceil-relaxed)
  * constant premium mu0 = 0, kappa in KAPPAS (non-anticipative)
  * diagnostics: arrival-oracle MPC (knows future arrivals, PV forecast) at kappa in ORACLE_K
Summary per setting (test days):
  global  = kappa tuned on validation, applied to every test day       (what a constant achieves)
  perday  = best kappa per test day in hindsight                       (upper estimate for day-adaptive pricing)
  headroom = global - perday ; residual = perday gap to the bound
Rows are appended per (setting, day); the run resumes.
"""
import os, sys, csv, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np

KAPPAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
ORACLE_K = [0.0, 0.05]
# name -> (SiteConfig overrides, spawn range for day-varying demand or None)
SETTINGS = {
    "base":      (dict(sigma=1.0), None),
    "sigma0":    (dict(sigma=0.0), None),
    "lam20":     (dict(sigma=1.0, lam=20.0), None),
    "lam5":      (dict(sigma=1.0, lam=5.0), None),
    "demandvar": (dict(sigma=1.0), (2.0, 10.0)),
    "tight":     (dict(sigma=1.5, P_kw=47.0), None),
}
_W = {}


def work(task):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    from v2g.coordinator import PriceCoordinatedMPC, ArrivalOracleMPC
    from v2g.policies import run_day
    from v2g.lp import ev_params_for_day, solve_day
    name, split, date, seed = task
    over, spawn = SETTINGS[name]
    if _W.get("name") != name:  # one site per worker at a time (memory)
        _W.clear()
        _W["site"] = SiteEnv(SiteConfig(**{"P_kw": 50.0, **over}), workdir=f"results/_env/{os.getpid()}")
        _W["name"] = name
    site = _W["site"]
    if spawn is not None:  # day-level demand drawn from the day's seed (unobserved by the controller)
        site.env.config["spawn_multiplier"] = float(np.random.default_rng(seed).uniform(*spawn))
    site.reset(date, seed)
    evs = ev_params_for_day(site)
    b = solve_day(evs, site.prices, site.exo["upper"], site.exo["lower"], site.cfg.lam)
    base = dict(setting=name, split=split, date=str(date), seed=seed, bound=b["value"], n_ev=len(evs),
                spawn=site.env.config["spawn_multiplier"])
    rows = []
    pols = [("const", k, PriceCoordinatedMPC(kappa=k)) for k in KAPPAS]
    if split == "test":
        pols += [("oracle", k, ArrivalOracleMPC(kappa=k)) for k in ORACLE_K]
    for kind, k, pol in pols:
        r = run_day(site, pol, date, seed)
        rows.append(dict(base, kind=kind, kappa=k, reward=r["reward"], profit=r["profit"],
                         shortfall=r["shortfall_kwh"], max_overload=r["max_overload_kw"]))
    return rows


def summarise(path):
    import pandas as pd
    df = pd.read_csv(path)
    rng = np.random.default_rng(0)
    out = []
    for name, g in df.groupby("setting", sort=False):
        c = g[g.kind == "const"]
        val = c[c.split == "val"].groupby("kappa").reward.mean()
        if val.empty:
            continue
        k_star = val.idxmax()
        te = c[c.split == "test"].pivot(index="date", columns="kappa", values="reward")
        bound = g[g.split == "test"].groupby("date").bound.first().reindex(te.index)
        glob, perday = te[k_star], te.max(axis=1)
        orc = g[(g.kind == "oracle")].pivot(index="date", columns="kappa", values="reward").reindex(te.index)
        h = (perday - glob).values
        bs = rng.choice(h, (5000, len(h))).mean(1)
        out.append(dict(setting=name, n_test=len(te), k_star=k_star, bound=bound.mean(),
                        gap_global=(bound - glob).mean(), gap_perday=(bound - perday).mean(),
                        headroom=h.mean(), headroom_lo=np.percentile(bs, 2.5), headroom_hi=np.percentile(bs, 97.5),
                        gap_k0=(bound - te[0.0]).mean(),
                        gap_oracle_k0=(bound - orc[0.0]).mean() if 0.0 in orc else np.nan,
                        gap_oracle_k05=(bound - orc[0.05]).mean() if 0.05 in orc else np.nan,
                        above_bound=int((g.reward > g.bound + 1e-6).sum()), max_overload=g.max_overload.max()))
    s = pd.DataFrame(out)
    print(s.round(2).to_string(index=False))
    return s


if __name__ == "__main__":
    from train_coordinator import split_days
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/screen_settings.csv")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        _, val, test = split_days()
        tasks = [(n, sp, d, s) for n in args.settings.split(",") for sp, days in (("val", val), ("test", test))
                 for d, s in days]
        done = set()
        if os.path.exists(args.out):
            import pandas as pd
            prev = pd.read_csv(args.out)
            done = set(zip(prev.setting, prev.split, prev.date.astype(str)))
        tasks = [t for t in tasks if (t[0], t[1], str(t[2])) not in done]
        print(f"{len(done)} done, {len(tasks)} to run", flush=True)
        t0 = time.time()
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, rows in enumerate(pool.imap(work, tasks, chunksize=4), 1):
                new = not os.path.exists(args.out)
                with open(args.out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0].keys())
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                if i % 50 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    s = summarise(args.out)
    s.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
