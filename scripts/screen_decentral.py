"""Decentralised price coordination: baseline prices and headroom for state-dependent pricing.

Same days as the RL split (48 validation 2022 + 150 test 2023), sigma = 1, P = 50.
EVs respond individually (convex wear cost, DELTA) to p + mu; the site curtails excess.
Price families: selfish (mu=0), delay premium kappa, dual-price MPC with premium kappa,
clairvoyant duals (anticipative reference). Headroom = per-day best kappa (hindsight)
minus the kappa tuned on validation, within the dual-price-MPC family.
Rows are appended per day; the run resumes. Merges the centralised constant premium
and the bound from results/screen_settings.csv (setting base) for reference.
"""
import os, sys, csv, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np

DELAY_K = [0.02, 0.05, 0.1, 0.2]
DUAL_K = [0.0, 0.01, 0.02, 0.05, 0.1]
CAP = 5.0          # EUR/kWh tariff cap for the "dualcap" family
FAMILIES = None    # set from --families
_W = {}


def work(task):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    from v2g.decentral import DecentralPolicy, ZeroPrice, DelayPremium, DualMPCPrice, ClairvoyantDualPrice
    from v2g.policies import run_day
    split, date, seed, fams = task
    if "site" not in _W:
        _W["site"] = SiteEnv(SiteConfig(P_kw=50.0, sigma=1.0), workdir=f"results/_env/{os.getpid()}")
    site = _W["site"]
    pols = [("selfish", 0.0, ZeroPrice())] + [("delay", k, DelayPremium(kappa=k)) for k in DELAY_K] \
        + [("dual", k, DualMPCPrice(k)) for k in DUAL_K] + [("clairdual", 0.0, ClairvoyantDualPrice())] \
        + [("dualcap", k, DualMPCPrice(k, CAP)) for k in DUAL_K + [0.2]]
    pols = [p for p in pols if p[0] in fams]
    rows = []
    for fam, k, pf in pols:
        r = run_day(site, DecentralPolicy(pf, f"{fam}{k:g}"), date, seed)
        rows.append(dict(split=split, date=str(date), seed=seed, family=fam, kappa=k, reward=r["reward"],
                         profit=r["profit"], shortfall=r["shortfall_kwh"], curtailed=r["curtailed_kwh"],
                         max_overload=r["max_overload_kw"]))
    return rows


def summarise(path):
    import pandas as pd
    df = pd.concat([pd.read_csv(p) for p in path.split("+")])
    path = path.split("+")[-1]
    sc = pd.read_csv("results/screen_settings.csv")
    sc = sc[(sc.setting == "base") & (sc.kind == "const")]
    bound = sc.groupby("date").bound.first()
    cen_k = sc[sc.split == "val"].groupby("kappa").reward.mean().idxmax()
    cen = sc[sc.kappa == cen_k].set_index("date").reward
    te = df[df.split == "test"]
    dates = te.date.unique()
    b = bound.reindex(dates)
    rng = np.random.default_rng(0)
    lines = [f"test days: {len(dates)} | bound {b.mean():.2f} | centralised constant premium (kappa {cen_k}) gap {(b - cen.reindex(dates)).mean():.2f}"]
    for fam, g in df.groupby("family"):
        v = g[g.split == "val"].groupby("kappa").reward.mean()
        k = v.idxmax()
        t = g[g.split == "test"].pivot(index="date", columns="kappa", values="reward").reindex(dates)
        glob = t[k]
        lines.append(f"{fam:9s} kappa*={k:<5g} gap {(b - glob).mean():9.2f}  median {(b - glob).median():7.2f}  "
                     f"curtailed {g[(g.split=='test') & (g.kappa==k)].curtailed.mean():6.2f} kWh/day")
        if t.shape[1] > 1:
            h = (t.max(axis=1) - glob).values
            bs = rng.choice(h, (5000, len(h))).mean(1)
            lines.append(f"{'':9s} per-day best kappa gap {(b - t.max(axis=1)).mean():9.2f}  headroom {h.mean():.2f} "
                         f"[{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]")
    lines.append(f"max overload {df.max_overload.max()}")
    txt = "\n".join(lines)
    print(txt)
    open(path.replace(".csv", "_summary.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    from train_coordinator import split_days
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/screen_decentral.csv")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--families", default="selfish,delay,dual,clairdual")
    args = ap.parse_args()
    if not args.summary_only:
        _, val, test = split_days()
        fams = args.families.split(",")
        tasks = [(sp, d, s, fams) for sp, days in (("val", val), ("test", test)) for d, s in days]
        done = set()
        if os.path.exists(args.out):
            import pandas as pd
            prev = pd.read_csv(args.out)
            done = set(zip(prev.split, prev.date.astype(str)))
        tasks = [t for t in tasks if (t[0], str(t[1])) not in done]
        print(f"{len(done)} done, {len(tasks)} to run", flush=True)
        t0 = time.time()
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, rows in enumerate(pool.imap_unordered(work, tasks), 1):
                new = not os.path.exists(args.out)
                with open(args.out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0].keys())
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                if i % 20 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    summarise(args.out)
