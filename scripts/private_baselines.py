"""Information-free baselines for the private-information setting (aggregate signals only).
  delay(kappa):            mu_{t+k} = kappa k DT                     (from screen_decentral)
  feedback(g, kappa=0.2):  a_now = g * recent curtailment fraction  (hand-designed congestion feedback)
Tuned on the 48 validation days, evaluated on the 150 test days. Appends to results/private_baselines.csv."""
import os, sys, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
GAINS = [0.5, 1.0, 2.0, 5.0]
_W = {}


def fb_rule(g, kappa=0.2):
    def f(obs, site):
        t = obs["t"]
        if t == 0:
            return 0.0, kappa
        frac = site.log["curtailed_kwh"][max(t - 4, 0):t].sum() / (site.cfg.P_kw * 0.25)
        return min(g * frac, 1.0), kappa
    return f


def work(task):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    from v2g.decentral import DecentralPolicy, PrivatePrice
    from v2g.policies import run_day
    split, d, s, g = task
    if "site" not in _W:
        _W["site"] = SiteEnv(SiteConfig(P_kw=50, sigma=1.0), workdir=f"results/_env/{os.getpid()}")
    r = run_day(_W["site"], DecentralPolicy(PrivatePrice(fb_rule(g)), "fb"), d, s)
    return dict(split=split, date=str(d), seed=s, gain=g, reward=r["reward"], curtailed=r["curtailed_kwh"])


if __name__ == "__main__":
    from train_coordinator import split_days
    import pandas as pd
    _, val, test = split_days()
    with mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        rv = pool.map(work, [("val", d, s, g) for d, s in val for g in GAINS])
        v = pd.DataFrame(rv).groupby("gain").reward.mean(); g = v.idxmax()
        print("validation feedback gains:", v.round(1).to_dict(), "-> g* =", g, flush=True)
        rt = pool.map(work, [("test", d, s, g) for d, s in test])
    pd.DataFrame(rv + rt).to_csv("results/private_baselines.csv", index=False)
    print("test mean reward feedback g*=%g: %.2f" % (g, pd.DataFrame(rt).reward.mean()))
