"""Constant (a_now, kappa) baseline for the private-information setting.
Checks whether the learned RL policy (mean a_now ~ -0.3, kappa ~ 0.2) is more than a constant discount.
Grid tuned on the 48 validation days; the val-best and the RL-mean point (-0.3, 0.2) are evaluated on 150 test days.
Writes results/private_constant.csv."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
A_NOW = [-0.6, -0.45, -0.3, -0.15, 0.0]
KAPPA = [0.1, 0.2, 0.3]
_W = {}


def work(task):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    from v2g.decentral import DecentralPolicy, PrivatePrice
    from v2g.policies import run_day
    split, d, s, a, k = task
    if "site" not in _W:
        _W["site"] = SiteEnv(SiteConfig(P_kw=50, sigma=1.0), workdir=f"results/_env/{os.getpid()}")
    r = run_day(_W["site"], DecentralPolicy(PrivatePrice(lambda obs, site: (a, k)), "const"), d, s)
    return dict(split=split, date=str(d), seed=s, a_now=a, kappa=k, reward=r["reward"], curtailed=r["curtailed_kwh"])


if __name__ == "__main__":
    from train_coordinator import split_days
    import pandas as pd
    _, val, test = split_days()
    with mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        rv = pool.map(work, [("val", d, s, a, k) for d, s in val for a in A_NOW for k in KAPPA])
        v = pd.DataFrame(rv).groupby(["a_now", "kappa"]).reward.mean()
        print("validation grid:\n", v.round(1).unstack().to_string(), flush=True)
        best = v.idxmax(); pts = {best, (-0.3, 0.2)}
        print("val-best:", best, flush=True)
        rt = pool.map(work, [("test", d, s, a, k) for d, s in test for a, k in pts])
    df = pd.DataFrame(rv + rt); df.to_csv("results/private_constant.csv", index=False)
    print(df[df.split == "test"].groupby(["a_now", "kappa"]).reward.mean().round(2).to_string())
