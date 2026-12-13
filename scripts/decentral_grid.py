"""Fixed (kappa, beta) grid for the decentral learned-dual price family on the validation days."""
import os, sys, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
KAPPAS = [0.035, 0.1, 0.2]
BETAS = [0.8, 0.9, 1.0, 1.2, 1.5, 2.0]
_W = {}


def work(task):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    from v2g.decentral import DecentralPolicy, LearnedDualPrice
    from v2g.policies import run_day
    date, seed = task
    if "site" not in _W:
        _W["site"] = SiteEnv(SiteConfig(P_kw=50.0, sigma=1.0), workdir=f"results/_env/{os.getpid()}")
    out = []
    for k in KAPPAS:
        for b in BETAS:
            r = run_day(_W["site"], DecentralPolicy(LearnedDualPrice(lambda o, s, k=k, b=b: (k, b)), "g"), date, seed)
            out.append(dict(date=str(date), seed=seed, kappa=k, beta=b, reward=r["reward"], curtailed=r["curtailed_kwh"]))
    return out


if __name__ == "__main__":
    from train_coordinator import split_days
    _, val, _ = split_days()
    with mp.get_context("spawn").Pool(4) as pool:
        rows = [r for rs in pool.map(work, val) for r in rs]
    with open("results/decentral_grid_val.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    print(df.pivot_table(index="kappa", columns="beta", values="reward", aggfunc="mean").round(1))
    best_day = df.groupby("date").reward.max().mean()
    print("per-day best (kappa,beta) in hindsight, val mean:", round(best_day, 1))
