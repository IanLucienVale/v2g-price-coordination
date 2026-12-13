"""Ablation: the best *constant* hedging premium (mu0, kappa), tuned like the RL coordinator.

Tuned on the same 16 validation days the RL run uses for checkpoint selection, then
evaluated on the same 150 held-out test days. Answers: does the learned coordinator
gain anything from being state-dependent?
Writes results/fixed_premium_sigma{s}.csv (validation grid) and results/fixed_premium_test150.csv.
"""
import os, sys, csv, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np

MU0 = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
KAPPA = [0.0, 0.01, 0.02, 0.05, 0.1]
_W = {}


def _init(sigma, P):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    _W["site"] = SiteEnv(SiteConfig(P_kw=P, sigma=sigma), workdir=f"results/_env/{os.getpid()}")


def run(args):
    from v2g.coordinator import PriceCoordinatedMPC
    from v2g.policies import run_day
    mu0, kappa, date, seed = args
    r = run_day(_W["site"], PriceCoordinatedMPC(mu0=mu0, kappa=kappa), date, seed)
    return dict(mu0=mu0, kappa=kappa, date=str(date), seed=seed, reward=r["reward"], reward_tol=r["reward_tol"],
                profit=r["profit"], shortfall_kwh=r["shortfall_kwh"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", default="1.0")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(__file__))
    from train_coordinator import split_days
    _, val, test = split_days()
    test_rows = []
    for sigma in [float(s) for s in args.sigmas.split(",")]:
        with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(sigma, 50.0)) as pool:
            grid = pool.map(run, [(m, k, d, s) for m in MU0 for k in KAPPA for d, s in val])
            with open(f"results/fixed_premium_sigma{sigma:g}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=grid[0].keys()); w.writeheader(); w.writerows(grid)
            means = {}
            for g in grid:
                means.setdefault((g["mu0"], g["kappa"]), []).append(g["reward"])
            (m, k), best = max(((key, np.mean(v)) for key, v in means.items()), key=lambda x: x[1])
            print(f"sigma={sigma}: best fixed premium on validation mu0={m} kappa={k} (val mean {best:.2f})", flush=True)
            res = pool.map(run, [(m, k, d, s) for d, s in test])
            for r in res:
                r["sigma"] = sigma
            test_rows += res
            print(f"sigma={sigma}: test150 mean reward {np.mean([r['reward'] for r in res]):.2f}", flush=True)
    with open("results/fixed_premium_test150.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=test_rows[0].keys()); w.writeheader(); w.writerows(test_rows)
