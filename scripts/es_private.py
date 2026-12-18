"""Is RL needed? A linear state-dependent pricing rule on the same aggregate features, tuned by CMA-ES.

Policy: u = W f + b on the 17 aggregate features (features_agg), mapped by action_to_private to
(a_now, kappa), exactly as the PPO coordinator. theta = 0 is the delay rule kappa = 0.2.
Each generation evaluates all candidates on the same fresh training days (common random numbers).
Every --val-every generations the CMA mean is scored on the 48 validation days; the best is tested
on the 150 held-out days. Output: results/es/private_sigma{s}_seed{seed}/.

Usage: python scripts/es_private.py --seed 0 --gens 30
"""
import os, sys, csv, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np

_W = {}


def _init(sigma, P):
    import warnings; warnings.filterwarnings("ignore")
    from v2g.site_env import SiteConfig, SiteEnv
    _W["site"] = SiteEnv(SiteConfig(P_kw=P, sigma=sigma), workdir=f"results/_env/{os.getpid()}")


def episode(task):
    from v2g.coordinator import features_agg, action_to_private, N_FEATURES_AGG
    from v2g.decentral import DecentralPolicy, PrivatePrice
    from v2g.policies import run_day
    theta, (date, seed) = task
    W = np.asarray(theta[:2 * N_FEATURES_AGG]).reshape(2, N_FEATURES_AGG); b = np.asarray(theta[2 * N_FEATURES_AGG:])
    acts = []

    def ctl(obs, site):
        a = action_to_private(W @ features_agg(obs, site) + b); acts.append(a); return a
    r = run_day(_W["site"], DecentralPolicy(PrivatePrice(ctl), "es_linear"), date, seed)
    return dict(date=str(date), reward=r["reward"], shortfall_kwh=r["shortfall_kwh"], curtailed_kwh=r["curtailed_kwh"],
                mean_a0=float(np.mean([a[0] for a in acts])) if acts else 0.0,
                mean_a1=float(np.mean([a[1] for a in acts])) if acts else 0.0)


def main():
    import cma
    from train_coordinator import split_days
    from v2g.coordinator import N_FEATURES_AGG
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--P", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--days-per-gen", type=int, default=16)
    ap.add_argument("--sigma0", type=float, default=0.3, help="initial CMA step size")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = f"results/es/private_sigma{args.sigma:g}_seed{args.seed}{('_' + args.tag) if args.tag else ''}"
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(f"{out}/config.json", "w"), indent=1)
    train_pool, val, test = split_days()
    rng = np.random.default_rng(10_000 + args.seed)
    dim = 2 * N_FEATURES_AGG + 2
    es = cma.CMAEvolutionStrategy(np.zeros(dim), args.sigma0,
                                  dict(popsize=args.popsize, seed=args.seed + 1, verbose=-9))
    hist, best, best_theta, t0 = [], -np.inf, np.zeros(dim), time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.sigma, args.P)) as pool:
        def score(theta, days):
            return pool.map(episode, [(list(theta), d) for d in days])

        for g in range(args.gens + 1):
            if g % args.val_every == 0:
                m = es.mean.copy()
                v = float(np.mean([r["reward"] for r in score(m, val)]))
                if v > best:
                    best, best_theta = v, m
                    np.save(f"{out}/best_theta.npy", m)
                hist.append(dict(gen=g, val_reward=v, step=es.sigma))
                print(f"[val] gen {g:3d} reward {v:9.2f}  step {es.sigma:.3f}  ({time.time()-t0:.0f}s)", flush=True)
            if g == args.gens:
                break
            days = [(train_pool[i], int(s)) for i, s in zip(rng.integers(len(train_pool), size=args.days_per_gen),
                                                             rng.integers(1e6, size=args.days_per_gen))]
            X = es.ask()
            res = pool.map(episode, [(list(x), d) for x in X for d in days])
            n = len(days)
            fit = [-float(np.mean([r["reward"] for r in res[i * n:(i + 1) * n]])) for i in range(len(X))]
            es.tell(X, fit)
            hist.append(dict(gen=g, train_best=-min(fit), train_median=-float(np.median(fit)), step=es.sigma))
            print(f"gen {g:3d} train best {-min(fit):9.2f} median {-np.median(fit):9.2f}  ({time.time()-t0:.0f}s)", flush=True)
        keys = sorted({k for h in hist for k in h})
        with open(f"{out}/history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(hist)
        rows = score(best_theta, test)
        with open(f"{out}/test150.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["sigma", "seed", *rows[0].keys()]); w.writeheader()
            w.writerows([dict(sigma=args.sigma, seed=args.seed, **r) for r in rows])
        print(f"[test] mean reward {np.mean([r['reward'] for r in rows]):.2f} over {len(rows)} days "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
