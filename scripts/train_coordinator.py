"""Train the price coordinator (hedging premium on top of MPC) with from-scratch PPO.

Data split (no overlap):
  * training episodes: random 2022 weekdays, random EV seeds, excluding validation days
  * validation (checkpoint selection): the 16 sigma_sweep training days (2022)
  * test: the 150 held-out 2023 days of sigma_sweep_test150 (same dates and EV seeds)
Decision steps are steps with at least one EV connected; reward from skipped steps
is added to the previous decision. Rewards are the environment's own
(profit - lambda * shortfall), unshaped.

Usage: python scripts/train_coordinator.py --sigma 1.0 --seed 0 [--iters 150]
"""
import os, sys, csv, time, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np

_W = {}


def _init(sigma, P):
    import warnings; warnings.filterwarnings("ignore")
    import torch; torch.set_num_threads(1)
    from v2g.site_env import SiteConfig, SiteEnv
    _W["site"] = SiteEnv(SiteConfig(P_kw=P, sigma=sigma), workdir=f"results/_env/{os.getpid()}")


def episode(args):
    """Run one day with the given policy weights. Returns (trajectory, summary)."""
    from v2g.ppo import PPO, PPOConfig
    from v2g.coordinator import PriceCoordinatedMPC, features, action_to_price, action_to_decentral, N_FEATURES, ACT_DIM
    from v2g.coordinator import features_agg, action_to_private, N_FEATURES_AGG
    from v2g.decentral import DecentralPolicy, LearnedDualPrice, PrivatePrice
    state, (date, seed), deterministic, ppo_seed, arch = args
    if "agent" not in _W:
        _W["agent"] = PPO(N_FEATURES_AGG if arch == "private" else N_FEATURES, ACT_DIM, PPOConfig(), seed=0)
    agent = _W["agent"]
    agent.load_state_dict(state)
    import zlib
    rng_seed = zlib.crc32(f"{date}|{seed}|{ppo_seed}".encode())  # reproducible across processes
    import torch; torch.manual_seed(rng_seed)
    site = _W["site"]
    tr = dict(obs=[], u=[], logp=[], val=[], rew=[])
    prem = []

    def premium(obs, site_):
        f = features_agg(obs, site_) if arch == "private" else features(obs, site_)
        u, lp, v = agent.act(f, deterministic=deterministic)
        tr["obs"].append(f); tr["u"].append(u); tr["logp"].append(lp); tr["val"].append(v); tr["rew"].append(0.0)
        a0, a1 = {"central": action_to_price, "decentral": action_to_decentral,
                  "private": action_to_private}[arch](u)
        prem.append((obs["t"], a0, a1))
        return a0, a1

    if arch == "central":   # actions (mu0, kappa) on top of the centralised MPC
        pol = PriceCoordinatedMPC(premium_fn=premium)
    elif arch == "decentral":  # actions (kappa, beta) shaping the dual price; EVs respond individually
        pol = DecentralPolicy(LearnedDualPrice(premium), "rl_decentral")
    else:                   # private information: actions (a_now, kappa) posted directly
        pol = DecentralPolicy(PrivatePrice(premium), "rl_private")
    obs = site.reset(date, seed)
    pol.reset(site)
    pre = 0.0  # reward before the first decision
    while obs is not None:
        obs, info = site.step(pol(obs, site))
        if tr["rew"]:
            tr["rew"][-1] += info["reward"]
        else:
            pre += info["reward"]
    tr["last_val"] = 0.0
    summ = site.summary()
    summ["pre_decision_reward"] = pre
    summ["mean_a0"] = float(np.mean([p[1] for p in prem])) if prem else 0.0   # central: mu0; decentral: kappa
    summ["mean_a1"] = float(np.mean([p[2] for p in prem])) if prem else 0.0   # central: kappa; decentral: beta
    return tr, summ, prem


def split_days():
    from v2g.site_env import weekdays
    rng = np.random.default_rng(2026)  # same draws as scripts/sigma_sweep.py
    tr, te = weekdays(2022), weekdays(2023)
    val = [(tr[i], int(s)) for i, s in zip(rng.choice(len(tr), 16, replace=False), rng.integers(1e6, size=16))]
    rng2 = np.random.default_rng(2027)
    idx = rng2.choice(len(te), 150, replace=False)
    test = [(te[i], int(s)) for i, s in zip(idx, rng2.integers(1e6, size=150))]
    # 32 more validation days (2022, disjoint from the first 16) so checkpoint selection sees crunch days
    rng3 = np.random.default_rng(2028)
    rest = [i for i in range(len(tr)) if tr[i] not in {d for d, _ in val}]
    val += [(tr[i], int(s)) for i, s in zip(rng3.choice(rest, 32, replace=False), rng3.integers(1e6, size=32))]
    val_dates = {d for d, _ in val}
    train_pool = [d for d in tr if d not in val_dates]
    return train_pool, val, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--eps-per-iter", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--P", type=float, default=50.0)
    ap.add_argument("--limit-days", type=int, default=0)
    ap.add_argument("--init-log-std", type=float, default=-1.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--arch", choices=["central", "decentral", "private"], default="central")
    args = ap.parse_args()
    from v2g.ppo import PPO, PPOConfig
    from v2g.coordinator import N_FEATURES, N_FEATURES_AGG, ACT_DIM
    out = f"results/rl/{'' if args.arch == 'central' else args.arch + '_'}sigma{args.sigma:g}_seed{args.seed}{('_' + args.tag) if args.tag else ''}"
    os.makedirs(out, exist_ok=True)
    cfg = PPOConfig(gamma=0.99, lam=0.95, lr=args.lr, epochs=args.epochs, minibatch=128, ent_coef=0.0,
                    target_kl=args.target_kl,
                    init_log_std=-0.5 if args.arch == "central" else args.init_log_std)
    json.dump(dict(vars(args), ppo={k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}),
              open(f"{out}/config.json", "w"), indent=1)
    agent = PPO(N_FEATURES_AGG if args.arch == "private" else N_FEATURES, ACT_DIM, cfg, seed=args.seed)
    train_pool, val, test = split_days()
    if args.limit_days:  # smoke tests only
        val, test = val[:args.limit_days], test[:args.limit_days]
    rng = np.random.default_rng(args.seed)
    hist, best, t0 = [], -np.inf, time.time()
    import torch
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.sigma, args.P)) as pool:
        def run(days, det):
            st = agent.state_dict()
            return pool.map(episode, [(st, dd, det, args.seed, args.arch) for dd in days])

        for it in range(args.iters + 1):
            if it % args.val_every == 0:
                res = run(val, True)
                v = float(np.mean([s["reward"] for _, s, _ in res]))
                row = dict(iter=it, val_reward=v, val_shortfall=float(np.mean([s["shortfall_kwh"] for _, s, _ in res])),
                           val_a0=float(np.mean([s["mean_a0"] for _, s, _ in res])),
                           val_a1=float(np.mean([s["mean_a1"] for _, s, _ in res])))
                if v > best:
                    best = v
                    torch.save(agent.state_dict(), f"{out}/best.pt")
                    row["saved"] = 1
                print(f"[val] iter {it:3d} reward {v:9.2f} sf {row['val_shortfall']:.2f} a0 {row['val_a0']:.3f} "
                      f"a1 {row['val_a1']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
                hist.append(row)
            if it == args.iters:
                break
            days = [(train_pool[i], int(s)) for i, s in zip(rng.integers(len(train_pool), size=args.eps_per_iter),
                                                             rng.integers(1e6, size=args.eps_per_iter))]
            res = run(days, False)
            stats = agent.update([tr for tr, _, _ in res if len(tr["rew"])])
            hist.append(dict(iter=it, train_reward=float(np.mean([s["reward"] for _, s, _ in res])),
                             train_shortfall=float(np.mean([s["shortfall_kwh"] for _, s, _ in res])), **stats))
            if it % 5 == 0:
                print(f"iter {it:3d} train reward {hist[-1]['train_reward']:9.2f} kl {stats['approx_kl']:.4f} "
                      f"log_std {stats['log_std']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
        keys = sorted({k for h in hist for k in h})
        with open(f"{out}/history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(hist)
        # test the selected checkpoint on the 150 held-out days
        agent.load_state_dict(torch.load(f"{out}/best.pt", weights_only=False))
        res = run(test, True)
        with open(f"{out}/test150.csv", "w", newline="") as f:
            rows = [dict(sigma=args.sigma, seed=args.seed, **{k: s[k] for k in ("date", "reward", "reward_tol", "profit",
                         "shortfall_kwh", "shortfall_tol_kwh", "curtailed_kwh", "mean_a0", "mean_a1")}) for _, s, _ in res]
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
        print(f"[test] mean reward {np.mean([r['reward'] for r in rows]):.2f} over {len(rows)} days "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
