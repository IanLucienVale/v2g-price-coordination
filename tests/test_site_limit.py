"""W1 acceptance: the site limit is never exceeded (>= 1000 random-policy steps)."""
import numpy as np
from v2g.site_env import SiteConfig, SiteEnv, weekdays


def test_limit_never_exceeded_random_policy():
    rng = np.random.default_rng(2)
    days = weekdays(2022)
    steps, worst, worst_pred = 0, 0.0, 0.0
    for sigma, P in [(0.0, 60.0), (1.0, 45.0), (2.0, 40.0)]:
        env = SiteEnv(SiteConfig(n_ports=10, sigma=sigma, P_kw=P))
        for ep in range(4):
            env.reset(days[rng.integers(len(days))], seed=int(rng.integers(1e6)))
            while env.t < env.cfg.n_steps:
                t = env.t
                obs, info = env.step(rng.uniform(-22, 22, env.cfg.n_ports))
                p = info["realised_kwh"].sum() / 0.25
                worst = max(worst, p - env.exo["upper"][t], env.exo["lower"][t] - p)
                worst_pred = max(worst_pred, np.abs(info["realised_kwh"] - info["predicted_kwh"]).max())
                steps += 1
    assert steps >= 1000
    assert worst <= 1e-6, worst
    assert worst_pred < 0.01, worst_pred
