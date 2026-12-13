"""W1 acceptance: the energy model reproduces EV.step (max error < 0.01 kWh on >= 500 cases)."""
import datetime as dt
import numpy as np
from v2g.site_env import SiteConfig, SiteEnv, weekdays
from v2g.energy_model import step_energy, action_for_energy


def test_energy_model_matches_simulator():
    rng = np.random.default_rng(0)
    env = SiteEnv(SiteConfig(n_ports=10))
    days = weekdays(2022)
    errs = []
    for ep in range(6):
        env.reset(days[rng.integers(len(days))], seed=int(rng.integers(1e6)))
        raw = env.env
        for t in range(env.cfg.n_steps):
            conn = env.connected()
            acts = np.zeros(env.cfg.n_ports)
            # mix of full, partial, tiny and zero commands in both directions
            for p, _ in conn:
                acts[p] = rng.choice([rng.uniform(-1, 1), 1.0, -1.0, rng.uniform(-0.05, 0.05), 0.0])
            pred = {p: step_energy(ev, acts[p], env.cs[p]) for p, ev in conn}
            raw.step(acts.copy())
            env.t += 1
            for p, ev in conn:
                errs.append(abs(ev.current_energy - pred[p]))
    errs = np.array(errs)
    assert len(errs) >= 500, len(errs)
    assert errs.max() < 0.01, errs.max()


def test_action_inverse_never_overshoots():
    rng = np.random.default_rng(1)
    env = SiteEnv(SiteConfig(n_ports=10))
    env.reset(dt.date(2022, 3, 15), seed=3)
    n = 0
    while n < 200 and env.t < env.cfg.n_steps:
        for p, ev in env.connected():
            target = rng.uniform(-3, 3)
            a = action_for_energy(ev, target, env.cs[p])
            e = step_energy(ev, a, env.cs[p])
            assert np.sign(e) * np.sign(target) >= 0
            assert abs(e) <= abs(target) + 1e-9
            n += 1
        env.step(np.zeros(env.cfg.n_ports))
    assert n >= 100
