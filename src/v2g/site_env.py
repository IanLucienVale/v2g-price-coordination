"""V2G charging site with an enforced grid-connection limit, built on EV2Gym 2.0.0.

One port per charging station. Controllers give a *target battery-side power*
(kW, + charge / - discharge) for every port. The wrapper

1. clips each target to what the EV can physically do this step (energy model),
2. projects the site total into [lower_t, upper_t] (realised capacity),
3. converts targets to charger actions so the simulator reproduces them,
4. steps EV2Gym and returns profit, departure shortfall and the realised power.

The limit is therefore enforced, not just logged (EV2Gym only logs overloads).
"""
from __future__ import annotations

import copy
import datetime as dt
import os
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import yaml

warnings.filterwarnings("ignore", message=".*pkg_resources.*")

from ev2gym.models.ev2gym_env import EV2Gym  # noqa: E402

from .energy_model import action_for_energy, energy_bounds, step_energy  # noqa: E402
from .exogenous import day_prices, site_exogenous  # noqa: E402

DT_H = 0.25  # hours per step
SF_TOL = 0.05  # kWh per EV, for the tolerant shortfall metric


@dataclass
class SiteConfig:
    n_ports: int = 10
    P_kw: float = 50.0            # grid connection limit at the meter (calibrated Day 1)
    load_peak_kw: float = 40.0    # office load peak
    pv_peak_kw: float = 30.0      # rooftop PV size (kWp)
    sigma: float = 1.0            # PV forecast-error scale (0 = perfect forecast)
    lam: float = 100.0            # EUR per kWh of departure shortfall
    start_hour: int = 5
    n_steps: int = 96
    spawn_multiplier: float = 5.0
    scenario: str = "workplace"
    projection: str = "proportional"
    extra: dict = field(default_factory=dict)


def _zero_reward(env, *args, **kwargs):
    return 0.0


def _no_state(env, *args, **kwargs):
    return np.zeros(1)


def weekdays(year: int) -> list[dt.date]:
    d, out = dt.date(year, 1, 1), []
    while d.year == year:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


class SiteEnv:
    def __init__(self, cfg: SiteConfig, workdir: str = "results/_env"):
        import ev2gym

        self.cfg = cfg
        if cfg.P_kw < cfg.load_peak_kw:
            raise ValueError("P_kw must be >= load_peak_kw, otherwise the building alone can exceed the limit")
        pkg = os.path.dirname(ev2gym.__file__)
        base = yaml.safe_load(open(f"{pkg}/example_config_files/V2GProfitPlusLoads.yaml"))
        base.update(
            simulation_length=cfg.n_steps, number_of_charging_stations=cfg.n_ports,
            number_of_ports_per_cs=1, number_of_transformers=1, random_day=False,
            year=2022, month=1, day=3, hour=cfg.start_hour, minute=0,
            scenario=cfg.scenario, spawn_multiplier=cfg.spawn_multiplier,
            v2g_enabled=True, heterogeneous_ev_specs=True, simulate_grid=False,
            ev_specs_file=f"{pkg}/data/ev_specs_v2g_enabled2024.json",
            charging_network_topology="None", discharge_price_factor=1,
        )
        # exogenous load/PV/DR are handled by this wrapper, not by EV2Gym
        base["inflexible_loads"]["include"] = False
        base["solar_power"]["include"] = False
        base["demand_response"]["include"] = False
        base["transformer"]["max_power"] = 1e6  # EV2Gym's own limit is irrelevant here
        os.makedirs(workdir, exist_ok=True)
        self.config_path = os.path.join(workdir, f"ev2gym_{os.getpid()}.yaml")
        yaml.safe_dump(base, open(self.config_path, "w"))
        self.env = EV2Gym(config_file=self.config_path, seed=0, save_replay=False,
                          save_plots=False, reward_function=_zero_reward,
                          state_function=_no_state, lightweight_plots=True)
        self.cs = self.env.charging_stations

    # ------------------------------------------------------------------ reset
    def reset(self, date: dt.date, seed: int):
        c = self.cfg
        self.date, self.seed = date, seed
        self.env.sim_starting_date = dt.datetime(date.year, date.month, date.day, c.start_hour, 0)
        self.env.reset(seed=seed)
        self.t = 0
        # EUR/kWh, local time (EV2Gym's own prices are shifted 1-2 h; see exogenous.day_prices)
        self.prices = day_prices(date, c.start_hour, c.n_steps)
        self.exo = site_exogenous(date, c.start_hour, c.n_steps, c.P_kw,
                                  c.load_peak_kw, c.pv_peak_kw, c.sigma)
        self.log = {k: np.zeros(c.n_steps) for k in
                    ("ev_power", "target_power", "profit", "shortfall", "curtailed_kwh",
                     "upper", "lower", "n_connected")}
        self.departed = []  # (ev, shortfall_kwh)
        return self.observe()

    # ---------------------------------------------------------------- observe
    def connected(self):
        """List of (port, ev) currently connected."""
        return [(i, cs.evs_connected[0]) for i, cs in enumerate(self.cs)
                if cs.evs_connected[0] is not None]

    def observe(self) -> dict:
        t, c = self.t, self.cfg
        evs = []
        for port, ev in self.connected():
            lo, hi = energy_bounds(ev, self.cs[port])
            evs.append(dict(
                port=port, energy=ev.current_capacity, capacity=ev.battery_capacity,
                desired=ev.desired_capacity, min_energy=ev.min_battery_capacity,
                steps_left=ev.time_of_departure - t + 1,  # actions remaining incl. this one
                max_charge_kwh=hi, max_discharge_kwh=-lo,
                rate_kwh=step_energy(ev, 1.0, self.cs[port]) if ev.current_capacity < ev.battery_capacity else 0.0,
            ))
        return dict(
            t=t, n_steps=c.n_steps, prices=self.prices, evs=evs,
            upper_now=self.exo["upper"][t], lower_now=self.exo["lower"][t],
            upper_forecast=self.exo["upper_forecast"], lower_forecast=self.exo["lower_forecast"],
            date=self.date,
        )

    # -------------------------------------------------------------- projection
    def _project(self, e: np.ndarray, lo: np.ndarray, hi: np.ndarray, up: float, low: float) -> np.ndarray:
        """Project per-port energies (kWh) so that sum lies in [low, up] * DT_H."""
        e = np.clip(e, lo, hi)
        U, L = up * DT_H, low * DT_H
        tot = e.sum()
        if tot > U:
            pos = np.clip(e, 0, None)
            excess = tot - U
            if pos.sum() > 1e-12:
                e = e - pos * min(1.0, excess / pos.sum())
        elif tot < L:
            neg = np.clip(e, None, 0)
            deficit = L - tot
            if neg.sum() < -1e-12:
                e = e - neg * min(1.0, deficit / -neg.sum())
        return e

    # -------------------------------------------------------------------- step
    def step(self, target_kw: dict[int, float] | np.ndarray):
        """target_kw: {port: kW} or an array over all ports. Returns (obs, info)."""
        c, t = self.cfg, self.t
        n = c.n_ports
        tgt = np.zeros(n)
        if isinstance(target_kw, dict):
            for p, v in target_kw.items():
                tgt[p] = v
        else:
            tgt[:] = np.asarray(target_kw, dtype=float)
        lo, hi = np.zeros(n), np.zeros(n)
        conn = dict(self.connected())
        for p, ev in conn.items():
            lo[p], hi[p] = energy_bounds(ev, self.cs[p])
        want = np.where([p in conn for p in range(n)], tgt * DT_H, 0.0)
        up, low = self.exo["upper"][t], self.exo["lower"][t]
        e = self._project(want, lo, hi, up, low)

        # Convert to actions. Actions undershoot |target| slightly (efficiency steps,
        # rounding); an undershot discharge can push the sum above `up`, an undershot
        # charge below `low`. Re-check with the exact energy model and correct.
        e_proj = e.copy()
        U, Lo = up * DT_H, low * DT_H
        actions, real = np.zeros(n), np.zeros(n)
        for _ in range(10):
            for p, ev in conn.items():
                actions[p] = action_for_energy(ev, e[p], self.cs[p])
                real[p] = step_energy(ev, actions[p], self.cs[p])
            s = real.sum()
            if s > U + 1e-9:
                pos = np.clip(real, 0, None)
                e = real - pos * min(1.0, (s - U + 1e-7) / max(pos.sum(), 1e-12))
            elif s < Lo - 1e-9:
                neg = np.clip(real, None, 0)
                e = real - neg * min(1.0, (Lo - s + 1e-7) / max(-neg.sum(), 1e-12))
            else:
                break

        before = {p: ev.current_capacity for p, ev in conn.items()}
        _, _, done, _, _ = self.env.step(actions)
        # realised battery-side energy per port (EV2Gym's current_energy, before its 0.01 kWh ceil)
        realised = np.zeros(n)
        for p, ev in conn.items():
            realised[p] = ev.current_energy
        profit = float(-(self.prices[t] * realised).sum())
        shortfall = 0.0
        for ev in self.env.departing_evs:
            s_i = max(0.0, ev.desired_capacity - ev.current_capacity)
            shortfall += s_i
            self.departed.append((ev, s_i))

        L = self.log
        L["ev_power"][t] = realised.sum() / DT_H
        L["target_power"][t] = want.sum() / DT_H
        L["profit"][t] = profit
        L["shortfall"][t] = shortfall
        # energy removed by the site-limit projection (not by the EVs' own physical limits)
        L["curtailed_kwh"][t] = float(np.abs(np.clip(want, lo, hi) - e_proj).sum())
        L["upper"][t], L["lower"][t] = up, low
        L["n_connected"][t] = len(conn)
        self.t += 1
        info = dict(profit=profit, shortfall=shortfall, reward=profit - c.lam * shortfall,
                    realised_kwh=realised, predicted_kwh=real, done=self.t >= c.n_steps)
        return (self.observe() if self.t < c.n_steps else None), info

    # ----------------------------------------------------------------- summary
    def summary(self) -> dict:
        L, c = self.log, self.cfg
        evs = self.env.EVs
        requested = sum(max(0.0, ev.desired_capacity - ev.battery_capacity_at_arrival) for ev in evs)
        sf = float(L["shortfall"].sum())
        over = np.maximum(L["ev_power"] - L["upper"], 0) + np.maximum(L["lower"] - L["ev_power"], 0)
        return dict(
            date=str(self.date), seed=self.seed, n_ev=len(evs), requested_kwh=requested,
            profit=float(L["profit"].sum()), shortfall_kwh=sf,
            reward=float(L["profit"].sum() - c.lam * sf),
            # shortfall ignoring the first SF_TOL kWh per EV (taper/rounding artefacts)
            shortfall_tol_kwh=float(sum(max(0.0, s_i - SF_TOL) for _, s_i in self.departed)),
            reward_tol=float(L["profit"].sum() - c.lam * sum(max(0.0, s_i - SF_TOL) for _, s_i in self.departed)),
            unmet_pct=100 * sf / requested if requested > 0 else 0.0,
            curtailed_kwh=float(L["curtailed_kwh"].sum()),
            max_overload_kw=float(over.max()), peak_ev_kw=float(L["ev_power"].max()),
        )

    def config_dict(self) -> dict:
        return asdict(self.cfg)
