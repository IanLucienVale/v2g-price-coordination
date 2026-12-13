"""Probe EV2Gym 2.0.0: charging taper, workplace EV demand, PV/load scale. Day-0 calibration only."""
import os, warnings, math, copy
warnings.filterwarnings("ignore")
import numpy as np, yaml, ev2gym
from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible

PKG = os.path.dirname(ev2gym.__file__)
cfg = yaml.safe_load(open(f"{PKG}/example_config_files/V2GProfitPlusLoads.yaml"))
cfg.update(number_of_charging_stations=10, random_day=False, year=2022, month=6, day=15,
           simulation_length=112, spawn_multiplier=5,
           ev_specs_file=f"{PKG}/data/ev_specs_v2g_enabled2024.json")
cfg["inflexible_loads"]["include"] = False
cfg["solar_power"]["include"] = False
cfg["demand_response"]["include"] = False
os.makedirs("results/probe", exist_ok=True)
path = "results/probe/probe_config.yaml"; yaml.safe_dump(cfg, open(path, "w"))

# 1) taper: charge one EV at full rate from 50% and watch energy per step
env = EV2Gym(config_file=path, seed=1, save_replay=False, save_plots=False)
ev = copy.deepcopy(env.EVs_profiles[0]); ev.reset()
ev.current_capacity = 0.5 * ev.battery_capacity
cs = env.charging_stations[0]
print(f"EV cap {ev.battery_capacity} kWh, max {ev.max_ac_charge_power} kW, transition_soc {ev.transition_soc}, mult {ev.transition_soc_multiplier}, desired {ev.desired_capacity}")
traj = []
for k in range(40):
    e, _ = ev.step(cs.max_charge_current, cs.voltage, phases=cs.phases)
    traj.append((round(ev.get_soc(), 4), round(e, 3)))
print("SOC, kWh/step:", traj[::3])
print("gap to desired after 40 steps (10 h): %.3f kWh" % (ev.desired_capacity - ev.current_capacity))

# 2) EV demand and AFAP peak over 20 weekdays
rows = []
for seed in range(20):
    env = EV2Gym(config_file=path, seed=seed, save_replay=False, save_plots=False)
    agent = ChargeAsFastAsPossible(); done = False; sf = 0
    while not done:
        _, r, done, _, stats = env.step(agent.get_action(env))
    evs = env.EVs
    req = sum(e.desired_capacity - e.battery_capacity_at_arrival for e in evs)
    unmet = sum(max(0, e.desired_capacity - e.current_capacity) for e in evs)
    p = np.array(env.current_power_usage)
    rows.append((len(evs), req, unmet, p.max(), np.mean(p[p > 0]) if (p > 0).any() else 0,
                 np.mean([(e.time_of_departure - e.time_of_arrival) / 4 for e in evs])))
a = np.array(rows)
print("per day: nEV %.1f | requested %.1f kWh | AFAP unmet %.2f kWh | AFAP peak %.1f kW | mean>0 power %.1f kW | stay %.1f h" % tuple(a.mean(0)))
print("AFAP peak kW quantiles 10/50/90:", np.percentile(a[:, 3], [10, 50, 90]).round(1))

# 3) raw PV and load scale (as EV2Gym would scale them to a 100 kW transformer)
cfg2 = copy.deepcopy(cfg); cfg2["inflexible_loads"]["include"] = True; cfg2["solar_power"]["include"] = True
path2 = "results/probe/probe_config_loads.yaml"; yaml.safe_dump(cfg2, open(path2, "w"))
env = EV2Gym(config_file=path2, seed=0, save_replay=False, save_plots=False)
tr = env.transformers[0]
print("EV2Gym-scaled load kW (min/mean/max):", tr.inflexible_load.min().round(1), tr.inflexible_load.mean().round(1), tr.inflexible_load.max().round(1))
print("EV2Gym-scaled PV kW (min/mean/max):", tr.solar_power.min().round(1), tr.solar_power.mean().round(1), tr.solar_power.max().round(1))
print("load forecast/actual ratio (mean):", np.nanmean(tr.inflexible_load_forecast[tr.inflexible_load > 1] / tr.inflexible_load[tr.inflexible_load > 1]).round(2))
