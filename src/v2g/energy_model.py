"""Exact replica of EV2Gym 2.0.0's per-step battery update, as pure functions.

Used to (a) predict the battery-side energy a command will produce before it is
sent, so the site limit can be enforced exactly, and (b) invert a target power
into a charger action. Tested against `EV.step` in tests/test_energy_model.py.

Conventions (EV2Gym's own): energies are battery-side kWh per step, positive =
charging. EV2Gym bills and meters this battery-side energy, so it is also the
site's metered energy in this project.
"""
from __future__ import annotations

import math

import numpy as np


def _eff(table, amps: float, discharge: bool) -> float:
    if isinstance(table, dict):
        key = np.abs(np.round(amps)) if discharge else np.round(amps)
        return table.get(key, 1) / 100
    return table


def action_to_amps(action: float, cs) -> float:
    """Charger-side conversion done in EV_Charger.step for one port."""
    # EV_Charger.step rounds an np.float64 element; numpy's __round__ can differ
    # from Python's in the last bit, which matters at efficiency-table jumps.
    action = round(np.float64(action), 5)
    if action > 0:
        amps = action * cs.max_charge_current
        if amps < cs.min_charge_current - 0.01:
            amps = 0.0
        return amps
    if action < 0:
        amps = action * abs(cs.max_discharge_current)
        if amps > cs.min_discharge_current - 0.01:
            amps = cs.min_discharge_current
        return amps
    return 0.0


def step_energy(ev, action: float, cs, timescale: int = 15) -> float:
    """Battery-side kWh that `ev` would exchange this step under `action` in [-1, 1].

    Does not modify `ev`. Mirrors EV.step -> EV._charge / EV._discharge.
    """
    amps = action_to_amps(action, cs)
    voltage, phases = cs.voltage, cs.phases
    if amps > 0 and amps < ev.min_ac_charge_power * 1000 / (voltage * math.sqrt(phases)):
        amps = 0
    elif amps < 0 and amps > ev.min_discharge_power * 1000 / (voltage * math.sqrt(phases)):
        amps = 0
    if amps == 0:
        return 0.0
    phases = min(phases, ev.ev_phases)
    v = voltage * math.sqrt(phases)
    soc = ev.current_capacity / ev.battery_capacity
    cap = ev.battery_capacity
    period = timescale

    if amps > 0:
        eff = _eff(ev.charge_efficiency, amps, discharge=False)
        pilot_dsoc = eff * amps * v / 1000 / cap / (60 / period)
        max_dsoc = eff * ev.max_ac_charge_power / cap / (60 / period)
        if pilot_dsoc > max_dsoc:
            pilot_dsoc = max_dsoc
        if ev.transition_soc == 1:
            curr = min(pilot_dsoc + soc, 1)
        else:
            pts = ev.transition_soc + (pilot_dsoc - max_dsoc) / max_dsoc * (ev.transition_soc - 1)
            m = ev.transition_soc_multiplier
            if soc < pts:
                if 1 <= (pts - soc) / pilot_dsoc:
                    new = pilot_dsoc + soc
                else:
                    new = 1 + np.exp(m * (pilot_dsoc + soc - pts) / (pts - 1)) * (pts - 1)
            else:
                new = 1 + np.exp(m * pilot_dsoc / (pts - 1)) * (soc - 1)
            lim = min(pilot_dsoc, max_dsoc)
            curr = lim + soc if new - soc > lim else new
        return float((curr - soc) * cap)

    # discharge (EV2Gym chooses the branch by the type of charge_efficiency)
    given_power = amps * v / 1000
    if abs(given_power) > abs(ev.max_discharge_power):
        given_power = ev.max_discharge_power
    if isinstance(ev.charge_efficiency, dict):
        eff = ev.discharge_efficiency.get(np.abs(np.round(amps)), 1) / 100
    else:
        eff = ev.discharge_efficiency
    e = given_power * eff * timescale / 60
    if ev.current_capacity + e < ev.min_battery_capacity:
        if ev.current_capacity > ev.min_battery_capacity:
            return float(-(ev.current_capacity - ev.min_battery_capacity))
        return 0.0
    return float(e)


def energy_bounds(ev, cs, timescale: int = 15) -> tuple[float, float]:
    """(most negative, most positive) battery-side kWh achievable this step."""
    return step_energy(ev, -1.0, cs, timescale), step_energy(ev, 1.0, cs, timescale)


def action_for_energy(ev, target_kwh: float, cs, timescale: int = 15, iters: int = 50) -> float:
    """Largest-magnitude action whose energy does not exceed |target| (same sign).

    Energy is nondecreasing in |action| for EV2Gym's efficiency tables, so
    bisection is valid. Returning an action that undershoots keeps the site
    limit satisfied; the undershoot is at most one efficiency/rounding step.
    """
    if abs(target_kwh) < 1e-9:
        return 0.0
    sign = 1.0 if target_kwh > 0 else -1.0
    full = step_energy(ev, sign, cs, timescale)
    if abs(full) <= abs(target_kwh) + 1e-12:
        return sign
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if abs(step_energy(ev, sign * mid, cs, timescale)) <= abs(target_kwh) + 1e-12:
            lo = mid
        else:
            hi = mid
    # step_energy applies the charger's 5-decimal rounding itself, so `lo` is
    # already checked exactly as the simulator will execute it.
    return sign * lo
