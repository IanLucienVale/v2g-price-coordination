"""Building load, on-site PV and the resulting EV capacity, with a forecast-noise knob.

PV: EV2Gym ships one year (2019) of hourly Dutch PV output per kWp
(`pv_netherlands.csv`, local time). A day is indexed by calendar date only.

* actual A_t    = that calendar day's PV profile (interpolated to 15 min)
* forecast F_t  = mean profile of the +-7 surrounding calendar days (excluding the day)
* realised S_t  = pv_peak * max(0, F_t + sigma * (A_t - F_t))

sigma = 0 means a perfect forecast, sigma = 1 the real day-to-day error, and
sigma > 1 an amplified error. Errors keep the real temporal correlation
(a cloudy day is low all day), unlike EV2Gym's i.i.d. per-step noise.

Building load: a deterministic, stylised office profile, known to the controller
(version 1; load uncertainty is a later extension).
"""
from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache

import numpy as np
import pandas as pd

STEP_MIN = 15


@lru_cache(maxsize=1)
def _pv_table() -> pd.DataFrame:
    import ev2gym

    path = os.path.join(os.path.dirname(ev2gym.__file__), "data", "pv_netherlands.csv")
    df = pd.read_csv(path)
    df["local_time"] = pd.to_datetime(df["local_time"])
    df = df.set_index("local_time")["electricity"].astype(float)
    # local time repeats one hour when DST ends (and skips one when it starts)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    # 15-minute grid by linear interpolation of the hourly values
    idx = pd.date_range(df.index.min(), df.index.max(), freq=f"{STEP_MIN}min")
    s = df.reindex(df.index.union(idx)).interpolate("time").reindex(idx).clip(lower=0)
    return s.to_frame("pv")


def _pv_day(month: int, day: int, start_hour: int, n_steps: int) -> np.ndarray:
    """PV per kWp for n_steps from start_hour on calendar day (month, day) of 2019."""
    s = _pv_table()["pv"]
    start = pd.Timestamp(2019, month, min(day, 28) if month == 2 else day, start_hour)
    idx = pd.date_range(start, periods=n_steps, freq=f"{STEP_MIN}min")
    # a day that runs past 31 Dec wraps to the start of 2019
    idx = pd.DatetimeIndex([t.replace(year=2019) for t in idx])
    return s.reindex(idx).fillna(0.0).to_numpy()


def pv_actual_and_forecast(date: dt.date, start_hour: int, n_steps: int, window: int = 7):
    """(actual, forecast) PV per kWp for the simulated day."""
    actual = _pv_day(date.month, date.day, start_hour, n_steps)
    others = []
    for k in range(-window, window + 1):
        if k == 0:
            continue
        day = min(date.day, 28) if date.month == 2 else date.day
        d = dt.date(2019, date.month, day) + dt.timedelta(days=k)
        others.append(_pv_day(d.month, d.day, start_hour, n_steps))
    return actual, np.mean(others, axis=0)


def office_load_shape(start_hour: int, n_steps: int) -> np.ndarray:
    """Normalised office load (peak 1): base 0.3 at night, ramp 06-09, plateau, ramp 17-20."""
    h = (start_hour + np.arange(n_steps) * STEP_MIN / 60) % 24
    up = np.clip((h - 6) / 3, 0, 1)
    down = np.clip((20 - h) / 3, 0, 1)
    return 0.3 + 0.7 * np.minimum(up, down)


def site_exogenous(date: dt.date, start_hour: int, n_steps: int, P_kw: float,
                   load_peak_kw: float, pv_peak_kw: float, sigma: float) -> dict:
    """Capacity available to EVs, realised and forecast, plus components.

    Grid exchange at the meter is L_t - S_t + EV_t and must lie in [-P, P], so
    EV power must lie in [lower_t, upper_t] = [-P - L_t + S_t, P - L_t + S_t].
    """
    a, f = pv_actual_and_forecast(date, start_hour, n_steps)
    pv_real = pv_peak_kw * np.maximum(0.0, f + sigma * (a - f))
    pv_fcst = pv_peak_kw * f
    load = load_peak_kw * office_load_shape(start_hour, n_steps)
    return {
        "load": load,
        "pv": pv_real,
        "pv_forecast": pv_fcst,
        "upper": P_kw - load + pv_real,
        "lower": -P_kw - load + pv_real,
        "upper_forecast": P_kw - load + pv_fcst,
        "lower_forecast": -P_kw - load + pv_fcst,
    }


@lru_cache(maxsize=1)
def _price_table() -> pd.Series:
    """Dutch day-ahead prices (EUR/MWh) indexed by *local* time.

    EV2Gym 2.0.0 looks prices up by the UTC date/hour but simulates in local
    time, which shifts prices by 1 h (winter) or 2 h (summer). We use the local
    column instead.
    """
    import ev2gym

    path = os.path.join(os.path.dirname(ev2gym.__file__), "data", "Netherlands_day-ahead-2015-2024.csv")
    df = pd.read_csv(path).dropna(subset=["Datetime (Local)"])
    # The file switches format: ISO "YYYY-MM-DD HH:MM:SS" up to 2023-10-01, then
    # day-first "DD/MM/YYYY HH:MM" from 2023-01-01 to 2025-01 (the two parts overlap).
    # EV2Gym parses month-first, so its prices are wrong from Oct 2023 for days <= 12.
    raw = df["Datetime (Local)"]
    iso = raw.str.len() == 19
    when = pd.Series(pd.NaT, index=df.index)
    when[iso] = pd.to_datetime(raw[iso], format="%Y-%m-%d %H:%M:%S")
    when[~iso] = pd.to_datetime(raw[~iso], format="%d/%m/%Y %H:%M")
    s = pd.Series(df["Price (EUR/MWhe)"].astype(float).to_numpy(), index=pd.DatetimeIndex(when))
    s = s[~s.index.duplicated(keep="first")].sort_index()  # DST end repeats an hour; overlap keeps ISO
    return s


def day_prices(date: dt.date, start_hour: int, n_steps: int) -> np.ndarray:
    """EUR/kWh for each 15-min step; each hourly price applies to its four quarters."""
    s = _price_table()
    start = pd.Timestamp(date.year, date.month, date.day, start_hour)
    hours = pd.date_range(start, periods=n_steps, freq=f"{STEP_MIN}min").floor("h")
    vals = s.reindex(hours)
    if vals.isna().any():  # DST start skips an hour: carry the previous hour forward
        vals = vals.ffill().bfill()
    return vals.to_numpy() / 1000.0
