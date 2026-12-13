"""Replay an LP plan in the simulator by tracking its planned energy trajectory."""
from __future__ import annotations

import numpy as np

DT_H = 0.25


def replay_plan(site, evs, plan) -> dict:
    """Run one day: each connected EV is asked for plan[t+1] - current energy.

    `site` must already be reset to the day the plan was solved for.
    """
    key = {(ev.port, ev.a): i for i, ev in enumerate(evs)}
    obs = site.observe()
    while obs is not None:
        t = obs["t"]
        tgt = {}
        for e in obs["evs"]:
            ev = site.cs[e["port"]].evs_connected[0]
            i = key[(e["port"], ev.time_of_arrival)]
            tgt[e["port"]] = (plan[i][t + 1] - ev.current_capacity) / DT_H
        obs, _ = site.step(tgt)
    return site.summary()
