# Learning to Price Grid-Constrained EV Charging

How should a workplace charging site with a hard grid-connection limit coordinate electric vehicles when solar supply is uncertain, arrivals are unknown, and drivers optimize for themselves?

This repository studies **price-based coordination**. The operator posts an internal steering price μ (never charged to drivers) on top of the energy tariff. It compares the following against a clairvoyant linear-programming bound on held-out days:
- model-predictive control (MPC);
- simple pricing rules;
- a coordinator trained with PPO, implemented from scratch.

> Status: ongoing independent research, extended from a course project in Reinforcement Learning (Columbia ORCS 4529, Fall 2026). Results are preliminary and not peer reviewed. The full research log, including negative results, is in [`LOG.md`](LOG.md).

## Setting

- **Simulator:** [EV2Gym](https://github.com/StavrosOrf/EV2Gym) 2.0.0 workplace scenario.
  - 10 ports, one day of 96 steps × 15 min starting 05:00, V2G-capable EVs.
  - Office load, 30 kWp PV, Dutch day-ahead prices.
  - The site connection is limited to **P = 50 kW**. EV2Gym only logs transformer overload; this wrapper *enforces* the limit by projection (verified: 0 kW violation).
- **Uncertainty:**
  - PV realisation = forecast + σ · (actual − forecast); σ = 1 is a seasonal-average forecast.
  - EV arrivals, stays and energy demand are unknown in advance.
- **Objective:** energy cost plus a penalty of λ = 100 EUR/kWh for energy not delivered by departure.
- **Benchmark:** a clairvoyant LP that knows all arrivals and PV gives an upper bound. Every policy is reported as its *gap to the bound* (EUR/day, lower is better).
- **Evaluation protocol:**
  - 2022 weekdays are used for training and tuning (48 fixed validation days).
  - **150 held-out 2023 weekdays** are used for testing.
  - All policies see identical EVs and PV on each day.
  - Comparisons are paired, with 95% bootstrap CIs.

## Main results

All numbers are on 150 held-out test days, σ = 1 unless stated.

**1. Treating forecasts as truth is fragile.**
- Certainty-equivalent MPC loses 275–792 EUR/day to the bound as σ goes from 0 to 1.5.
- Robust MPC with tuned headroom loses 47–71 EUR/day.
- The loss is concentrated in a few "crunch" days with many EVs and low PV.

![Gap to clairvoyant bound vs PV forecast error](results/fig1_gap_vs_sigma.png)

**2. Centralized control: one price parameter is (almost) enough.**
- An MPC that adds a single tuned delay premium (μ grows linearly with how far in the future a step is) comes within **7.7 EUR/day** of the bound.
- This beats robust MPC by **39.0 EUR/day [9, 80]**.
- The premium substitutes for foresight. Knowing future arrivals is worth 445 EUR/day without it and 0.4 EUR/day with it.
- A PPO-trained state-dependent premium ties with the constant one (−0.1 [−0.3, 0.1]). With a centralized controller there is no headroom left for learning.

**3. Decentralized coordination needs convex responses and capped prices.**
- In this setting each EV solves its own LP against tariff + μ and does not know the site limit; the site curtails any excess.
- With linear EV costs, EVs herd into the same slots. Even clairvoyant duals lose heavily (324 EUR/day).
- Adding a small convex battery-wear cost and capping the posted price at 5 EUR/kWh makes forecast dual prices work.

| price rule | information used | gap (EUR/day) |
|---|---|---|
| no coordination (EVs act selfishly) | – | 894.8 |
| clairvoyant LP duals, uncapped | perfect foresight | 324 |
| forecast duals, uncapped | full state | 124.4 |
| best delay premium (κ = 0.2) | none | 106.9 |
| forecast duals, capped | full state | **42.1** |
| centralized MPC + premium (for reference) | full state, direct control | 7.7 |

**4. Learning to price from aggregate signals only.**
- The coordinator observes only aggregate, privacy-preserving signals: occupancy, recent curtailment, shortfall, forecast headroom and prices.
- It posts a current-step surcharge and a delay premium.
- A hand-designed congestion-feedback rule is catastrophic (2,452 EUR/day): it pushes EVs into a later herd.
- No constant (surcharge, premium) pair beats the delay rule.
- The PPO coordinator beats the delay rule on test in every seed:

| seed | gap (EUR/day) | vs. best constant rule (95% CI) | share of the info-free → full-information gap recovered |
|---|---|---|---|
| 0 | 68.4 | +38.5 [10.7, 73.4] | 59% |
| 1 | 79.4 | +27.5 [9.2, 50.2] | 42% |
| 2 | 88.5 | +18.3 [4.0, 37.1] | 28% |
| mean | 78.8 | +28.1 [8.6, 52.8] | 43% |

- **Caveat:** PPO training is unstable. Validation reward collapses late in every seed, so the reported policies are the best validation checkpoints (early stopping). Stabilising training is open work.

## Repository layout

```
src/v2g/
  site_env.py      EV2Gym wrapper: enforced site limit, exact energy model, logging
  energy_model.py  exact replica of EV2Gym's EV charging step (incl. taper and efficiency)
  exogenous.py     PV forecast/realisation model, office load, day-ahead prices
  lp.py            clairvoyant LP bound (HiGHS)
  policies.py      charge-immediately, MPC, robust MPC, run_day()
  coordinator.py   features and action maps for price coordinators; price-coordinated MPC
  decentral.py     per-EV LP response with convex wear cost; decentralized price rules
  ppo.py           PPO from scratch (GAE, clipping, observation/reward normalisation)
scripts/           experiments (each has a docstring describing what it runs and writes)
tests/             energy model, enforced limit, LP bound, price alignment
results/           CSVs, figures, statistics, trained checkpoints and training logs
LOG.md             dated research log with all results, including failed attempts
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt && pip install -e .
pytest                                             # 6 tests, ~10 s

export OMP_NUM_THREADS=1
python scripts/ppo_pendulum.py 0                          # PPO sanity check on Pendulum-v1
python scripts/sigma_sweep.py --n-test 150 --out results/sigma_sweep_test150.csv
python scripts/fig1.py                                    # Figure 1
python scripts/fixed_premium.py                           # centralized constant premium
python scripts/screen_decentral.py                        # decentralized price rules
python scripts/private_baselines.py 4                     # feedback rule (aggregate info)
python scripts/private_constant.py 4                      # constant (surcharge, premium) grid
python scripts/train_coordinator.py --arch private --sigma 1.0 --seed 0 \
       --iters 120 --init-log-std -0.7                    # PPO coordinator, ~1.7 h on 4 cores
```

Scripts run multiprocess (`--workers`, default 4) and write incrementally to `results/`. The full σ sweep takes several hours on a laptop.

## License

MIT, see [LICENSE](LICENSE). EV2Gym and its bundled data are used as a dependency under their own license and are not redistributed here.
