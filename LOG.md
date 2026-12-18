# LOG

## 2026-12-08 — Day 0: environment and EV2Gym audit

Setup: conda env at `.venv` (Python 3.11.18), ev2gym 2.0.0, torch 2.15.0, scipy 1.17.1. Probe: `scripts/probe_env.py`.

Findings from reading the ev2gym 2.0.0 source and the probe:

1. **Built-in forecast noise is unusable.** `Transformer.generate_*_forecast` draws forecast ~ N(forecast_mean% x actual, forecast_std% x actual), i.i.d. per step, from the global `np.random`. With the example config the forecast is about 0.3 x actual (measured ratio 0.30). It has no temporal correlation and is not seeded through `tr_rng`. -> Write our own forecast model.
2. **Load and PV data**: one year of residential 15-min load (`residential_loads.csv`, 24 columns) and 2019 hourly NL PV (`pv_netherlands.csv`), indexed by calendar day only. The workplace scenario uses the *residential* load (source has a TODO). EV2Gym scales the load so that its max equals the transformer rating (mean 47.7, max 98.7 kW at 100 kW) and PV to about 0.8 x rating. -> Do our own scaling.
3. **The transformer limit is never enforced**; overload is only logged. Charger-level normalisation only caps the sum of actions per charging station. -> Enforce by projection in our wrapper.
4. **Billing on battery-side energy**: `EV_Charger.step` bills `abs(actual_energy)` (energy after charge efficiency), and site power is computed from it too. Efficiency losses are therefore not paid for. Discharge also uses `isinstance(self.charge_efficiency, dict)` to pick the discharge-efficiency branch. -> Settle the grid-side vs battery-side convention in the energy model (Day 2).
5. **Taper**: two-stage model with transition SOC drawn from U[0.7, 0.9] and multiplier 5; the tail is short. Probe EV: 2.475 kWh/step (9.9 kW battery-side for an 11 kW command) until about 0.88 SOC, then reaches 1.0 within about 3 steps. Charging to 100% is feasible. The pilot LP's 8-9 kWh replay shortfall is probably not explained by the taper alone; check on Day 2.
6. **No minimum charging current** in the v2g spec file (min power 0), so the model is continuous down to 0.
7. **Workplace demand** (10 ports, spawn_multiplier 5, June 2022 weekday, 20 seeds): 7.7 EVs/day, 119 kWh requested, stays of 7.2 h, AFAP peak 45 kW (p10/p50/p90 = 31/45/60), mean power while charging 15.4 kW. AFAP unmet 0.
8. Desired capacity = 100% of battery by default (`ev.desired_capacity: 1`).

## 2026-12-09 — Day 1: site wrapper (W1)

Code: `src/v2g/energy_model.py`, `exogenous.py`, `site_env.py`; tests in `tests/`; calibration in `scripts/calibrate_capacity.py` -> `results/calibration.csv`.

- **Energy model**: exact replica of `EV.step`. Max |predicted - simulated| = **0 kWh** on 3,000+ EV-steps (test requires < 0.01). One subtlety: the charger rounds an `np.float64` action, and numpy's `__round__` differs from Python's in the last bit; at efficiency-table jumps this changed the energy by about 5e-5 kWh until matched.
- **Enforced limit**: EV power must lie in [-P - L_t + S_t, P - L_t + S_t]. Targets are clipped to each EV's physical range, then the sum is projected (proportional scaling of charging or discharging), then converted to actions and re-checked with the exact model. Worst violation over 1,152 random-policy steps (sigma in {0, 1, 2}) = **0 kW**. `pytest`: 3 passed.
- **Config guard**: P must be >= office load peak (the first test run used P = 35 < 40 and failed, correctly).
- **Exogenous**: office load = stylised known profile (peak 40 kW); PV 30 kWp from 2019 NL data; forecast = mean of +-7 surrounding days; realised = forecast + sigma x (actual - forecast).
- **PV forecast error at sigma = 1**: daily energy error std 57% (p10/p90 = -64%/+57%). This is a climatological forecast, so sigma = 1 is pessimistic. A weather-based day-ahead forecast would correspond to some sigma < 1; check the literature before choosing the sigma grid labels.
- **Calibration (AFAP through the enforced limit, 40 days, sigma = 1)**:

| P (kW) | limit binds (% of EV steps) | AFAP shortfall kWh/day (unmet %) | curtailed kWh/day |
|---|---|---|---|
| 45 | 43.9 | 6.59 (5.03) | 134.0 |
| 50 | 28.4 | 1.33 (0.89) | 67.0 |
| 55 | 18.2 | 0.18 (0.11) | 34.3 |
| 60 | 10.9 | 0.00 | 17.1 |
| 70 | 3.6 | 0.00 | 3.2 |
| 90 | 0.0 | 0.00 | 0.0 |

  **Default set to P = 50 kW** (binds about 28% of EV steps; AFAP already misses about 1% of energy). P = 45 is the "tight" setting.
- Not done yet: the cause of the pilot LP's 8-9 kWh shortfall (Day 2, with the clairvoyant LP).

## 2026-12-10 — Day 1 review

Checked: EVs act on steps arrival..departure inclusive and `steps_left` matches; no EV is still connected at the end of the day (all depart by step 71 in the sample); changing the date changes prices and EVs.

Two EV2Gym price bugs found and worked around (the wrapper now loads prices itself, `exogenous.day_prices`):
1. **Time-zone shift**: EV2Gym matches the *UTC* date/hour to the local simulation clock, so prices are shifted by 1 h (winter) or 2 h (summer). Example 2023-06-20: EV2Gym's "05:00" price, 143.3, is the local 07:00 price.
2. **Date format**: the CSV is ISO up to 2023-10-01, then a blank row, then day-first `DD/MM/YYYY HH:MM` covering 2023-01..2025-01. EV2Gym parses month-first, so from Oct 2023 its prices are wrong on days <= 12. The two parts overlap on 6,553 hours with identical values (max diff 0.0). After the fix: coverage 2015-01-01 to 2025-01-08; the 12 gaps > 1 h are the spring DST switches (filled forward).

Tests: 5 passed (added `tests/test_prices.py`). Calibration re-run: binding fractions unchanged; AFAP profit about 1.5 EUR/day lower (e.g. P = 50: -27.61 instead of -25.95).

## 2026-12-10 — Day 2: clairvoyant LP (W2)

Code: `src/v2g/lp.py` (day LP, HiGHS via scipy), `src/v2g/replay.py` (tracks the planned energy trajectory), `scripts/clairvoyant_check.py` -> `results/clairvoyant_check.csv`, `tests/test_bound.py`.

- **Taper in the LP**: the max-charge-per-step curve g(e) is concave (max second difference about 1e-14), so it is bounded above by about 14 tangent lines plus x <= E - e. Tangents lie above g, so the LP stays a relaxation (a valid upper bound).
- **Bound validity**: on 8 random days the LP value is >= the realised reward of AFAP and of a random policy (test passes; tolerance 0.05 EUR for EV2Gym's 0.01 kWh ceil).
- **Replay (20 days, sigma = 1)**:

| P | LP taper | LP value | LP shortfall kWh/day | replay shortfall mean / max | profit gap mean / max |
|---|---|---|---|---|---|
| 50 | yes | -38.91 | 0.171 | 0.170 / 3.07 | 0.92% / 1.61% |
| 50 | no  | -32.29 | 0.111 | 4.352 / 8.06 | 6.03% / 14.74% |
| 45 | yes | -697.47 | 6.756 | 6.746 / 46.56 | 0.97% / 1.49% |
| 45 | no  | -693.37 | 6.720 | 11.435 / 52.09 | 6.80% / 13.34% |

  No overload in any replay. LP solve time about 0.03 s.
- **Acceptance**: profit within 2% holds (max 1.61%). The shortfall criterion as written (< 0.1 kWh/day) assumed the LP itself has zero shortfall. Here the replay reproduces the LP's own shortfall (0.170 vs 0.171), and that residual is **unavoidable even with perfect information**: on some days the site cannot serve every request at P = 50. Criterion restated: replay shortfall - LP shortfall < 0.1 kWh/day, which passes.
- **Pilot question answered: the cause is the taper.** Without the taper constraints, the replay misses 4.35 kWh/day against the LP's 0.11. The LP schedules last-minute charging in the high-SOC region where the simulator charges more slowly. This corrects the Day 0 guess ("probably not the taper").
- **P = 45 is too tight**: even the clairvoyant LP misses 6.76 kWh/day (max 46.6 on one day), so the lambda penalty dominates every comparison. Drop it as the "tight" setting; consider P in {50, 55} instead.
- **Congestion prices**: the site duals reach lambda (= 100 EUR/kWh) on days with unavoidable shortfall, and 48 EUR/kWh otherwise at P = 50. A learned price will need a scale or transform (for example log or clipping) when used as an RL action.

## 2026-12-13 — Day 3: MPC baselines and Figure 1

Code: `src/v2g/policies.py` (AFAP; MPC with PV-forecast discount rho and capacity margin), `scripts/sigma_sweep.py` -> `results/sigma_sweep.csv` (2,990 rows), `scripts/fig1.py` -> `results/fig1_gap_vs_sigma.{png,pdf}`, `results/fig1_table.csv`, `results/fig1_paired_stats.txt`.

**Bound fix found while testing MPC.** MPC beat the "bound" on 2 of 3 days. Cause: EV2Gym rounds battery energy *up* to 0.01 kWh after each non-idle step. Near full charge the taper only approaches 100% asymptotically, so the LP could not reach a full-battery request the simulator does reach, and paid to charge early to shrink a tiny residual (0.002-0.004 kWh x 100 EUR/kWh). Fix: per-EV-step free-energy variable eps in [0, 0.01] in the bound LP (`ceil=True`). After the fix, 0 of 2,990 policy-days exceed the bound. MPC itself plans with `ceil=False`: counting on rounding gains made it much worse (-163, -311 on two days).

**Metric artefacts.** Shortfalls of 0.01-0.05 kWh (taper/rounding) cost 1-5 EUR at lambda = 100. A tolerant metric (`reward_tol`: ignores the first 0.05 kWh per EV; the bound gets the same tolerance) changes the means by only 1-3 EUR/day. The exact metric is kept as primary; the choice is left open.

**Robust MPC grid.** With rho only, the training-day optimum was rho = 1 at every sigma (edge of the grid), so a capacity margin m was added. Grid: rho in {0, 0.5, 1} x m in {0, 5, 10, 20} kW. Chosen on 2022 training days (interior): sigma 0, 0.25 -> (0.5, 5); 0.5 -> (0, 10); 1, 1.5 -> (0.5, 10).

**Results (30 held-out 2023 weekdays per sigma, P = 50, lambda = 100). Mean gap to the bound, EUR/day:**

| sigma | AFAP | MPC | robust MPC | MPC median | robust median |
|---|---|---|---|---|---|
| 0 | 93.7 | 88.6 | 25.4 | 0.51 | 1.66 |
| 0.25 | 99.8 | 121.8 | 33.3 | 0.55 | 1.74 |
| 0.5 | 110.1 | 178.7 | 29.3 | 0.49 | 1.52 |
| 1.0 | 133.6 | 294.3 | 44.1 | 0.61 | 2.69 |
| 1.5 | 159.4 | 400.8 | 30.8 | 0.79 | 2.84 |

Shortfall kWh/day: MPC 0.90 -> 4.70 as sigma grows 0 -> 1.5; robust 0.26 -> 0.98; clairvoyant (unavoidable) 0.02 -> 0.69. Profit: MPC about -7.1 to -7.6 (close to the bound's about -7.0 to -7.2); robust about -8.6 to -9.7; AFAP about -10.8.

**What the data say:**
1. **The loss is a tail-risk problem.** For every policy, 79-98% of the mean gap comes from the worst 3 of 30 days ("crunch days": many EVs or high demand plus low PV). Means have very wide CIs; medians are 0.5-5 EUR/day.
2. **MPC wins typical days and loses crunch days badly.** It is better than robust MPC on about 70% of days (small margins), worse on about 30% (by a lot). Paired mean difference MPC - robust: +63 (sigma 0, 95% CI [0.5, 162]) rising to +370 (sigma 1.5, CI [67, 758]).
3. **Forecast error hurts naive MPC; tuned headroom absorbs most of it.** MPC's gap grows about 4.5x from sigma 0 to 1.5; robust MPC's stays about 25-45.
4. **Even with a perfect PV forecast, about 25 EUR/day remains** (robust, sigma = 0): this comes from *unseen future arrivals*, not from PV.
5. Implication for RL: a fixed headroom pays a premium on every day to protect a few. A **state-dependent** hedge (hedge only when a crunch is likely) is the opportunity for a learned price / coordinator. The arrival side (finding 4) may matter as much as PV.

**Caveats:** 30 test days is thin for a heavy-tailed outcome; extend to about 150 before writing claims. Results are tied to lambda = 100; check sensitivity. sigma = 1 is a seasonal-average forecast (pessimistic).

## 2026-12-13 — 150 held-out test days; PPO check

**Run note.** The first 150-day run and the first Pendulum run crawled for about an hour: the machine was swapping (10.5/11 GB swap, about 60 MB free, mostly from other apps). Both were killed. `sigma_sweep.py` now appends rows per finished (sigma, day), resumes, and defaults to 4 workers. Rerun: 750 tasks in 643 s.

**150 held-out 2023 weekdays per sigma** (`results/sigma_sweep_test150.csv`, robust config fixed from the 2022 tuning, no retuning). 0 policy-days above the bound; 0 overload. `results/test150_paired_stats.txt`. Mean gap, EUR/day [95% bootstrap CI]:

| sigma | AFAP | MPC | robust MPC | MPC - robust (paired) | AFAP - robust (paired) |
|---|---|---|---|---|---|
| 0 | 64.2 | 274.8 | 67.7 | 207.2 [116, 312] | -3.5 [-59, 51] |
| 0.25 | 66.3 | 276.7 | 63.7 | 213.1 [112, 337] | 2.7 [-45, 52] |
| 0.5 | 71.9 | 324.2 | 50.3 | 274.0 [149, 418] | 21.6 [-17, 67] |
| 1.0 | 106.9 | 537.2 | 46.7 | 490.5 [304, 706] | 60.2 [18, 111] |
| 1.5 | 139.7 | 792.4 | 70.7 | 721.7 [482, 985] | 69.1 [19, 129] |

Shortfall kWh/day: MPC 2.86 -> 8.30; robust 0.77 -> 1.06; AFAP 0.71 -> 1.74; clairvoyant 0.11 -> 0.38. MPC has a shortfall > 0.05 kWh on 42-60 of 150 days.

**Corrections to the 30-day reading (Day 3 entry):**
- The 30-day sample understated MPC's losses: at sigma = 0 the gap is 275, not 89. Arrival uncertainty alone sinks certainty-equivalent MPC.
- "Robust MPC beats AFAP" holds only for sigma >= 1. At sigma <= 0.5 the paired mean difference is indistinguishable from 0, although robust MPC wins on about 90% of days (its own few bad days offset that).
- Robust MPC's gap stays at about 47-71 across sigma.
- Figure 1 now uses the 150 days.

**PPO sanity (Pendulum-v1, 150 iterations x 2,000 steps)**: final mean return over the last 10 iterations: -213, -205, -175 for seeds 0, 1, 2 (pass threshold -400; random about -1,300). `results/ppo_pendulum*.log`.

**Price coordinator** (`src/v2g/coordinator.py`): MPC whose future prices carry a premium mu0 + kappa * delay. Smoke test: premium 0 reproduces MPC exactly on 4 days. A fixed premium rescues crunch days (2022-11-15: -4,700 -> -292; 2022-10-24: -1,181 -> -8) but costs on calm days (2022-03-08: +3.37 -> -7.76 or -37.39). Training: `scripts/train_coordinator.py` (validation = the 16 tuning days, test = the 150 days). Ablation: `scripts/fixed_premium.py` (best constant premium tuned on the same validation days).

### Day 4 (cont.) — first coordinator run; NaN bug; constant-premium ablation

- **Bug:** the first RL run crashed at iteration about 80 with NaN weights. Cause: per-minibatch advantage normalisation; the last minibatch can have 1 sample, whose std is NaN. Fix: normalise over the whole batch, skip minibatches with fewer than 8 samples, assert finite inputs; features pass through nan_to_num. Tests pass and Pendulum still passes (seed 3: -243).
- Before the crash the policy had not moved (validation about -25 flat). The 16 validation days are calm: only 2 are crunch days for MPC, and any premium fixes both.
- **Constant premium** (tuned on the 16 validation days, best mu0 = 0, kappa = 0.02), sigma = 1, 150 test days: mean reward -75.0 vs robust MPC -76.7, AFAP -136.9, MPC -567.2, clairvoyant bound -30.0. Fixed premium - robust: +1.7 [-46, 41]. So a single tuned scalar premium is as good as the tuned robust-MPC headroom. The remaining room for a state-dependent coordinator is about 45 EUR/day.
- Rerun setup: validation enlarged to 48 2022 days (the 16 plus 32 disjoint), excluded from training (212 training days); the fixed premium is re-tuned on the same 48 days; RL uses 32 episodes/iteration and 250 iterations. Earlier 16-day ablation files are kept with the suffix `_val16`.

### Day 5 — RL coordinator vs constant premium (sigma = 1, seed 0)

- **Constant premium re-tuned on the 48 validation days:** mu0 = 0, kappa = 0.05 (16-day tuning had picked 0.02). 150 test days: -37.7 EUR/day; gap to bound 7.7 (median 3.4); shortfall 0.27 kWh/day; 9 days > 0.05 kWh. vs robust MPC: +39.0 [9.0, 79.8], although it beats robust MPC on only 15% of days (it wins big on crunch days). vs AFAP: +99.2 [41.7, 169.5].
- **RL (PPO, 250 iterations x 32 episodes, checkpoint at the validation best, iteration 220):** validation curve -166 -> -101 (iteration 40) -> -36 (110) -> plateau about -49 -> -27 (220). Wall time 7.4 h, including about 6 h of machine sleep.
- **150 test days: RL -37.8 vs constant premium -37.7; paired difference -0.1 [-0.3, 0.1].** Statistically a tie. RL is slightly better on the constant premium's 10 worst days (+5.4 total) and slightly worse on the other 140 (-15.7 total). Mean kappa used by RL is about 0.02, below the constant 0.05, so it hedges selectively, but this buys nothing measurable.
- **Interpretation:** in this setting a single tuned scalar premium leaves 7.7 EUR/day to the clairvoyant bound, concentrated in 4 days (gaps of 67-176) that every policy loses about equally. Those losses are plausibly the price of not foreseeing arrivals rather than a policy deficiency. The clairvoyant bound is loose here, so "RL > constant" is not demonstrable in this setting. Open: re-tune robust MPC on the 48 days for full fairness; check whether the worst days are recoverable by any non-anticipative policy.

### Day 5b — setting screen and value-of-information diagnostic (`scripts/screen_settings.py`)

Six settings x (48 validation + 150 test days); 0 policy-days above the bound; 0 overload. Test means in EUR/day: gap to the bound, plus the "headroom" for day-adaptive pricing = (best kappa per day in hindsight) - (one kappa tuned on validation).

| setting | kappa* | gap: global constant | gap: per-day hindsight | headroom [95% CI] | arrival oracle kappa=0 / kappa=0.05 |
|---|---|---|---|---|---|
| base (sigma 1) | 0.05 | 7.69 | 4.60 | 3.08 [2.61, 3.56] | 92.3 / 7.31 |
| sigma0 | 0.10 | 6.41 | 3.19 | 3.23 [2.70, 3.79] | 2.77 / 6.00 |
| lam20 | 0.05 | 4.34 | 1.38 | 2.96 [2.52, 3.42] | 25.4 / 4.32 |
| lam5 | 0.05 | 3.71 | 0.75 | 2.96 [2.50, 3.43] | 7.66 / 3.75 |
| demandvar (3-10 EVs/day) | 0.10 | 9.43 | 6.16 | 3.27 [2.66, 3.95] | 90.6 / 9.21 |
| tight (sigma 1.5, P 47) | 0.50 | 14.82 | 11.69 | 3.13 [2.20, 4.52] | 331 / 14.1 |

**Readings:**
- **Day-adaptive pricing has about 3 EUR/day of headroom in every setting.** This is an optimistic estimate: a per-day max over 7 kappas also picks up noise. It does not grow with penalty, demand variability or tightness. A tuned constant premium is near-optimal across these variations, which is consistent with RL tying it at sigma = 1.
- **Perfect information does not close the gap:** with arrivals known and the PV forecast perfect (sigma0, oracle, kappa = 0), MPC is still 2.77 from the bound. The ceil-relaxed taper bound is loose by about 2-3 EUR/day on average.
- **Knowing future arrivals barely matters once a premium is set:** base gap 7.69 (constant) vs 7.31 (arrival oracle, same kappa). Without a premium, arrival foresight is worth about 445 EUR/day (537 -> 92). **The premium is effectively a substitute for foreseeing arrivals.**
- With arrivals known, the premium costs about 3 EUR/day (sigma0 oracle 2.77 -> 6.00): it is an insurance cost.
- **Conclusion:** with a centralised MPC that knows the site limit, one scalar premium leaves at most about 3 EUR/day for any smarter price. RL cannot show a meaningful gain in this architecture. The headroom for learned prices must come from an architecture where the price itself has to do the coordinating (decentralised EV response without the site rows), not from harder exogenous conditions.

## 2026-12-13 — Pivot: decentralised price coordination

**Setting:** each connected EV re-optimises only its own charging against p_t + mu_t (mu = coordinator surcharge, not a cash flow) with its own departure penalty; it knows nothing of the site limit. The site curtails excess proportionally. `src/v2g/decentral.py`.

**Modelling fix: convex EV response.** With linear EV costs, responses to a common price are all-or-nothing. EVs are indifferent at the dual prices and herd, including mass discharge when the congestion price is high. Even clairvoyant duals lost about 1,500 EUR on a crunch day. Fix: a private battery-wear cost with marginal cost rising to DELTA = 0.05 EUR/kWh at full power (4 linear segments), standard in the decentralised-charging literature (strictly convex costs). Check: with delta = 0 the per-EV LP equals single-EV `solve_day` in objective on 425 cases (max diff 1e-11; x differs only by ties).

**Screen** (`scripts/screen_decentral.py`; sigma = 1, P = 50; same 48 validation / 150 test days; 0 overload). Gap to the bound, EUR/day (test):

| price rule (tuned on validation) | gap | median | curtailed kWh/day |
|---|---|---|---|
| selfish (mu = 0) | 894.8 | 32.2 | 88.9 |
| clairvoyant duals (anticipative) | 324.1 | 2.5 | 15.1 |
| delay premium, kappa = 0.2 | 106.9 | 4.3 | 74.2 |
| dual-price MPC + premium, kappa = 0.1 | 124.4 | 3.7 | 12.2 |
| (reference) centralised MPC + premium | 7.7 | | |
| per-day best of all fixed non-anticipative rules (hindsight) | 36.8 | | |

- The price of decentralisation with the best fixed rule is about 100-117 EUR/day, against 3 EUR/day of headroom in the centralised architecture.
- 97% of the dual-rule gap comes from the worst 10 days; 3 days (2023-01-03, 01-06, 11-21) are bad for the centralised MPC too (143-176) and cost the decentralised rules about 5,000 each.
- Per-day kappa within one family gains little (dual: 2.35 [1.95, 2.80]; delay: 9.18 [3.46, 16.2]).
- Switching between rules per day (hindsight) gains about 87 EUR/day, so state-dependent pricing has real room here.
- Selected baseline for RL: dual-price MPC + premium, kappa = 0.1 (validation -38.5).

**RL (decentral):** actions (kappa_t, beta_t): delay premium and a scale on the forecast LP's congestion duals (`LearnedDualPrice`). The init (kappa about 0.035, beta = 1) is close to the dual + premium rule. Training seed 0 started (250 iterations x 32 episodes; checkpoint = validation best; test = 150 days).

### Day 6 — decentral RL attempt 1 failed; diagnosis; price cap

- **RL attempt 1** (actions kappa = 0.05 softplus, beta = 2 sigmoid in (0, 2)), stopped at iteration 120. Validation: -35 at init, then -69 to -110 from iteration 10 on; best = init. No learning.
- **Diagnosis, fixed (kappa, beta) grid on the 48 validation days** (`scripts/decentral_grid.py`, `results/decentral_grid_val.csv`). Mean reward:
  - beta = 1: -42 / -39 / -39 for kappa 0.035 / 0.1 / 0.2;
  - beta = 0.8-0.9: -62 to -105;
  - **beta >= 1.2: -4,800 to -34,000**, even on calm days (median -13,000 to -36,000 at beta >= 1.5).

  A cliff. With beta > 1 the posted surcharge exceeds the shortfall penalty, so EVs discharge everything and take the penalty. PPO's exploration into beta > 1 produced -50,000 episodes that dominated the gradient. Per-day hindsight best over the grid: -32.4, only about 6 EUR/day better than the best fixed rule on validation.
- **Worst test days:** on the 3 extreme days (bound -560 to -1,345: capacity physically short) the uncapped dual rule collapses (-5,900 to -6,500) while the delay rule loses -1,400 to -2,600. The cause is the same mechanism: duals approach lambda, EVs become indifferent and herd or discharge.
- **Price cap test** (6 worst test days + 8 validation days): cap 5 EUR/kWh on the posted surcharge fixes the extreme days (dual kappa = 0.1: -6,151 -> -1,791; -6,490 -> -2,267; -5,885 -> -1,153). Calm days are unchanged for caps >= 1. One day is worse (2023-01-17: -544 -> -1,434). Adopted CAP = 5 EUR/kWh (20x below lambda, 20-50x above energy prices; a tariff cap).
- **RL action space redesigned:** kappa in (0, 0.3), beta in (0, 1], u = 0 -> (0.1, 0.98) = the best fixed rule; posted price capped; init log-std -1.0. Running: capped dual family on all 198 days (`results/screen_decentral_cap.csv`) as the new baseline.
- **Capped dual-price family, all 198 days** (`results/screen_decentral_cap.csv`). Validation: kappa 0 -> -398, 0.05 -> -40.4, **0.1 -> -38.5**, 0.2 -> -39.4. Test gap: **42.1** (uncapped 124.4; delay rule 106.9; centralised 7.7); median 3.7; worst 10 days = 90% of the gap. Per-day best kappa: 38.8 (headroom 3.3 [2.4, 4.6]). Per-day best over all fixed rules incl. capped: 32.2. **So day-level switching headroom is now about 10 EUR/day.** The remaining about 25-35 EUR/day to the centralised controller would need within-day adaptivity, if it is recoverable at all.
- RL attempt 2 launched (bounded actions, cap, init = best fixed rule). Attempt 1 files renamed `*_attempt1`.
- **RL attempt 2** (bounded actions, init (0.1, 0.999)): validation flat at -46.3 to -46.9 for 40 iterations, then a crash at iteration 45 on a rare HiGHS failure ("Not Set"). Fixed: retry with highs-ipm / highs-ds (lp.py, decentral.py); tests pass.
- **beta knife-edge** (48 validation days, kappa = 0.1, cap 5): beta = 1.0: -38.55 (identical to the capped dual rule); **beta = 0.999: -46.39**; beta = 0.99: -50.37. 8 days differ by > 1 EUR between 1 and 0.999, by up to 112 EUR (2022-01-06: -66 -> -178). Only the exact LP duals align individual optima with the central plan; any rescaling breaks that discontinuously (the responses sit at the breakpoints of the piecewise-linear wear cost). **So beta is useless as a learned action, and the outcome is a non-smooth function of the posted price around the duals**, which is hostile to policy-gradient learning.
- **Observation for the framing:** the dual-price rule uses every EV's private data (energy, departure, request, battery curve) to solve the central LP. It is a full-information mechanism; with private information it is not available. The delay-premium rule (gap 106.9) needs no EV data.

## 2026-12-13 — Private-information pricing (aggregate signals only), RL seed 0

Setup: decentralized EVs (convex wear, δ=0.05), coordinator sees only aggregate signals (17 features: occupancy, last EV power, recent/cumulative curtailment, shortfall, departures, forecast PV headroom, past forecast error, prices). Action = (a_now ∈ [−1,1] current-step surcharge, κ ∈ (0,0.5) delay premium), cap 5 EUR/kWh. PPO from scratch, init at delay rule κ=0.2, log_std −0.7, 120 iters × 32 eps, σ=1.

- Feedback baseline a_now = g·(recent curtailment frac): catastrophic (test gap 2,452/day, g=0.5). Raising the *current* price pushes EVs into a later herd.
- RL val reward: −113 (iter 0) → best −89.4 (iter 80) → drifted back to −113 by iter 120 (unstable; best.pt = iter 80).
- Learned policy: a_now ≈ −0.3 (a *discount* now, the opposite of the feedback rule), κ ≈ 0.20 unchanged.

Test (150 held-out 2023 days, gap to clairvoyant bound, EUR/day):

| policy | gap |
|---|---|
| selfish | 894.8 |
| feedback g=0.5 | 2451.5 |
| delay κ=0.2 (best info-free) | 106.9 |
| **RL, aggregate info (seed 0)** | **68.4** |
| capped duals κ=0.1 (full info) | 42.1 |

Paired RL − delay: +38.5 [11.1, 73.5]; 11 wins / 121 ties / 18 small losses (sum −117); gain concentrated on a few crunch days (excl. top 3: +14.1). RL − capped duals: −26.3 [−60.0, 1.0].
Reading: with aggregate signals only, learning recovers ~59% of the gap between the best info-free rule and full-information duals. Single seed; training unstable after iter 80. Next: seeds 1–2, and a tuned constant (a_now, κ) baseline to check the learned policy is more than a constant discount.

## 2026-12-13 — Is the private-info RL policy just a constant? No.

Constant (a_now, κ) grid on 48 val days (scripts/private_constant.py): flat at −113.1 to −113.3 for every a_now ≤ 0 and κ ∈ {0.2, 0.3}; (0, 0.1) worse at −118.5. Test: constant (−0.3, 0.2) = (0, 0.2) = −136.87, identical to the delay rule.
→ A constant current-step *discount* is a no-op: under κ=0.2 EVs already charge as early as they can. RL's mean a_now ≈ −0.3 sits in this flat region; its +38.5 EUR/day comes from *state-dependent* deviations: on the big-win crunch days (2023-01-27, 01-17, 01-06, 12-05, 11-21, 11-24: +541…+1535 each) the policy raises a_now toward 0 at times (daily mean −0.02 to −0.26) and lowers κ to 0.175–0.19, i.e. it slows the early rush and lets EVs spread out when aggregate signals show congestion.
Seeds 1–2 running; seed 1 val unstable (−113 → −92.6 at iter 10 → −217 at iter 30).

## 2026-12-14 — Private-info RL, 3 seeds (test 150, σ=1)

| seed | best val iter | gap | vs delay κ=0.2 (95% CI) | share of delay→full-info gap recovered | wins/losses (>0.5 EUR) |
|---|---|---|---|---|---|
| 0 | 80 | 68.4 | +38.5 [10.7, 73.4] | 59% | 11/18 |
| 1 | 10 | 79.4 | +27.5 [9.2, 50.2] | 42% | 15/11 |
| 2 | 30 | 88.5 | +18.3 [4.0, 37.1] | 28% | 7/3 |
| mean | | 78.8 | +28.1 [8.6, 52.8] | 43% | |

All three seeds significantly beat the best information-free rule (no constant (a_now, κ) does better than the delay rule). But training is unstable in every seed: val reward collapses late (seed 1 to −217, seed 2 to −255 at iter 120); results rely on val-based early stopping. Next: stabilise PPO (lower lr, larger batch, KL early stop) before claiming more.

## 2026-12-18 — Is RL needed? (CMA-ES linear rule) and the late-training decay explained

**CMA-ES linear rule** (`scripts/es_private.py`; u = W f + b on the 17 aggregate features, theta = 0 is the delay rule; pop 12, 16 common days per generation, sigma0 = 0.3, 30 generations): val −113.1 → best −97.1 (gen 15), then −133 / −115. Test: gap 106.2, vs delay +0.7 [−36.1, 40.1]. **No gain.** Candidate medians were around −2,700/day: with sigma0 = 0.3 most perturbations post wild current-step prices and EVs herd. Rerun queued with sigma0 = 0.05 and 24 days per generation before concluding anything.

**Stable PPO** (lr 1e-4, 48 eps/iter, 5 epochs, target KL 0.01, init log_std −0.7):
- Seed 0: val −113 → **−56.5 at iter 20** (best of any run), then a smooth decline to −117 by iter 120.
  Test (iter-20 checkpoint): gap **53.6**, vs delay **+53.2 [16.3, 97.6]**.
- Seed 1: val about −86 to −92 throughout (still running).

**Why it decays.** Training (stochastic-policy) reward improves monotonically over the run: −1,468 → −941 → −346 → −182 → −199 → −156 (20-iteration blocks). The deterministic validation reward falls over the same iterations. Exploration noise on a_now is drawn independently every step and is very costly: random current-step surcharges make EVs herd. PPO therefore learns to push mean a_now deep into the flat negative region, where noise is harmless (val a0: −0.07 → −0.36). That drift gives up the state-dependent behaviour the deterministic policy needs. The objective being optimized (stochastic) is not the one being evaluated (deterministic). Lower lr and KL early stopping slow the drift but cannot remove it.
Fix queued: exploration std about 4x smaller (init log_std −1.6). Other options: time-correlated noise; anneal std.
