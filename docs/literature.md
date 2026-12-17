# Literature check (2026-12-17)

About 20 searches; mostly abstracts. Items marked [unverified] still need checking against the paper itself.

## Closest work, by area

**Price-based / decentralized coordination with a capacity limit**
- Gan, Topcu, Low. Optimal decentralized protocol for EV charging. IEEE TPWRS 28(2), 2013.
  Iterative broadcast signal and best responses, converging to valley filling. Assumes a known, strictly convex cost, cooperative EVs, many rounds, and no hard site cap.
- Ma, Callaway, Hiskens. Decentralized charging control of large populations of PEVs. IEEE TCST 21(1), 2013.
  Mean-field / Nash certainty equivalence. Rational, homogeneous EVs.
- Paccagnan, Gentile, Parise, Kamgarpour, Lygeros. Nash and Wardrop equilibria in aggregative games with coupling constraints. IEEE TAC 64(4), 2019.
  Dual prices for the coupling (transformer) constraint. Deterministic, exact response model.
  Related: Paccagnan, Parise, Lygeros (L-CSS 2018) show the price of anarchy goes to 1 as the population grows.
- Li, Wu, Oren. Distribution LMP for optimal EV charging. IEEE TPWRS 29(1), 2014.
  DLMP assumes the response model is known. This is the "model-based dual price" baseline.
- arXiv 2611.25965 (Nov 2026). Transformer-constrained charging policy learning with self-tuning constraint prices: SAC plus PI-updated Lagrange multipliers.
  The control is centralized and the multipliers are internal, not posted to EVs. Self-tuned and fixed multipliers tie, which echoes our centralized result. **Read in full.**

**Learning prices with an unknown or aggregate response**
- Khezeli, Bitar. Risk-sensitive learning and pricing for demand response. IEEE TSG 2018.
  Parametric affine response, single period.
- Besbes, Zeevi. On the (surprising) sufficiency of linear models for dynamic pricing with demand learning. Management Science 2015.
  Anchor reference for the price of misspecification.
- Li, Sun, Chen, Ye, Low, Wierman. Learning-based predictive control via real-time aggregate flexibility. IEEE TSG 12(6), 2021.
  Aggregate feedback, learned with RL, used inside MPC; ACN data. Information flows the opposite way from ours. **Read in full.**
- RL pricing at charging stations: Abdalrahman & Zhuang (IEEE T-ITS 2022); Wang et al. (TII 2021) [unverified].
  These assume known elasticity or choice models. None compares against dual or LMP prices, and none tests misspecification.

**Value of information / price of decentralization / privacy**
- Han, Topcu, Pappas. Differentially private distributed constrained optimization (EV charging application). arXiv 1411.4105 [venue unverified].
  "Privacy" there means DP noise. Say **"price of aggregate information"** instead of "price of privacy".
- Zhao, Lin, Chen. Peak-minimizing online EV charging: price of uncertainty. INFOCOM 2015 / TCNS 2017 [partly unverified].
  Worst-case value of future information.
- Kudva et al. Coalitions between EV charging stations. arXiv 2404.03919.

**Online scheduling and hedging prices**
- Bansal, Kimbrel, Pruhs. Speed scaling (BKP). JACM 2007.
- Sun, Zeynali, Hajiesmaili et al. Online multiple knapsack / EV charging. SIGMETRICS 2021.
  Utilization-indexed threshold prices.
- Bostandoost, Sun, Joe-Wong, Hajiesmaili. Joint online pricing and scheduling. ACM e-Energy 2023 (arXiv 2301.06087).
  Posted prices that rise with utilization, competitive. **Read in full.**
- Nakahira, Chen, Chen, Low. Smoothed least-laxity-first. e-Energy 2017.
- Alinia, Hajiesmaili et al. Online EV scheduling with global peak constraints [year unverified].

**Simulators**
- Orfanoudakis et al. EV2Gym. IEEE T-ITS 26(2), 2025.
- Lee, Sharma, Johansson, Low. ACN-Sim. IEEE TSG 2021.

## Verdict for our contributions
1. **Information ladder** anchored to a clairvoyant bound: centralized → decentralized with full-information duals → aggregate-information learned → information-free rule → uncoordinated. Not found as a single study. Likely novel.
2. **Learned vs model-based pricing under a misspecified response.** No direct comparison found. This is the strongest hook.
   Reviewers will ask for an *adaptive* model-based baseline, such as re-estimating δ or PI-tuned duals.
3. **Delay-premium hedging.** Partly novel. Hedging prices exist, but they are indexed by utilization (online primal-dual); ours is indexed by look-ahead time and used inside certainty-equivalent MPC. Position the result as the time-indexed counterpart.
4. **Not contributions on their own:** PPO for EV charging, LP-dual coordination, and convex costs to stop herding (classic; Gan-Topcu-Low, Ma et al.).

## Venues
- **ACM e-Energy.** Winter deadline was late January in 2026; the 2027 call has not been found. Best fit.
- **IEEE SmartGridComm 2027.** Usually spring [unverified].
- **IEEE Transactions on Smart Grid** and **Transportation Research Part C.** Rolling submissions.
- **CDC / L-CSS.** For the stylized theory.
