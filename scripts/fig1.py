"""Figure 1: gap to the clairvoyant bound vs PV forecast error sigma (held-out 2023 days).

Robust MPC's (rho, margin) is chosen per sigma on the 2022 training days only.
Outputs results/fig1_gap_vs_sigma.{png,pdf} and results/fig1_table.csv (table view).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"afap": "#257de0", "mpc": "#f47230", "robust": "#00b894"}  # palette slots 1-3, validated all-pairs
MARKERS = {"afap": "o", "mpc": "s", "robust": "D"}
LABELS = {"afap": "Charge immediately", "mpc": "MPC (forecast as truth)", "robust": "Robust MPC (tuned headroom)"}

df = pd.read_csv("results/sigma_sweep.csv")
df["gap"] = df["bound"] - df["reward"]
mpcs = [p for p in df.policy.unique() if p.startswith("rmpc")]
train = df[df.split == "train"].groupby(["sigma", "policy"]).reward.mean()
chosen = {s: max(mpcs, key=lambda p: train.loc[(s, p)]) for s in sorted(df.sigma.unique())}
# test rows: the 150 held-out days if available (scripts/sigma_sweep.py --chosen-only), else the 30
T150 = "results/sigma_sweep_test150.csv"
if os.path.exists(T150):
    test = pd.read_csv(T150)
    test["gap"] = test["bound"] - test["reward"]
else:
    test = df[df.split == "test"]
N_TEST = test.groupby("sigma").date.nunique().min()

rng = np.random.default_rng(0)


def mean_ci(x, n=4000):
    x = np.asarray(x)
    boots = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


rows = []
for s in sorted(test.sigma.unique()):
    t = test[test.sigma == s]
    for key, pol in (("afap", "afap"), ("mpc", "mpc"), ("robust", chosen[s])):
        x = t[t.policy == pol]
        g, glo, ghi = mean_ci(x.gap)
        f, flo, fhi = mean_ci(x.shortfall)
        rows.append(dict(sigma=s, policy=key, config=pol, n_days=len(x), gap_mean=g, gap_lo=glo, gap_hi=ghi,
                         gap_median=x.gap.median(), shortfall_mean=f, shortfall_lo=flo, shortfall_hi=fhi,
                         profit_mean=x.profit.mean()))
    b = t.drop_duplicates("date")
    rows.append(dict(sigma=s, policy="clairvoyant", config="bound", n_days=len(b), gap_mean=0, gap_lo=0, gap_hi=0,
                     gap_median=0, shortfall_mean=b.bound_shortfall.mean(), shortfall_lo=np.nan,
                     shortfall_hi=np.nan, profit_mean=b.bound_profit.mean()))
tab = pd.DataFrame(rows)
tab.round(3).to_csv("results/fig1_table.csv", index=False)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "font.family": "sans-serif"})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
panels = [("gap", "Gap to clairvoyant bound (EUR/day)", "A  Loss against perfect information"),
          ("shortfall", "Departure shortfall (kWh/day)", "B  Energy not delivered by departure")]
for ax, (m, ylab, title) in zip(axes, panels):
    for key in ("afap", "mpc", "robust"):
        d = tab[tab.policy == key]
        ax.fill_between(d.sigma, d[f"{m}_lo"], d[f"{m}_hi"], color=COLORS[key], alpha=0.12, lw=0)
        ax.plot(d.sigma, d[f"{m}_mean"], color=COLORS[key], lw=2, marker=MARKERS[key], ms=8,
                mec="white", mew=2, label=LABELS[key], zorder=3)
        ax.annotate(LABELS[key], (d.sigma.iloc[-1], d[f"{m}_mean"].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    if m == "shortfall":
        d = tab[tab.policy == "clairvoyant"]
        ax.plot(d.sigma, d.shortfall_mean, color=TEXT2, lw=1.5, ls="--", label="Clairvoyant (unavoidable)")
        ax.annotate("Clairvoyant (unavoidable)", (d.sigma.iloc[-1], d.shortfall_mean.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT2)
    ax.set_xlabel("PV forecast error scale  σ")
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(sorted(tab.sigma.unique()))
    ax.set_ylim(bottom=0)
    ax.set_xlim(-0.05, 2.25)
axes[0].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
fig.text(0.01, -0.06, f"{N_TEST} held-out 2023 weekdays per σ (same EVs and PV for every policy); P = 50 kW, λ = 100 EUR/kWh. "
         "Bands: 95% bootstrap CI of the mean.\n"
         "σ = 0: perfect PV forecast; σ = 1: seasonal-average forecast (no weather forecast). Robust MPC headroom tuned on 16 training days (2022).",
         fontsize=8, color=TEXT2)
fig.tight_layout()
os.makedirs("results", exist_ok=True)
fig.savefig("results/fig1_gap_vs_sigma.png", dpi=200, bbox_inches="tight")
fig.savefig("results/fig1_gap_vs_sigma.pdf", bbox_inches="tight")
print("robust config per sigma:", chosen)
print(tab.round(2).to_string(index=False))
