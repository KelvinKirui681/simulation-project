"""Figures for the Masinga operations simulation (matplotlib, PNG)."""
import json
from dataclasses import replace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from masinga_sim import (
    Config,
    Hypsometry,
    SEASON_SHAPE,
    seasonal_daily,
)

OUT = "outputs"
cal = json.load(open("calibration.json"))
meta = json.load(open(f"{OUT}/_run_meta.json"))
BASE = replace(Config(), spill_coef=cal["spill_coef"])
hyp = Hypsometry(BASE)

# palette (reference instance, light mode)
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", violet="#6250d6", red="#e34948")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False,
})
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MID = (np.arange(12) + 0.5) * 365 / 12


# ---------------------------------------------------------------- Fig 1: model setup
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
h = np.linspace(1015, 1058.5, 200)
ax[0].plot(hyp.S(h) / 1e6, h, color=C["blue"], lw=2)
for lvl, lab in [(1056.5, "Full supply 1056.5 m"), (1037.0, "Min operating 1037 m")]:
    ax[0].axhline(lvl, color=INK2, lw=0.8, ls="--")
    ax[0].text(20, lvl - 1.6, lab, fontsize=9, color=INK2)
ax[0].plot([1560], [1056.5], "o", color=C["orange"], ms=8, mec=SURF, mew=2)
ax[0].annotate("1,560 Mm³ (published)", (1560, 1056.5), (900, 1040), fontsize=9, color=INK2,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
ax[0].set_xlabel("Storage (Mm³)"); ax[0].set_ylabel("Level (m a.s.l.)")
ax[0].set_title("Assumed level–storage curve")

ref = seasonal_daily(BASE.h_ref_month)
d = np.arange(365)
lo, hi = ref - BASE.width / 2, ref + BASE.width / 2
ax[1].fill_between(d, lo, hi, color=C["blue"], alpha=0.18, lw=0)
ax[1].plot(d, hi, color=C["blue"], lw=1.6, label="Upper curve (full turbine use)")
ax[1].plot(d, lo, color=C["orange"], lw=1.6, label="Lower curve (hedge to floor flow)")
ax[1].axhline(1056.5, color=INK2, lw=0.8, ls="--"); ax[1].axhline(1037, color=INK2, lw=0.8, ls="--")
ax[1].set_ylim(1030, 1060)
ax[1].set_xticks(MID); ax[1].set_xticklabels(MONTHS, fontsize=8)
ax[1].set_ylabel("Level (m a.s.l.)"); ax[1].set_title("Baseline rule curves (hedging band)")
ax[1].legend(loc="lower center", fontsize=8)

shape = np.asarray(SEASON_SHAPE); shape = shape / shape.mean() * cal["q_mean"]
ax[2].bar(np.arange(12), shape, color=C["blue"], width=0.7)
ax[2].set_xticks(np.arange(12)); ax[2].set_xticklabels(MONTHS, fontsize=8)
ax[2].set_ylabel("Mean inflow (m³/s)")
ax[2].set_title("Synthetic seasonal inflow (calibrated, mean %.0f m³/s)" % cal["q_mean"])
fig.suptitle("Masinga model set-up (assumed shapes through public anchor points)", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f"{OUT}/fig1_model_setup.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- Fig 2: sample 10 years
s = pd.read_csv(f"{OUT}/sample_10yr_daily_series.csv")
t = s.day / 365.0
fig, ax = plt.subplots(4, 1, figsize=(13, 10), sharex=True,
                       gridspec_kw=dict(height_ratios=[1.2, 1.6, 1, 1]))
ax[0].plot(t, s.inflow_m3s, color=C["blue"], lw=0.8, label="Inflow")
ax[0].plot(t, s.total_release_m3s, color=C["orange"], lw=1.0, label="Total release")
ax[0].set_ylabel("m³/s"); ax[0].set_title("Inflow and release"); ax[0].legend(ncol=2, loc="upper right")
ax[1].plot(t, s.level_m, color=C["blue"], lw=1.4)
ax[1].axhline(1056.5, color=INK2, lw=0.8, ls="--"); ax[1].axhline(1037, color=INK2, lw=0.8, ls="--")
ax[1].text(9.98, 1057.0, "Full supply 1056.5 m", fontsize=8, color=INK2, ha="right")
ax[1].text(0.02, 1037.4, "Min operating 1037 m", fontsize=8, color=INK2)
ax[1].set_ylabel("m a.s.l."); ax[1].set_title("Reservoir level")
ax[2].fill_between(t, s.power_MW, color=C["aqua"], alpha=0.85, lw=0)
ax[2].set_ylabel("MW"); ax[2].set_ylim(0, 42); ax[2].set_title("Power output (40 MW installed)")
ax[3].plot(t, s.spill_m3s, color=C["red"], lw=1.0)
ax[3].set_ylabel("m³/s"); ax[3].set_title("Spill over the dam"); ax[3].set_xlabel("Simulation year")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_sample_10yr_operation.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- Fig 3: level fan + annual energy
fan = pd.read_csv(f"{OUT}/baseline_level_percentiles_by_day.csv")
ae = np.load(f"{OUT}/_base_annual.npz")["annual_GWh"].ravel()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
ax[0].fill_between(fan.day_of_year, fan.p5, fan.p95, color=C["blue"], alpha=0.15, lw=0, label="5–95%")
ax[0].fill_between(fan.day_of_year, fan.p25, fan.p75, color=C["blue"], alpha=0.30, lw=0, label="25–75%")
ax[0].plot(fan.day_of_year, fan.p50, color=C["blue"], lw=2, label="Median")
ax[0].axhline(1056.5, color=INK2, lw=0.8, ls="--"); ax[0].axhline(1037, color=INK2, lw=0.8, ls="--")
ax[0].set_xticks(MID); ax[0].set_xticklabels(MONTHS, fontsize=8)
ax[0].set_ylabel("Level (m a.s.l.)"); ax[0].set_title("Seasonal level envelope (baseline rule, 300 × 30 simulated years)")
ax[0].legend(loc="lower right", ncol=3, fontsize=8)
ax[1].hist(ae, bins=40, color=C["blue"], rwidth=0.9)
ax[1].axvspan(129, 232, color=C["aqua"], alpha=0.2, lw=0)
ax[1].text(131, ax[1].get_ylim()[1] * 0.92, "Published range\n129–232 GWh", fontsize=9, color=INK2, va="top")
ax[1].axvline(ae.mean(), color=C["orange"], lw=1.8)
ax[1].text(ae.mean() + 3, ax[1].get_ylim()[1] * 0.6, "mean %.0f GWh" % ae.mean(), fontsize=9, color=INK2)
ax[1].set_xlabel("Annual generation (GWh)"); ax[1].set_ylabel("Simulated years")
ax[1].set_title("Distribution of annual generation (baseline)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_baseline_levels_and_energy.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- Fig 4: policy comparison
pol = pd.read_csv(f"{OUT}/policy_comparison.csv")
short = ["Greedy", "Baseline\nrule", "Conservative\n+3 m", "Optimised\nmax energy", "Optimised\nmax firm"]
fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
x = np.arange(len(pol))
ax[0].bar(x - 0.18, pol["mean_GWh_yr"], 0.34, color=C["blue"], label="Mean")
ax[0].bar(x + 0.18, pol["P10_GWh_yr (firm)"], 0.34, color=C["aqua"], label="P10 (dry-year)")
ax[0].set_title("Energy (GWh/yr)"); ax[0].set_ylim(0, 235); ax[0].legend(fontsize=8, ncol=2, loc="upper center")
for i, (m, p) in enumerate(zip(pol["mean_GWh_yr"], pol["P10_GWh_yr (firm)"])):
    ax[0].text(i - 0.18, m + 2, "%.0f" % m, ha="center", fontsize=8, color=INK2)
    ax[0].text(i + 0.18, p + 2, "%.0f" % p, ha="center", fontsize=8, color=INK2)
ax[1].bar(x, pol["shutdown_days_yr"], 0.6, color=C["red"]); ax[1].set_title("Shutdown days per year (<1037 m)")
for i, v in enumerate(pol["shutdown_days_yr"]):
    ax[1].text(i, v + 3, "%.1f" % v, ha="center", fontsize=8, color=INK2)
ax[2].bar(x, pol["spill_Mm3_yr"], 0.6, color=C["orange"]); ax[2].set_title("Spill (Mm³/yr)")
for i, v in enumerate(pol["spill_Mm3_yr"]):
    ax[2].text(i, v + 2, "%.0f" % v, ha="center", fontsize=8, color=INK2)
ax[3].bar(x, pol["mean_level_m"], 0.6, color=C["violet"]); ax[3].set_ylim(1030, 1056)
ax[3].set_title("Mean level (m)")
for i, v in enumerate(pol["mean_level_m"]):
    ax[3].text(i, v + 0.3, "%.1f" % v, ha="center", fontsize=8, color=INK2)
for a in ax:
    a.set_xticks(x); a.set_xticklabels(short, fontsize=8)
fig.suptitle("Release-policy comparison on a fresh inflow sample (300 traces × 30 years)", x=0.01,
             ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{OUT}/fig4_policy_comparison.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- Fig 5: rule-curve scan trade-off
sc = pd.read_csv(f"{OUT}/rule_curve_scan.csv")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
ok = sc.shutdown_days_yr <= 1.0
ax[0].scatter(sc.shutdown_days_yr[~ok], sc.mean_GWh[~ok], s=28, color=C["red"], alpha=0.7, ec=SURF, lw=1, label="Shutdown > 1 d/yr")
ax[0].scatter(sc.shutdown_days_yr[ok], sc.mean_GWh[ok], s=28, color=C["blue"], alpha=0.8, ec=SURF, lw=1, label="Shutdown ≤ 1 d/yr")
o = meta["OPT"]
best = sc[(sc.shift_m == o["shift"]) & (sc.width_m == o["width"]) & (sc.q_floor_m3s == o["q_floor"])].iloc[0]
ax[0].scatter([best.shutdown_days_yr], [best.mean_GWh], s=120, facecolor="none", ec=C["orange"], lw=2.2, label="Optimised pick")
ax[0].set_xscale("symlog", linthresh=1); ax[0].set_xlabel("Shutdown days per year (symlog)")
ax[0].set_ylabel("Mean annual generation (GWh)"); ax[0].set_title("108 rule-curve variants: energy vs shutdown risk")
ax[0].legend(fontsize=8)
sub = sc[(sc.width_m == o["width"]) & (sc.q_floor_m3s == o["q_floor"])]
ax[1].plot(sub.shift_m, sub.mean_GWh, "-o", color=C["blue"], lw=2, ms=6, mec=SURF, mew=2, label="Mean energy")
ax[1].plot(sub.shift_m, sub.P10_GWh, "-o", color=C["aqua"], lw=2, ms=6, mec=SURF, mew=2, label="P10 energy")
ax2 = ax[1].twiny(); ax2.set_visible(False)
ax[1].set_xlabel("Rule-curve shift (m; + = hold more water)"); ax[1].set_ylabel("GWh/yr")
ax[1].set_title("Effect of shifting the curve (width %.0f m, floor %.0f m³/s)" % (o["width"], o["q_floor"]))
ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_rule_curve_scan.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- Fig 6: scenarios
sl = np.load(f"{OUT}/_scenario_levels.npz")
scen = pd.read_csv(f"{OUT}/scenario_results.csv")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
cols = {"Reference": C["blue"], "Climate: inflow -20%": C["orange"],
        "3-year drought (yrs 6-8 at 55%)": C["red"], "Extreme wet year (yr 6 at 2.0x)": C["aqua"]}
yr = np.arange(sl["Reference"].shape[1]) / 365.0 + 3
for k in cols:
    ax[0].plot(yr, sl[k][1], color=cols[k], lw=1.5, label=k)
ax[0].axhline(1037, color=INK2, lw=0.8, ls="--"); ax[0].axhline(1056.5, color=INK2, lw=0.8, ls="--")
ax[0].set_xlabel("Simulation year"); ax[0].set_ylabel("Median level (m a.s.l.)")
ax[0].set_title("Baseline rule: median reservoir level under stress scenarios"); ax[0].legend(fontsize=8, loc="upper right")
b = scen[scen.policy == "Baseline rule curve"]; o2 = scen[scen.policy.str.startswith("Optimised")]
x = np.arange(len(b)); w = 0.36
ax[1].bar(x - w / 2, b["mean_GWh_yrs6-9"], w, color=C["blue"], label="Baseline rule")
ax[1].bar(x + w / 2, o2["mean_GWh_yrs6-9"].values, w, color=C["aqua"], label="Optimised rule")
ax[1].set_xticks(x); ax[1].set_xticklabels(["Reference", "Inflow\n−20%", "3-yr\ndrought", "Extreme\nwet yr"], fontsize=8)
ax[1].set_ylabel("Mean GWh/yr over years 6–9"); ax[1].set_title("Energy in the scenario window")
ax[1].legend(fontsize=8)
for i, (v1, v2) in enumerate(zip(b["mean_GWh_yrs6-9"], o2["mean_GWh_yrs6-9"])):
    ax[1].text(i - w / 2, v1 + 2, "%.0f" % v1, ha="center", fontsize=8, color=INK2)
    ax[1].text(i + w / 2, v2 + 2, "%.0f" % v2, ha="center", fontsize=8, color=INK2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_stress_scenarios.png", dpi=150); plt.close(fig)
print("figures done")
