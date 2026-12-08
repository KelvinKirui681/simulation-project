"""Run the Masinga operations experiments and save results to ./outputs.

 1. Baseline Monte Carlo (calibrated synthetic inflow)
 2. Policy comparison (greedy / baseline / conservative / optimised)
 3. Rule-curve scan (shift x width x q_floor) -> optimised policy
 4. Stress scenarios (climate -20%, 3-year drought, extreme wet year)
 5. Validation against published facts
"""
import itertools, json, os
from dataclasses import replace
import numpy as np
import pandas as pd
from masinga_sim import (Config, Hypsometry, generate_inflow, simulate, annual_metrics, DAY)

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
cal = json.load(open("calibration.json"))
BASE = replace(Config(), spill_coef=cal["spill_coef"])
QMEAN = cal["q_mean"]
N_YEARS, SPIN = 32, 2
N_TR = 300
SEED = 21


def summarise(m, name):
    E = m["annual_GWh"]
    return {
        "policy": name,
        "mean_GWh_yr": E.mean(),
        "P10_GWh_yr (firm)": np.percentile(E, 10),
        "P90_GWh_yr": np.percentile(E, 90),
        "capacity_factor_%": 100 * m["capacity_factor"].mean(),
        "spill_Mm3_yr": m["spill_Mm3_yr"].mean(),
        "shutdown_days_yr": m["shutdown_days_yr"].mean(),
        "years_with_shutdown_%": 100 * m["years_with_shutdown"].mean(),
        "mean_level_m": m["mean_level"].mean(),
        "days_at_full_%": m["days_at_full_pct"].mean(),
        "kWh_per_m3_turbined": m["kwh_per_m3"].mean(),
        "dry_season_release_P5_m3s": m["dry_release_p5"].mean(),
    }


# ---------------------------------------------------------------- 1. baseline
q = generate_inflow(N_YEARS, N_TR, QMEAN, seed=SEED)
base_out = simulate(q, BASE)
base_m = annual_metrics(base_out, BASE, SPIN)

# representative trace for time-series plots: closest to the median annual energy and
# containing both a wet spell and a dry spell (largest level range among near-median traces)
order = np.argsort(np.abs(base_m["mean_GWh"] - np.median(base_m["mean_GWh"])))[:30]
rng_lvl = base_m["max_level"][order] - base_m["min_level"][order]
rep = int(order[np.argmax(rng_lvl)])
d0, d1 = SPIN * 365, (SPIN + 10) * 365
daily = pd.DataFrame({
    "day": np.arange(d1 - d0),
    "inflow_m3s": base_out["q_in"][d0:d1, rep],
    "level_m": base_out["level"][d0:d1, rep],
    "storage_Mm3": base_out["storage_Mm3"][d0:d1, rep],
    "turbine_flow_m3s": base_out["q_turb"][d0:d1, rep],
    "spill_m3s": base_out["q_spill"][d0:d1, rep],
    "total_release_m3s": base_out["q_release"][d0:d1, rep],
    "net_head_m": base_out["net_head"][d0:d1, rep],
    "units_running": base_out["units"][d0:d1, rep],
    "power_MW": base_out["P_MW"][d0:d1, rep],
    "energy_MWh": base_out["E_MWh"][d0:d1, rep],
    "evaporation_m3s": base_out["evap_m3s"][d0:d1, rep],
})
daily.to_csv(f"{OUT}/sample_10yr_daily_series.csv", index=False, float_format="%.3f")

# level percentile fan by day of year (baseline, all traces after spin-up)
lv = base_out["level"][SPIN * 365:].reshape(N_YEARS - SPIN, 365, N_TR).transpose(1, 0, 2).reshape(365, -1)
fan = np.percentile(lv, [5, 25, 50, 75, 95], axis=1).T
pd.DataFrame(fan, columns=["p5", "p25", "p50", "p75", "p95"]).assign(day_of_year=np.arange(365) + 1)\
    .to_csv(f"{OUT}/baseline_level_percentiles_by_day.csv", index=False, float_format="%.3f")

# ---------------------------------------------------------------- 3. scan (run before 2)
N_SCAN = 100
q_scan = q[:, :N_SCAN]
shifts = np.arange(-4.0, 4.01, 1.0)
widths = [6.0, 10.0, 14.0]
floors = [10.0, 20.0, 30.0, 40.0]
combos = list(itertools.product(shifts, widths, floors))
cfgs, cols = [], []
for (sh, w, fl) in combos:
    cfgs += [replace(BASE, shift=sh, width=w, q_floor=fl)] * N_SCAN
big_q = np.tile(q_scan, (1, len(combos)))
scan_out = simulate(big_q, cfgs, return_series=False)
sm = annual_metrics(scan_out, BASE, SPIN)
rows = []
for i, (sh, w, fl) in enumerate(combos):
    sl = slice(i * N_SCAN, (i + 1) * N_SCAN)
    Eyr = sm["annual_GWh"][:, sl]
    rows.append(dict(shift_m=sh, width_m=w, q_floor_m3s=fl,
                     mean_GWh=Eyr.mean(), P10_GWh=np.percentile(Eyr, 10),
                     shutdown_days_yr=sm["shutdown_days_yr"][sl].mean(),
                     years_with_shutdown_pct=100 * sm["years_with_shutdown"][sl].mean(),
                     spill_Mm3_yr=sm["spill_Mm3_yr"][sl].mean(),
                     mean_level_m=sm["mean_level"][sl].mean(),
                     dry_release_P5=sm["dry_release_p5"][sl].mean()))
scan = pd.DataFrame(rows)
scan.to_csv(f"{OUT}/rule_curve_scan.csv", index=False, float_format="%.3f")

feas = scan[scan.shutdown_days_yr <= 1.0]
best_mean = feas.loc[feas.mean_GWh.idxmax()]
best_firm = scan.loc[scan.P10_GWh.idxmax()]
print("best mean (shutdown<=1 d/yr):\n", best_mean)
print("best firm (P10):\n", best_firm)

OPT = replace(BASE, shift=float(best_mean.shift_m), width=float(best_mean.width_m),
              q_floor=float(best_mean.q_floor_m3s))
FIRM = replace(BASE, shift=float(best_firm.shift_m), width=float(best_firm.width_m),
               q_floor=float(best_firm.q_floor_m3s))

# ---------------------------------------------------------------- 2. policy comparison
# fresh inflow draw (different seed) to avoid evaluating the optimiser on its own training data
q_eval = generate_inflow(N_YEARS, N_TR, QMEAN, seed=SEED + 100)
policies = {
    "Greedy (run at capacity)": replace(BASE, greedy=True),
    "Baseline rule curve": BASE,
    "Conservative (+3 m, floor 20)": replace(BASE, shift=3.0, q_floor=20.0),
    "Optimised: max energy (<=1 shutdown d/yr)": OPT,
    "Optimised: max firm (P10) energy": FIRM,
}
pol_rows, pol_E = [], {}
for name, c in policies.items():
    o = simulate(q_eval, c, return_series=False)
    m = annual_metrics(o, c, SPIN)
    pol_rows.append(summarise(m, name))
    pol_E[name] = m["annual_GWh"].ravel()
pol = pd.DataFrame(pol_rows)
pol.to_csv(f"{OUT}/policy_comparison.csv", index=False, float_format="%.3f")
np.savez(f"{OUT}/_policy_annual_energy.npz", **{k: v for k, v in pol_E.items()})
print(pol.round(2).to_string())

# ---------------------------------------------------------------- 4. scenarios
def scen_mult(kind, n_years=N_YEARS):
    m = np.ones(n_years)
    if kind == "Climate: inflow -20%":
        m *= 0.8
    elif kind == "3-year drought (yrs 6-8 at 55%)":
        m[5:8] = 0.55
    elif kind == "Extreme wet year (yr 6 at 2.0x)":
        m[5] = 2.0
    return m

scen_names = ["Reference", "Climate: inflow -20%", "3-year drought (yrs 6-8 at 55%)",
              "Extreme wet year (yr 6 at 2.0x)"]
scen_rows, scen_levels = [], {}
for pname, pc in [("Baseline rule curve", BASE), ("Optimised: max energy (<=1 shutdown d/yr)", OPT)]:
    for sn in scen_names:
        qs = generate_inflow(N_YEARS, 200, QMEAN, seed=SEED + 7, multipliers=scen_mult(sn))
        o = simulate(qs, pc)
        T = qs.shape[0]
        win = slice(5 * 365, 9 * 365)                      # years 6-9 (event + recovery year)
        E_w = o["E_MWh"][win].reshape(4, 365, -1).sum(axis=1) / 1e3   # GWh per year, (4, N)
        shut = (o["units"][win] == 0).sum(axis=0)
        lvl = o["level"][win]
        scen_rows.append({
            "policy": pname, "scenario": sn,
            "mean_GWh_yrs6-9": E_w.mean(),
            "worst_year_GWh_mean": E_w.min(axis=0).mean(),
            "shutdown_days_yrs6-9": shut.mean(),
            "P(any shutdown)_%": 100 * (shut > 0).mean(),
            "min_level_m (median trace)": np.median(lvl.min(axis=0)),
            "min_level_m (5th pct trace)": np.percentile(lvl.min(axis=0), 5),
            "max_level_m (95th pct trace)": np.percentile(lvl.max(axis=0), 95),
            "spill_Mm3_yrs6-9": (o["q_spill"][win].sum(axis=0) * DAY / 1e6).mean(),
        })
        if pname == "Baseline rule curve":
            scen_levels[sn] = np.percentile(o["level"][3 * 365:11 * 365], [5, 50, 95], axis=1)
scen = pd.DataFrame(scen_rows)
scen.to_csv(f"{OUT}/scenario_results.csv", index=False, float_format="%.3f")
np.savez(f"{OUT}/_scenario_levels.npz", **{k: v for k, v in scen_levels.items()})
print(scen.round(2).to_string())

# ---------------------------------------------------------------- 5. validation
E = base_m["annual_GWh"].ravel()
am = base_m["annual_max_level"].ravel()
hyp = Hypsometry(BASE)
val = pd.DataFrame([
    ("Annual generation, published range (2007-2008)", "129 - 232 GWh",
     "P5-P95: %.0f - %.0f GWh; mean %.0f" % (np.percentile(E, 5), np.percentile(E, 95), E.mean()),
     "Calibrated: mean set to ~180 GWh (mid-range). Simulated spread is wider than the 2 published years."),
    ("Mean generation (calibration target)", "~180 GWh (mid of range)", "%.0f GWh" % E.mean(), "Calibration"),
    ("Capacity factor", "37% - 66% (129-232 GWh on 40 MW)", "%.0f%%" % (100 * base_m["capacity_factor"].mean()), "Consistent"),
    ("Max reservoir level, 1-in-43-yr annual max", "1058.22 m record (May 2024)",
     "%.2f m" % np.percentile(am, 100 * (1 - 1 / 43)), "Calibrated via spillway coefficient"),
    ("Years with level above 1058 m", "2 of 43 yrs (2020, 2024) ~ 5%",
     "%.1f%% of years" % (100 * (am > 1058).mean()), "Independent check (approximate)"),
    ("Years reaching full supply (>=1056.5 m)", "several (2018, 2020, 2024 ...)",
     "%.0f%% of years" % (100 * (am >= 1056.5).mean()), "Plausible"),
    ("Minimum operating level", "1037 m (plant trips)",
     "min sim level %.2f m; shutdown %.2f days/yr, %.1f%% of years" % (
         base_m["min_level"].min(), base_m["shutdown_days_yr"].mean(), 100 * base_m["years_with_shutdown"].mean()),
     "Droughts (e.g. 2009 trip at 1035.5 m) are reproduced qualitatively; frequency unverified"),
    ("Max net head", "49 m", "%.1f m (full level - tailwater)" % (BASE.h_full - BASE.h_tail), "By construction"),
    ("Peak plant output", "40 MW", "%.1f MW" % base_out["P_MW"].max(), "Capped at 2 x 20 MW"),
    ("Independent water-balance error", "0", "%.1e m3 (max, one step)" % base_out["max_wb_err_m3"], "Check"),
], columns=["check", "published / expected", "simulated", "note"])
val.to_csv(f"{OUT}/validation_checks.csv", index=False)
print(val.to_string())

# hypsometry table & rule curves for README / plots
levels = np.arange(1030, 1059, 1.0)
pd.DataFrame({"level_m": levels, "storage_Mm3": hyp.S(levels) / 1e6, "area_km2": hyp.A(levels) / 1e6}) \
    .to_csv(f"{OUT}/assumed_level_storage_area_curve.csv", index=False, float_format="%.1f")

np.savez(f"{OUT}/_base_annual.npz", annual_GWh=base_m["annual_GWh"], annual_max=base_m["annual_max_level"],
         annual_min=base_m["annual_min_level"])
json.dump(dict(OPT=dict(shift=OPT.shift, width=OPT.width, q_floor=OPT.q_floor),
               FIRM=dict(shift=FIRM.shift, width=FIRM.width, q_floor=FIRM.q_floor),
               rep_trace=rep, q_mean=QMEAN, spill_coef=BASE.spill_coef), open(f"{OUT}/_run_meta.json", "w"), indent=1)
