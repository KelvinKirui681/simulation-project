import json, numpy as np
from dataclasses import replace
from pathlib import Path
from masinga_sim import *

with Path(__file__).with_name("calibration.json").open() as calibration_file:
    cal = json.load(calibration_file)
cfg = replace(Config(), spill_coef=cal["spill_coef"])

# 1. No rain for 3 years: level must fall and the plant must trip
out = simulate(np.zeros((3*365, 1)), cfg)
print("T1 level:", out["level"][0,0], "->", out["level"][-1,0],
      "| days plant off:", (out["units"]==0).sum())

# 2. Huge flood: level must rise above 1056.5, spill must start, power never above 40 MW
out = simulate(np.full((2*365, 1), 400.0), cfg)
print("T2 max level", out["level"].max(), "max spill", out["q_spill"].max(),
      "max MW", out["P_MW"].max())

# 3. Water-balance check (nothing created or lost)
out = simulate(generate_inflow(6, 1, cal["q_mean"], seed=5), cfg)
S = out["storage_Mm3"][:,0]*1e6
flux = (out["q_in"][:-1,0]-out["q_release"][:-1,0]-out["evap_m3s"][:-1,0])*86400
print("T3 max balance error (m3):", np.abs(np.diff(S)-flux).max())

# 4. Hand calculation: one unit, 40 m3/s, level 1052 m
P, H = unit_power(np.array([40.0]), np.array([1052.0]), cfg)
print("T4 model MW:", P[0]/1e6, "| hand: 0.884*1000*9.81*40*%.2f/1e6 =" % H[0],
      0.884*1000*9.81*40*H[0]/1e6)

# 5. More river flow -> more energy
for qm in (40, 61, 90):
    m = annual_metrics(simulate(generate_inflow(12, 20, qm, seed=2), cfg,
                                return_series=False), cfg)
    print("T5 inflow", qm, "->", round(m["mean_GWh"].mean()), "GWh/yr")

# 6. Running flat out should be worse than the rule
q = generate_inflow(12, 20, cal["q_mean"], seed=2)
for name, c in [("rule", cfg), ("greedy", replace(cfg, greedy=True))]:
    m = annual_metrics(simulate(q, c, return_series=False), c)
    print("T6", name, round(m["mean_GWh"].mean()), "GWh/yr,",
          round(m["shutdown_days_yr"].mean()), "shutdown days/yr")