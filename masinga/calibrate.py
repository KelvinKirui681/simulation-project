"""Calibrate the two least-known inflow/spillway parameters to published facts.

1. q_mean (mean inflow to Masinga) so that the baseline rule yields a long-term mean of
   ~180 GWh/yr (middle of the published 129-232 GWh range).
2. spill_coef so that the 1-in-43-year annual maximum level (43 years = 1981-2024) is
   ~1058.2 m, KenGen's recorded maximum (1058.22 m, May 2024).
Writes calibration.json.
"""
import json
from dataclasses import replace

import numpy as np

from masinga_sim import Config, annual_metrics, generate_inflow, simulate

N_YEARS, N_TR, SEED = 22, 200, 11
TARGET_GWH, TARGET_MAXLEVEL, RETURN_YEARS = 180.0, 1058.2, 43


def mean_gwh(q_mean, cfg):
    q = generate_inflow(N_YEARS, N_TR, q_mean, seed=SEED)
    out = simulate(q, cfg)
    m = annual_metrics(out, cfg)
    return m["mean_GWh"].mean(), out


def return_level(out, cfg, years=RETURN_YEARS, spinup=2):
    T, N = out["level"].shape
    ny = T // 365 - spinup
    h = out["level"][spinup * 365:].reshape(ny, 365, N).max(axis=1).ravel()
    return float(np.percentile(h, 100 * (1 - 1.0 / years)))


def bisect_qmean(cfg, lo=45.0, hi=95.0, it=10):
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        g, _ = mean_gwh(mid, cfg)
        lo, hi = (mid, hi) if g < TARGET_GWH else (lo, mid)
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    cfg = Config()
    qm = bisect_qmean(cfg)
    print("pass 1 q_mean", qm)
    # spillway coefficient scan
    cs = np.array([40, 70, 100, 150, 220, 330, 500, 800.0])
    rl = []
    for c in cs:
        _, out = mean_gwh(qm, replace(cfg, spill_coef=float(c)))
        rl.append(return_level(out, cfg))
        print("  spill_coef %.0f -> 43-yr level %.2f" % (c, rl[-1]))
    rl = np.array(rl)
    # interpolate (rl decreases with cs)
    c_best = float(np.interp(TARGET_MAXLEVEL, rl[::-1], cs[::-1]))
    cfg2 = replace(cfg, spill_coef=c_best)
    qm2 = bisect_qmean(cfg2)
    g, out = mean_gwh(qm2, cfg2)
    print("final q_mean %.2f spill_coef %.1f mean GWh %.1f 43yr level %.2f" % (qm2, c_best, g, return_level(out, cfg2)))
    json.dump(dict(q_mean=qm2, spill_coef=c_best, mean_gwh=g,
                   return_level_43yr=return_level(out, cfg2)), open("calibration.json", "w"), indent=1)
