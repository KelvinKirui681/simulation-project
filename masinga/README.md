# Masinga reservoir & hydropower operations simulation

Daily-time-step simulation of Masinga Dam (Kenya, Tana River, Seven Forks cascade) for
operations and reservoir-management studies. Built from public data; everything that is
not public is an explicit, adjustable assumption in `masinga_sim.Config`.

## Files
| File | Purpose |
|---|---|
| `masinga_sim.py` | Model: hypsometry, evaporation, spillway, Kaplan units, rule-curve release policy, inflow generator, metrics |
| `calibrate.py` | Calibrates mean inflow and spillway coefficient to published facts (-> `calibration.json`) |
| `run_experiments.py` | Baseline Monte Carlo, policy comparison, rule-curve scan, stress scenarios, validation |
| `make_figures.py` | Charts (`outputs/fig*.png`) |
| `outputs/*.csv` | Results tables (policy comparison, scan, scenarios, validation, sample 10-year daily series) |

Run order: `python3 calibrate.py && python3 run_experiments.py && python3 make_figures.py`
(needs numpy, pandas, matplotlib). Runtime ~1.5 min.

## Public anchors (from KenGen / Wikipedia / press releases)
2 x 20 MW Kaplan units; max head ~49 m; full supply level 1056.5 m; minimum operating level 1037 m;
total storage 1.56 bn m3; surface area 120 km2; record level 1058.22 m (May 2024); annual generation
129-232 GWh.

## Model
* Daily mass balance: dS = (inflow - turbine - outlet - spill) dt - evaporation.
* Level-storage-area: power law through the public anchors (shape assumed).
* Turbine: efficiency vs relative flow, head loss ~ Q^2, 20 MW generator cap, 1 or 2 units chosen for max output,
  30% minimum stable load, trip at 1037 m with restart at 1037.5 m.
* Release policy: linear hedging between a lower and upper seasonal rule curve; parameters `shift`, `width`, `q_floor`.
* Spill: over-the-dam weir law Q = C (h - 1056.5)^1.5; 10 m3/s minimum release.
* Inflow: synthetic bimodal seasonal regime x lognormal interannual anomaly x AR(1) daily noise.

## Calibration (the only fitted quantities)
* Mean inflow 61 m3/s so that mean generation ~180 GWh/yr (middle of the published range).
* Spillway coefficient ~107 so that the 1-in-43-year annual maximum level is ~1058.2 m.

## Key results (see CSVs and figures)
See `outputs/policy_comparison.csv`, `scenario_results.csv`, `validation_checks.csv`.

## Limitations - read before using results
1. No real daily inflow, level, release or turbine data were available; the inflow series are synthetic.
   Replace `generate_inflow` with KenGen/TARDA/WRA records when you can get them.
2. Level-storage curve, tailwater, turbine curves, evaporation, rule curves and spill coefficient are assumed.
3. The simulated annual-energy spread (P5-P95 ~93-298 GWh) is wider than the two published years (129, 232 GWh);
   the 1-in-43-year level check only validates the upper tail. Shutdown (drought) frequency is not validated
   and is probably understated - the real plant tripped in 2009.
4. The optimiser maximises Masinga energy only. It holds the reservoir ~4 m higher, which leaves less flood
   buffer and gives less dry-season release to downstream plants. Flood-control and cascade objectives
   are not modelled and must be added before any operational use.
5. The scan optimum sits at the edge of the grid (floor 10 m3/s, shift +3/+4 m); the true optimum may lie beyond it.
