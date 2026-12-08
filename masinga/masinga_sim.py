"""
Masinga reservoir & hydropower operations simulator (daily time step).

Public facts used (KenGen, Wikipedia, press releases):
  * 2 x 20 MW Kaplan units, commissioned 1981, max head ~49 m
  * Full supply level 1056.5 m, min operating level 1037 m
  * Total storage 1.56 bn m3, surface area 120 km2 at full supply level
  * Spillway over the dam + bottom outlet; record level 1058.22 m (May 2024)

Everything else (level-storage shape, turbine curves, evaporation, tailwater,
rule curves, inflow statistics) is an ASSUMPTION and lives in `Config` so it can
be replaced with real KenGen / TARDA / WRA data.

All simulation functions are vectorised across "traces" (independent inflow
sequences and/or policy variants) so that Monte Carlo runs are fast.
"""
from dataclasses import dataclass, field, replace
import numpy as np

RHO, G = 1000.0, 9.81
DAY = 86400.0


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class Config:
    # ---- reservoir (public: full level, min level, capacity, area) ----
    h_full: float = 1056.5          # m, full supply level
    h_min: float = 1037.0           # m, minimum operating level (plant trips)
    h_restart: float = 1037.5       # m, restart level (hysteresis)
    S_full: float = 1560e6          # m3, total storage at full supply level
    A_full: float = 120e6           # m2, surface area at full supply level
    h_bed: float = 1008.0           # m, ASSUMED effective bed level (shape param)
    h_outlet: float = 1020.0        # m, ASSUMED bottom-outlet invert (release floor)
    # ---- spillway (over the dam) ASSUMED ----
    spill_coef: float = 270.0       # Q = C * (h-h_full)^1.5  [m3/s]  (C = Cd*L*sqrt(2g)*2/3)
    # ---- evaporation (net of direct rain), mm/day by month (ASSUMED) ----
    evap_mm_day: tuple = (4.4, 4.8, 4.0, 2.0, 2.4, 3.6, 3.8, 4.4, 5.0, 4.4, 2.4, 3.6)
    # ---- powerhouse ----
    n_units: int = 2
    p_unit_max: float = 20e6        # W per unit (nameplate)
    h_tail: float = 1007.0          # m, tailwater (max head 49.5 m ~ published 49 m)
    q_unit_design: float = 58.0     # m3/s per unit at rated head (ASSUMED)
    q_unit_hyd_max: float = 72.0    # m3/s hydraulic limit per unit (ASSUMED)
    q_unit_min_frac: float = 0.30   # Kaplan min stable load, fraction of design
    k_loss: float = 2.0e-4          # head loss coeff: dh = k * Q_unit^2  [m per (m3/s)^2]
    eta_peak: float = 0.92          # peak turbine efficiency (ASSUMED)
    eta_curv: float = 0.35          # curvature of efficiency vs relative flow
    q_opt_rel: float = 0.85         # relative flow at peak efficiency
    eta_gen: float = 0.975          # generator
    eta_trf: float = 0.995          # step-up transformer
    # ---- environmental / downstream release (ASSUMED) ----
    q_env: float = 10.0             # m3/s minimum release to the Tana cascade
    # ---- operating policy (rule-curve hedging) ----
    # reference level by month (m): level at which release = mid-way floor..cap
    h_ref_month: tuple = (1050.0, 1048.0, 1045.0, 1045.0, 1049.0, 1052.0,
                          1053.0, 1052.0, 1050.0, 1048.0, 1048.0, 1049.0)
    shift: float = 0.0              # m, shift reference curve up (+, conservative) / down
    width: float = 10.0             # m, width of the hedging band (lower..upper curve)
    q_floor: float = 25.0           # m3/s target turbine flow at/below the lower curve
    q_cap_frac: float = 1.0         # fraction of turbine capacity used above upper curve
    greedy: bool = False            # True -> ignore rules, run at capacity whenever allowed


def seasonal_daily(monthly, n_days=365):
    """Smooth cyclic daily curve from 12 monthly mid-point values (linear, cyclic)."""
    monthly = np.asarray(monthly, float)
    mid = (np.arange(12) + 0.5) * 365.0 / 12.0
    x = np.arange(n_days) + 0.5
    xs = np.concatenate([mid - 365.0, mid, mid + 365.0])
    ys = np.concatenate([monthly, monthly, monthly])
    return np.interp(x, xs, ys)


# --------------------------------------------------------------------------
# Level-storage-area relationship (power-law hypsometry through the public anchors)
# --------------------------------------------------------------------------
class Hypsometry:
    """A(h) = A_full * ((h-h0)/D)^k ;  S(h) = S_full * ((h-h0)/D)^(k+1)

    k is fixed by requiring  S_full = A_full * D / (k+1)  (public total capacity and area).
    Above full supply the same curve is extended (reservoir surcharge).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.D = cfg.h_full - cfg.h_bed
        self.k1 = cfg.A_full * self.D / cfg.S_full      # = k+1
        self.k = self.k1 - 1.0

    def S(self, h):
        x = np.clip((np.asarray(h) - self.cfg.h_bed) / self.D, 0.0, None)
        return self.cfg.S_full * x ** self.k1

    def h(self, S):
        x = np.clip(np.asarray(S) / self.cfg.S_full, 0.0, None) ** (1.0 / self.k1)
        return self.cfg.h_bed + self.D * x

    def A(self, h):
        x = np.clip((np.asarray(h) - self.cfg.h_bed) / self.D, 0.0, None)
        return self.cfg.A_full * x ** self.k


# --------------------------------------------------------------------------
# Turbine / powerhouse
# --------------------------------------------------------------------------
def eta_turbine(q_rel, cfg: Config):
    return np.clip(cfg.eta_peak - cfg.eta_curv * (q_rel - cfg.q_opt_rel) ** 2, 0.5, cfg.eta_peak)


def unit_power(q_u, h_res, cfg: Config):
    """Electrical output [W] of ONE unit passing q_u [m3/s] at reservoir level h_res."""
    H = h_res - cfg.h_tail - cfg.k_loss * q_u ** 2
    eta = eta_turbine(q_u / cfg.q_unit_design, cfg) * cfg.eta_gen * cfg.eta_trf
    P = eta * RHO * G * q_u * np.maximum(H, 0.0)
    return np.minimum(P, cfg.p_unit_max), H


def powerhouse(q_target, h_res, on, cfg: Config):
    """Choose 1 or 2 units for a target total flow; return (Q_used, P_total_W, n_units, H_net).

    The flow is limited by (i) hydraulic capacity per unit and (ii) the 20 MW generator
    rating at high head. The unit commitment with the higher output is chosen.
    """
    q_min_u = cfg.q_unit_min_frac * cfg.q_unit_design
    H0 = np.maximum(h_res - cfg.h_tail, 1.0)
    eta_d = cfg.eta_peak * cfg.eta_gen * cfg.eta_trf
    q_cap_u = np.minimum(cfg.q_unit_hyd_max, cfg.p_unit_max / (eta_d * RHO * G * H0))  # generator limit
    q_cap_u = np.maximum(q_cap_u, q_min_u)

    # option 1: one unit
    q1 = np.clip(q_target, q_min_u, q_cap_u)
    p1, _ = unit_power(q1, h_res, cfg)
    # option 2: two units sharing flow
    q2u = np.clip(q_target / 2.0, q_min_u, q_cap_u)
    p2, _ = unit_power(q2u, h_res, cfg)
    two = (2 * p2 > p1) & (q_target > 2 * q_min_u * 0.999)
    Q = np.where(two, 2 * q2u, q1)
    P = np.where(two, 2 * p2, p1)
    n = np.where(two, 2, 1)
    Hn = h_res - cfg.h_tail - cfg.k_loss * np.where(two, q2u, q1) ** 2
    Q = np.where(on, Q, 0.0)
    P = np.where(on, P, 0.0)
    n = np.where(on, n, 0)
    return Q, P, n, Hn


# --------------------------------------------------------------------------
# Main simulation
# --------------------------------------------------------------------------
def simulate(q_in, cfg, start_level=None, return_series=True):
    """Simulate daily operations.

    q_in : array (T, N) of daily inflow [m3/s] (N independent traces).
    cfg  : Config, or a list of N Configs (one per trace, for policy scans). Only the
           policy fields (shift, width, q_floor, q_cap_frac, greedy) may differ in a list.
    Returns dict of arrays (T, N): level, q_turb, q_spill, q_release, P_MW, E_MWh, ...
    """
    q_in = np.asarray(q_in, float)
    T, N = q_in.shape
    cfgs = cfg if isinstance(cfg, (list, tuple)) else None
    base = cfgs[0] if cfgs else cfg
    hyp = Hypsometry(base)

    def vec(attr):
        return np.array([getattr(c, attr) for c in cfgs]) if cfgs else getattr(base, attr)

    shift, width = vec("shift"), vec("width")
    q_floor, q_cap_frac = vec("q_floor"), vec("q_cap_frac")
    greedy = np.asarray(vec("greedy"), bool) if cfgs else bool(base.greedy)

    h_ref_d = seasonal_daily(base.h_ref_month)             # (365,)
    evap_d = seasonal_daily(base.evap_mm_day) / 1000.0      # m/day

    S = np.full(N, hyp.S(start_level if start_level is not None
                         else base.h_ref_month[0] + 2.0), float)
    off = np.zeros(N, bool)

    keys = ["level", "q_turb", "q_spill", "q_outlet", "q_release", "P_MW",
            "E_MWh", "net_head", "units", "evap_m3s", "storage_Mm3"]
    out = {k: np.zeros((T, N)) for k in keys} if return_series else None
    wb_err = 0.0
    ny = T // 365
    nb = T // 30
    acc = dict(E_year=np.zeros((ny, N)), spill_year=np.zeros((ny, N)), rel_year=np.zeros((ny, N)),
               in_year=np.zeros((ny, N)), turb_year=np.zeros((ny, N)), shut_year=np.zeros((ny, N)),
               full_year=np.zeros((ny, N)), hmax_year=np.full((ny, N), -np.inf),
               hmin_year=np.full((ny, N), np.inf), hsum_year=np.zeros((ny, N)),
               rel30=np.zeros((nb, N)))

    for t in range(T):
        d = t % 365
        h = hyp.h(S)
        # --- trip / restart with hysteresis
        off = np.where(h <= base.h_min, True, np.where(h >= base.h_restart, False, off))
        on = ~off

        # --- release policy: linear hedging between lower and upper rule curve
        h_up = h_ref_d[d] + shift + width / 2.0
        h_lo = h_ref_d[d] + shift - width / 2.0
        f = np.clip((h - h_lo) / (h_up - h_lo), 0.0, 1.0)
        # turbine capacity at current head (approx) for the cap
        H0 = np.maximum(h - base.h_tail, 1.0)
        eta_d = base.eta_peak * base.eta_gen * base.eta_trf
        q_cap_u = np.minimum(base.q_unit_hyd_max, base.p_unit_max / (eta_d * RHO * G * H0))
        q_cap = base.n_units * q_cap_u * q_cap_frac
        q_tgt = q_floor + f * (q_cap - q_floor)
        q_tgt = np.where(greedy, base.n_units * q_cap_u, q_tgt)

        Qt, P, n, Hn = powerhouse(q_tgt, h, on, base)

        # --- release actually passing the dam (env flow through bottom outlet if needed)
        q_outlet = np.where(h > base.h_outlet, np.maximum(base.q_env - Qt, 0.0), 0.0)
        q_spill = base.spill_coef * np.maximum(h - base.h_full, 0.0) ** 1.5
        A = hyp.A(h)
        evap_vol = A * evap_d[d]                       # m3/day
        # limit releases so storage cannot go below the outlet invert volume
        S_floor = hyp.S(base.h_outlet)
        avail = (S - S_floor) / DAY + q_in[t] - evap_vol / DAY
        rel_want = Qt + q_outlet + q_spill
        scale = np.where(rel_want > np.maximum(avail, 0.0),
                         np.maximum(avail, 0.0) / np.maximum(rel_want, 1e-9), 1.0)
        Qt, q_outlet, q_spill = Qt * scale, q_outlet * scale, q_spill * scale
        # if the turbine flow was curtailed by lack of water, recompute power
        P = np.where(scale < 1.0, P * scale, P)

        S_new = S + (q_in[t] - Qt - q_outlet - q_spill) * DAY - evap_vol
        wb_err = max(wb_err, float(np.max(np.abs(
            (S_new - S) - ((q_in[t] - Qt - q_outlet - q_spill) * DAY - evap_vol)))))

        y = min(t // 365, ny - 1)
        acc["E_year"][y] += P / 1e6 * 24.0 / 1e3                      # GWh
        acc["spill_year"][y] += q_spill * DAY / 1e6                    # Mm3
        acc["rel_year"][y] += (Qt + q_outlet + q_spill) * DAY / 1e6
        acc["in_year"][y] += q_in[t] * DAY / 1e6
        acc["turb_year"][y] += Qt * DAY / 1e6
        acc["shut_year"][y] += (n == 0)
        acc["full_year"][y] += (h >= base.h_full)
        acc["hmax_year"][y] = np.maximum(acc["hmax_year"][y], h)
        acc["hmin_year"][y] = np.minimum(acc["hmin_year"][y], h)
        acc["hsum_year"][y] += h
        if t // 30 < nb:
            acc["rel30"][t // 30] += (Qt + q_outlet + q_spill) / 30.0

        if return_series:
            out["level"][t] = h
            out["q_turb"][t] = Qt
            out["q_spill"][t] = q_spill
            out["q_outlet"][t] = q_outlet
            out["q_release"][t] = Qt + q_outlet + q_spill
            out["P_MW"][t] = P / 1e6
            out["E_MWh"][t] = P / 1e6 * 24.0
            out["net_head"][t] = Hn
            out["units"][t] = n
            out["evap_m3s"][t] = evap_vol / DAY
            out["storage_Mm3"][t] = S / 1e6
        S = np.maximum(S_new, 0.0)

    if return_series:
        out["max_wb_err_m3"] = wb_err
        out["q_in"] = q_in
        out["acc"] = acc
        return out
    return dict(acc=acc, max_wb_err_m3=wb_err)


# --------------------------------------------------------------------------
# Synthetic inflow generator
# --------------------------------------------------------------------------
# Relative monthly mean flow (shape only; normalised to 1.0). Bimodal Tana regime:
# long rains peak Apr-May, short rains Nov-Dec; low flow Feb-Mar and Aug-Sep.
# (Shape informed by the GRDC Garissa monthly regime: low Feb-Mar, sharp rise in April.)
SEASON_SHAPE = (0.75, 0.55, 0.70, 1.60, 2.00, 1.30, 0.95, 0.75, 0.65, 0.85, 1.50, 1.35)


def generate_inflow(n_years, n_traces, q_mean, seed=0, sigma_annual=0.28, phi_annual=0.30,
                    sigma_daily=0.80, phi_daily=0.90, multipliers=None):
    """Synthetic daily inflow [m3/s], shape (n_years*365, n_traces).

    flow = q_mean * annual_anomaly(year) * seasonal(doy) * exp(AR1 daily noise)
    Annual anomalies and daily noise are lognormal with unit mean.
    multipliers : optional array (n_years,) or (n_years, n_traces) applied on top (scenarios).
    """
    rng = np.random.default_rng(seed)
    shape = np.asarray(SEASON_SHAPE, float)
    shape = shape / shape.mean()
    seas = seasonal_daily(shape)
    seas = seas / seas.mean()

    z = rng.standard_normal((n_years, n_traces))
    a = np.zeros_like(z)
    a[0] = z[0]
    for y in range(1, n_years):
        a[y] = phi_annual * a[y - 1] + np.sqrt(1 - phi_annual ** 2) * z[y]
    anom = np.exp(sigma_annual * a - 0.5 * sigma_annual ** 2)
    if multipliers is not None:
        m = np.asarray(multipliers, float)
        anom = anom * (m[:, None] if m.ndim == 1 else m)

    T = n_years * 365
    e = rng.standard_normal((T, n_traces))
    x = np.zeros((T, n_traces))
    x[0] = e[0]
    c = np.sqrt(1 - phi_daily ** 2)
    for t in range(1, T):
        x[t] = phi_daily * x[t - 1] + c * e[t]
    noise = np.exp(sigma_daily * x - 0.5 * sigma_daily ** 2)

    year_idx = np.repeat(np.arange(n_years), 365)
    doy = np.tile(np.arange(365), n_years)
    q = q_mean * anom[year_idx] * seas[doy][:, None] * noise
    return q


# --------------------------------------------------------------------------
# Metrics (from accumulators, so series are optional)
# --------------------------------------------------------------------------
def annual_metrics(out, cfg, spinup_years=2):
    """Per-trace metrics ignoring the first `spinup_years`. Returns dict of arrays."""
    a = out["acc"]
    sl = slice(spinup_years, None)
    E = a["E_year"][sl]                                  # (yrs, N) GWh
    yrs = E.shape[0]
    nb0 = spinup_years * 365 // 30
    rel30 = a["rel30"][nb0:]
    return dict(
        annual_GWh=E,
        mean_GWh=E.mean(axis=0),
        p10_GWh=np.percentile(E, 10, axis=0),
        min_GWh=E.min(axis=0),
        capacity_factor=E.mean(axis=0) * 1e3 / (8760 * cfg.n_units * cfg.p_unit_max / 1e6),
        spill_Mm3_yr=a["spill_year"][sl].mean(axis=0),
        release_Mm3_yr=a["rel_year"][sl].mean(axis=0),
        inflow_Mm3_yr=a["in_year"][sl].mean(axis=0),
        shutdown_days_yr=a["shut_year"][sl].mean(axis=0),
        years_with_shutdown=(a["shut_year"][sl] > 0).mean(axis=0),
        days_at_full_pct=100.0 * a["full_year"][sl].sum(axis=0) / (365.0 * yrs),
        annual_max_level=a["hmax_year"][sl],             # (yrs, N)
        annual_min_level=a["hmin_year"][sl],
        min_level=a["hmin_year"][sl].min(axis=0),
        max_level=a["hmax_year"][sl].max(axis=0),
        mean_level=a["hsum_year"][sl].sum(axis=0) / (365.0 * yrs),
        kwh_per_m3=(E.sum(axis=0) * 1e6) / np.maximum(a["turb_year"][sl].sum(axis=0) * 1e6, 1.0),
        dry_release_p5=np.percentile(rel30, 5, axis=0),  # m3/s, 5th pct of 30-day mean release
    )
