"""Hub-to-demand pairs: geometry, airspace, weather sampling and expected benefit.

A pair (i, j) is LSOA centroid i served from candidate hub j. Pairs are kept only if
the straight-line leg is within the still-air energy radius at the design temperature
(an upper bound; the hourly wind check below is binding). Each pair carries airspace
flags; the weather dimension is a fixed random sample of K hours from the ERA5 record,
shared across the region so spatial correlation in the weather is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aircraft import AIR8_BATTERY, AIR8_ENVELOPE, AIR8_POWER

from . import model


def max_radius_km(v: dict, temp_c: float | None = None) -> float:
    """Still-air radius: out with payload, back empty, reserve held back."""
    t = v["design_temp_c"] if temp_c is None else temp_c
    e = (1 - v["energy_reserve"]) * AIR8_BATTERY.usable_energy_wh(t, AIR8_ENVELOPE)
    return e / (AIR8_POWER.energy_per_km(v["payload_kg"]) + AIR8_POWER.energy_per_km(0.0))


@dataclass
class Pairs:
    i: np.ndarray            # LSOA index
    j: np.ndarray            # hub index
    d_km: np.ndarray
    bearing: np.ndarray
    prohibited: np.ndarray   # crosses a PROHIBITED zone
    danger: np.ndarray       # crosses a TIME_VARYING (danger area) zone
    conditional: np.ndarray  # crosses a CONDITIONAL zone (aerodrome FRZ etc.)

    def mask(self, policy: str) -> np.ndarray:
        """Airspace policy: 'base' excludes prohibited and danger areas;
        'strict' also excludes conditional zones; 'none' ignores airspace."""
        if policy == "none":
            return np.ones(len(self.i), bool)
        m = ~self.prohibited & ~self.danger
        return m & ~self.conditional if policy == "strict" else m


def build_pairs(demand_ll: np.ndarray, hub_ll: np.ndarray, radius_km: float, zones) -> Pairs:
    from .airspace import crosses_zone
    p, h = model.local_km(demand_ll), model.local_km(hub_ll)
    I, J, D = [], [], []
    for a in range(0, len(p), 1000):
        d = np.sqrt(((p[a:a + 1000, None, :] - h[None, :, :]) ** 2).sum(-1))
        ii, jj = np.nonzero(d <= radius_km)
        I.append(ii + a)
        J.append(jj)
        D.append(d[ii, jj])
    i, j, dk = np.concatenate(I), np.concatenate(J), np.concatenate(D)
    brg = model.bearing_deg(hub_ll[j], demand_ll[i])
    flags = {c: np.zeros(len(i), bool) for c in ("PROHIBITED", "TIME_VARYING", "CONDITIONAL")}
    for z in zones:
        cls = z.restriction.name
        if cls not in flags:
            continue
        lo_lon = min(x for r in z.rings for x, _ in r)
        hi_lon = max(x for r in z.rings for x, _ in r)
        lo_lat = min(y for r in z.rings for _, y in r)
        hi_lat = max(y for r in z.rings for _, y in r)
        a, b = hub_ll[j], demand_ll[i]
        near = ((np.minimum(a[:, 0], b[:, 0]) <= hi_lon) & (np.maximum(a[:, 0], b[:, 0]) >= lo_lon) &
                (np.minimum(a[:, 1], b[:, 1]) <= hi_lat) & (np.maximum(a[:, 1], b[:, 1]) >= lo_lat))
        for k in np.flatnonzero(near & ~flags[cls]):
            if crosses_zone(tuple(a[k]), tuple(b[k]), z):
                flags[cls][k] = True
    return Pairs(i, j, dk, brg, flags["PROHIBITED"], flags["TIME_VARYING"], flags["CONDITIONAL"])


@dataclass
class WeatherSample:
    hours: np.ndarray        # (K,) indices into the record
    point_of_lsoa: np.ndarray
    wind: np.ndarray         # (P, K) m/s
    wdir: np.ndarray
    gust: np.ndarray
    precip: np.ndarray
    temp: np.ndarray


def sample_weather(w, demand_ll: np.ndarray, k: int, seed: int = 7) -> WeatherSample:
    rng = np.random.default_rng(seed)
    T = w.wind.shape[1]
    ok = np.isfinite(w.wind).all(0) & np.isfinite(w.wdir).all(0) & np.isfinite(w.gust).all(0)
    hours = rng.choice(np.flatnonzero(ok), size=k, replace=False)
    dp, gp = model.local_km(demand_ll), model.local_km(w.lonlat)
    pt = np.argmin(((dp[:, None, :] - gp[None, :, :]) ** 2).sum(-1), axis=1)
    def pick(a, fill="median"):
        x = a[:, hours].copy()
        bad = ~np.isfinite(x)
        if bad.any():          # fill a missing value with that point's median over the record, not 0
            med = np.nanmedian(a, axis=1) if fill == "median" else np.zeros(len(a))
            x[bad] = np.broadcast_to(med[:, None], x.shape)[bad]
        return x
    return WeatherSample(hours, pt, pick(w.wind), pick(w.wdir), pick(w.gust), pick(w.precip, "zero"), pick(w.temp))


@dataclass(frozen=True)
class Calibrated:
    tau_p: np.ndarray        # tau' per LSOA: spatial + ARP clock offset + crew kerb-to-first-shock
    s0: float
    H: model.HTable
    fit: model.AmbulanceFit


def calibrate(v: dict, dist_to_base_km: np.ndarray, w_ohca: np.ndarray) -> Calibrated:
    tau = v["amb_spatial_share"] * 60 * v["road_circuity"] * dist_to_base_km / v["amb_speed_kmh"]
    fit = model.calibrate_ambulance(tau, w_ohca, v["amb_mean_min"], v["amb_p90_min"])
    x = model.lognormal_nodes(fit.mu, fit.sigma)
    # AmbSYS times run from the ARP clock start; the drone clock runs from call connect, so the
    # ambulance is put on the same clock by adding the offset (Methods).
    tau_p = tau + v["arp_clock_offset_min"] + v["ems_to_shock_min"]
    s0 = model.calibrate_s0(tau_p, w_ohca, v["decay_per_min"], x, v["survival_30d"])
    return Calibrated(tau_p, s0, model.h_table(v["decay_per_min"], x), fit)


def pair_gain(v: dict, pr: Pairs, sel: np.ndarray, ws: WeatherSample, cal: Calibrated,
              return_parts: bool = False, chunk: int = 8000):
    """Expected 30-day survivors gained per drone-eligible OHCA, for pairs ``sel``.

    Averages over the K weather hours. In an unflyable hour, or one where the sortie is
    not energy-feasible, the gain is zero (the crew still arrives; no harm modelled).
    Processed in chunks of pairs to bound memory at (chunk x K)."""
    sel = np.asarray(sel)
    parts = [_pair_gain(v, pr, sel[a:a + chunk], ws, cal) for a in range(0, len(sel), chunk)]
    g = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
    if return_parts:
        return g, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
    return g


def _pair_gain(v: dict, pr: Pairs, sel: np.ndarray, ws: WeatherSample, cal: Calibrated):
    i, d, brg = pr.i[sel], pr.d_km[sel], pr.bearing[sel]
    pt = ws.point_of_lsoa[i]
    W, WD, G, PR, TC = ws.wind[pt], ws.wdir[pt], ws.gust[pt], ws.precip[pt], ws.temp[pt]
    vc = v["drone_cruise_kmh"]
    wa = model.along_track_ms(W, WD, brg[:, None]) * 3.6          # km/h, + is tailwind outbound
    wc = model.cross_track_ms(W, WD, brg[:, None]) * 3.6          # km/h, magnitude
    # Wind triangle: the aircraft crabs into the crosswind, so ground speed along track is
    # sqrt(Vc^2 - Wc^2) + Wa (outbound) and sqrt(Vc^2 - Wc^2) - Wa (return).
    along = np.sqrt(np.maximum(vc * vc - wc * wc, 0.0))
    gs_out, gs_back = along + wa, along - wa
    icing = (TC <= v["icing_temp_c"]) & (PR > 0.1)
    fly = ((W <= v["max_wind_ms"]) & (G <= v["max_gust_ms"]) & (PR <= v["max_precip_mmh"]) & ~icing &
           (TC >= AIR8_ENVELOPE.min_temp_c) & (TC <= AIR8_ENVELOPE.max_temp_c) &
           (gs_out > 0.3 * vc) & (gs_back > 0.3 * vc))
    gs_out_s, gs_back_s = np.maximum(gs_out, 1e-3), np.maximum(gs_back, 1e-3)
    e_need = (AIR8_POWER.energy_per_km(v["payload_kg"]) * d[:, None] * vc / gs_out_s +
              AIR8_POWER.energy_per_km(0.0) * d[:, None] * vc / gs_back_s + v["hover_climb_wh"])
    # battery derating per hour: E_use(T) = DoD E_nom f_T(T), clipped to the envelope
    fT = np.clip(1 - AIR8_BATTERY.temp_slope_per_c * (AIR8_BATTERY.reference_temp_c - TC),
                 AIR8_BATTERY.temp_factor_min, AIR8_BATTERY.temp_factor_max)
    e_have = (1 - v["energy_reserve"]) * AIR8_BATTERY.usable_dod * AIR8_BATTERY.nominal_energy_wh * fT
    feas = fly & (e_need <= e_have)
    t_drone = (v["drone_dispatch_min"] + v["climb_descent_min"] + v["winch_min"] +
               v["bystander_retrieve_apply_min"] + 60 * d[:, None] / gs_out_s)
    tp = cal.tau_p[i][:, None]
    h = np.where(feas, cal.H(t_drone - tp), 0.0)
    g = v["p_aed_used"] * cal.s0 * np.exp(-v["decay_per_min"] * cal.tau_p[i]) * h.mean(1)
    return g, feas.mean(1), np.median(t_drone, 1)
