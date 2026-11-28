"""Structural scenarios, reconciliation with Basu et al. (2026), thresholds, equity, validation.

Writes results/scenarios.json, waterfall.json, thresholds.json, equity.json, validation.json.
Scenario networks are re-optimised with greedy on the full instance; in the base case greedy
is within ~1% of the MILP at every size (results/base.json).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from daed import cea, data, model, network, pairs, params  # noqa: E402
from run_base import K_HOURS, eligible, instance, setup  # noqa: E402

RES = ROOT / "results"
WTP = 30_000
SIZES = list(range(1, 21)) + [25, 30, 40, 50, 60, 80, 100]
NONE = cea.Outcome(0, 0.0, 0.0, 0.0, 0.0, {})


def outcomes(v, inst, av, w, calls, sizes=SIZES):
    key = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(inst.i, inst.j))}
    order, _ = network.greedy(inst, max(sizes))
    res = []
    for p in sizes:
        if p > len(order):
            break
        arg, best = inst.best_hub(order[:p])
        bav = np.array([av[key[(i, h)]] if h >= 0 else 0.0 for i, h in enumerate(arg)])
        res.append((cea.evaluate(v, p, w, best, bav, calls), order[:p], arg, best))
    return res


def summary(name, outs):
    o15 = next(o for o, *_ in outs if o.hubs == 15)
    lo = min((t[0] for t in outs), key=lambda o: o.icer)
    star = max([NONE] + [t[0] for t in outs], key=lambda o: o.nmb(WTP))
    return {"scenario": name, "icer_15": o15.icer, "survivors_15": o15.survivors, "min_icer": lo.icer,
            "min_icer_p": lo.hubs, "nmb_opt_p_30k": star.hubs, "nmb_opt_nmb30k": star.nmb(WTP)}


def main() -> None:
    t0 = time.time()
    v0 = params.base()
    d, w, hubs, dist, R, pr, ws = setup(v0)
    calls = d.calls

    def run(v=v0, policy="base", w_=None, calls_=None, wss=ws, hub_mask=None):
        w_ = w if w_ is None else w_
        calls_ = calls if calls_ is None else calls_
        cal, sel, g, av, _, inst = instance(v, w_, hubs, dist, pr, wss, policy)
        if hub_mask is not None:
            m = hub_mask[inst.j]
            inst = network.Instance(inst.i[m], inst.j[m], inst.g[m], inst.w, inst.n_hubs)
            av = av[m]
        return outcomes(v, inst, av, w_, calls_), cal

    rows = []

    def scen(name, **kw):
        outs, _ = run(**kw)
        r = summary(name, outs)
        rows.append(r)
        print(f"{name:52s} ICER@15 {r['icer_15']:9,.0f}  min {r['min_icer']:9,.0f} (p={r['min_icer_p']:3d})  "
              f"NMB-opt@30k p={r['nmb_opt_p_30k']}  ({time.time()-t0:.0f}s)")
        return outs

    base_outs = scen("Base case")
    _, base_cal = run()
    share_all = 1 - v0["frac_ems_witnessed"]
    scen("All rhythms benefit (anchor 9.5%, non-EMS-witnessed)",
         v=dict(v0, survival_30d=0.095), w_=d.ohca_agestd * share_all)
    share_elig = w.sum() / d.ohca_agestd.sum()          # eligible share of treated OHCA (13.1%)
    scen("Crude (not age-specific) incidence", w_=d.pop * v0["incidence_per_100k"] / 1e5 * share_elig)
    scen("Airspace: also exclude aerodrome restriction zones", policy="strict")
    scen("Airspace: ignored", policy="none")
    calm = pairs.WeatherSample(ws.hours, ws.point_of_lsoa, np.zeros_like(ws.wind), ws.wdir, np.zeros_like(ws.gust),
                               np.zeros_like(ws.precip), np.full_like(ws.temp, 15.0))
    scen("Still air, always flyable", wss=calm)
    scen("Cruise 80 km/h", v=dict(v0, drone_cruise_kmh=80.0))
    scen("Remote pilots 1:1 (CAA default)", v=dict(v0, hubs_per_seat=1.0))
    scen("Remote pilots 1:2", v=dict(v0, hubs_per_seat=2.0))
    scen("Remote pilots 1:10", v=dict(v0, hubs_per_seat=10.0))
    scen("Hubs on ambulance estate only",
         hub_mask=np.isin(hubs.kind, ["ambulance_station", "emergency_department"]))
    scen("England-average ambulance times", v=dict(v0, amb_mean_min=7.94, amb_p90_min=14.182))
    scen("AED used in 20% of deliveries", v=dict(v0, p_aed_used=0.20))
    scen("AED used in 50% (dispatcher referral)", v=dict(v0, p_aed_used=0.50))
    scen("Lower utility (blended 0.55, as Achana 2020)", v=dict(v0, utility_favourable=0.65, utility_unfavourable=0.15))
    scen("No downstream NHS costs for survivors", v=dict(v0, survivor_cost_gbp=0.0))
    scen("Shared with medical logistics (50% of fixed costs)", v=dict(v0, joint_use_share=0.5))
    scen("Combined: 50% use, 2-min arrival-to-shock, 1:10 pilots",
         v=dict(v0, p_aed_used=0.50, bystander_retrieve_apply_min=2.0 - v0["winch_min"], hubs_per_seat=10.0))
    scen("Combined + shared with logistics",
         v=dict(v0, p_aed_used=0.50, bystander_retrieve_apply_min=2.0 - v0["winch_min"], hubs_per_seat=10.0,
                joint_use_share=0.5))
    scen("Combined + shared, lower utility (0.55)",
         v=dict(v0, p_aed_used=0.50, bystander_retrieve_apply_min=2.0 - v0["winch_min"], hubs_per_seat=10.0,
                joint_use_share=0.5, utility_favourable=0.65, utility_unfavourable=0.15))
    (RES / "scenarios.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")

    # --- Reconciliation with Basu et al. 2026: start from their assumptions, add ours one at a time
    basu_w = d.ohca_agestd * 0.22
    basu = dict(v0, survival_30d=0.26, p_aed_used=1.0, favourable_fraction=1.0, utility_favourable=1.0,
                discount_rate=1e-9, survivor_cost_gbp=0.0, ems_to_shock_min=1.0, arp_clock_offset_min=0.0,
                bystander_retrieve_apply_min=2.0 - v0["winch_min"], programme_fixed_gbp=0.0, insurance_gbp=0.0,
                oncost_multiplier=1.0, aed_unit_gbp=0.0, pads_gbp=0.0, hubs_per_seat=17.0)
    steps = [("Basu et al. assumptions", basu, basu_w)]
    s1 = dict(basu, hubs_per_seat=v0["hubs_per_seat"], programme_fixed_gbp=v0["programme_fixed_gbp"],
              insurance_gbp=v0["insurance_gbp"], oncost_multiplier=v0["oncost_multiplier"],
              aed_unit_gbp=v0["aed_unit_gbp"], pads_gbp=v0["pads_gbp"])
    steps.append(("+ full operating costs (pilots 1:5, insurance, programme, AEDs)", s1, basu_w))
    s2 = dict(s1, ems_to_shock_min=v0["ems_to_shock_min"], arp_clock_offset_min=v0["arp_clock_offset_min"],
              bystander_retrieve_apply_min=v0["bystander_retrieve_apply_min"])
    steps.append(("+ UK timings (lone-bystander 4.6 min, crew 2 min, ARP clock)", s2, basu_w))
    s3 = dict(s2, survival_30d=v0["survival_30d"])
    steps.append(("+ eligible group and anchor (13.1%, 29.0%)", s3, w))
    s4 = dict(s3, p_aed_used=v0["p_aed_used"])
    steps.append(("+ observed AED use (0.33)", s4, w))
    s5 = dict(s4, favourable_fraction=v0["favourable_fraction"], utility_favourable=v0["utility_favourable"],
              discount_rate=v0["discount_rate"])
    steps.append(("+ utility weights and 3.5% discounting", s5, w))
    s6 = dict(s5, survivor_cost_gbp=v0["survivor_cost_gbp"])
    steps.append(("+ survivors' in-hospital NHS costs (= base case)", s6, w))
    wf = []
    for name, v, ww in steps:
        outs, _ = run(v=v, w_=ww)
        o15 = next(o for o, *_ in outs if o.hubs == 15)
        lo = min((t[0] for t in outs), key=lambda o: o.icer)
        wf.append({"step": name, "icer_15": o15.icer, "min_icer": lo.icer, "min_icer_p": lo.hubs})
        print(f"  waterfall: {name:62s} ICER@15 {o15.icer:9,.0f}  min {lo.icer:9,.0f}")
    (RES / "waterfall.json").write_text(json.dumps(wf, indent=1, default=float), encoding="utf-8")

    # --- thresholds on the lowest-ICER base network ------------------------------------
    o_min, hubs_min, *_ = min(base_outs, key=lambda t: t[0].icer)
    thr = {"network_hubs": o_min.hubs, "base_icer": o_min.icer}
    q_ps = float(params.qalys_per_survivor(v0))
    p0 = v0["p_aed_used"]
    s_per_p = o_min.survivors / p0
    pads_per_p = (o_min.missions / v0["sorties_per_ohca_call"]) * (29241 / 96057) * v0["pads_gbp"]
    c_fixed = o_min.cost - o_min.survivors * v0["survivor_cost_gbp"] - pads_per_p * p0
    for lam in (20_000, 25_000, 30_000, 35_000):
        den = s_per_p * (lam * q_ps - v0["survivor_cost_gbp"]) - pads_per_p
        thr[f"p_use_for_{lam}"] = c_fixed / den if den > 0 else float("inf")

    def icer_for(v):
        cal_, sel_, g_, av_, _, inst_ = instance(v, w, hubs, dist, pr, ws)
        key_ = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(inst_.i, inst_.j))}
        arg_, best_ = inst_.best_hub(hubs_min)
        bav_ = np.array([av_[key_[(i, h)]] if h >= 0 else 0.0 for i, h in enumerate(arg_)])
        return cea.evaluate(v, len(hubs_min), w, best_, bav_, calls).icer

    # total drone arrival-to-first-shock (winch + retrieval + attach), minutes
    thr["icer_by_arrival_to_shock_min"] = {
        f"{t:.1f}": icer_for(dict(v0, bystander_retrieve_apply_min=max(t - v0["winch_min"], 0.0)))
        for t in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, v0["winch_min"] + v0["bystander_retrieve_apply_min"])}
    thr["icer_by_dispatch_min"] = {f"{t:.1f}": icer_for(dict(v0, drone_dispatch_min=t)) for t in (1.0, 1.5, 2.3, 3.3)}
    (RES / "thresholds.json").write_text(json.dumps(thr, indent=1, default=float), encoding="utf-8")
    print("thresholds:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in thr.items()
                          if k.startswith("p_use")}, thr["icer_by_arrival_to_shock_min"])

    # --- equity: the lowest-ICER base network -----------------------------------------
    o, open_hubs, arg, best = o_min, hubs_min, *min(base_outs, key=lambda t: t[0].icer)[2:]
    cov = arg >= 0
    eq = []
    for dec in range(1, 11):
        m = d.imd_decile == dec
        eq.append({"imd_decile": dec, "population": float(d.pop[m].sum()), "eligible_ohca_per_year": float(w[m].sum()),
                   "covered_pop_share": float(d.pop[m & cov].sum() / d.pop[m].sum()),
                   "survivors_per_year": float((w[m] * best[m]).sum()),
                   "survivors_per_million_pop": float(1e6 * (w[m] * best[m]).sum() / d.pop[m].sum()),
                   "survivors_per_million_covered": float(1e6 * (w[m] * best[m]).sum() / max(d.pop[m & cov].sum(), 1))})
    imd_rank = np.array([int(r["imd25_rank"]) for r in __import__("csv").DictReader(
        open(data.DERIVED / "eoe_lsoa_demand.csv", encoding="utf-8"))])
    order = np.argsort(imd_rank)
    cum = np.cumsum(d.pop[order])
    frac = np.empty(len(d))
    frac[order] = (cum - d.pop[order] / 2) / cum[-1]
    y = w * best / d.pop
    ci = 2 * np.cov(y, frac, aweights=d.pop)[0, 1] / np.average(y, weights=d.pop)
    tau_sp = base_cal.tau_p - v0["ems_to_shock_min"] - v0["arp_clock_offset_min"]
    qb = np.searchsorted(np.quantile(tau_sp, [0.2, 0.4, 0.6, 0.8]), tau_sp)
    by_q = [{"quintile": k + 1, "mean_spatial_delay_min": float(tau_sp[qb == k].mean()),
             "covered_pop_share": float(d.pop[(qb == k) & cov].sum() / d.pop[qb == k].sum()),
             "survivors_per_million_covered": float(1e6 * (w * best)[qb == k].sum() /
                                                    max(d.pop[(qb == k) & cov].sum(), 1))} for k in range(5)]
    (RES / "equity.json").write_text(json.dumps({
        "network_hubs": o.hubs, "imd_deciles": "national (England) IMD 2025 deciles", "by_decile": eq,
        "concentration_index": float(ci),
        "concentration_index_note": "rank from most to least deprived; negative = gain concentrated in deprived areas",
        "by_ambulance_delay_quintile": by_q}, indent=1), encoding="utf-8")
    print("equity CI:", round(float(ci), 3))

    # --- validation -----------------------------------------------------------------------
    x = model.lognormal_nodes(base_cal.fit.mu, base_cal.fit.sigma, 200)
    val = {"ambulance_mean_target": v0["amb_mean_min"], "ambulance_mean_model": base_cal.fit.mean_check,
           "ambulance_p90_target": v0["amb_p90_min"], "ambulance_p90_model": base_cal.fit.p90_check}
    wn = w / w.sum()
    val["survival_target"] = v0["survival_30d"]
    val["survival_model"] = float(base_cal.s0 * (wn * np.exp(-v0["decay_per_min"] * base_cal.tau_p)).sum()
                                  * np.exp(-v0["decay_per_min"] * x).mean())
    # External: drone-first share and time saved vs Schierbeck 2023 (first in 67%; median 3:14)
    sel = np.flatnonzero(pr.mask("base") & np.isin(pr.j, hubs_min))
    tau_amb = base_cal.tau_p - v0["ems_to_shock_min"]            # call -> ambulance arrival, minus X
    first, saved, wts = [], [], []
    rng = np.random.default_rng(5)
    xs = rng.lognormal(base_cal.fit.mu, base_cal.fit.sigma, 64)
    for k in sel:
        i = pr.i[k]
        if arg[i] != pr.j[k]:
            continue
        pt = ws.point_of_lsoa[i]
        wa = model.along_track_ms(ws.wind[pt], ws.wdir[pt], pr.bearing[k]) * 3.6
        wc = model.cross_track_ms(ws.wind[pt], ws.wdir[pt], pr.bearing[k]) * 3.6
        gs = np.sqrt(np.maximum(v0["drone_cruise_kmh"] ** 2 - wc ** 2, 0)) + wa
        ok = gs > 0.3 * v0["drone_cruise_kmh"]
        d_arr = v0["drone_dispatch_min"] + v0["climb_descent_min"] + v0["winch_min"] + 60 * pr.d_km[k] / gs[ok]
        a_arr = tau_amb[i] + xs
        diff = a_arr[None, :] - d_arr[:, None]
        first.append((diff > 0).mean())
        saved.append(np.median(diff[diff > 0]) if (diff > 0).any() else 0.0)
        wts.append(w[i])
    wts = np.array(wts)
    val["drone_first_share_model"] = float(np.average(first, weights=wts))
    val["drone_first_share_schierbeck2023"] = 37 / 55
    val["median_time_saved_min_model"] = float(np.average(saved, weights=wts))
    val["median_time_saved_min_schierbeck2023"] = 3 + 14 / 60
    val["missions_per_year"] = o.missions
    val["missions_per_hub_per_day"] = o.missions / o.hubs / 365
    lam_min = val["missions_per_hub_per_day"] / 1440
    val["p_hub_busy_on_request"] = float(1 - np.exp(-lam_min * 40))
    ws4 = pairs.sample_weather(data.weather(), d.lonlat, K_HOURS // 4, seed=11)
    _, _, _, av4, _, inst4 = instance(v0, w, hubs, dist, pr, ws4)
    val["k_hours"] = K_HOURS
    val["survivors_K"] = o.survivors
    val["survivors_K_quarter_independent"] = inst4.objective(open_hubs)
    (RES / "validation.json").write_text(json.dumps(val, indent=1), encoding="utf-8")
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in val.items()}, indent=0))
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
