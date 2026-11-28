"""Reconciliation and extension analyses. Writes results/reconciliation.json.

1. Shapley (order-independent) decomposition of log(lowest ICER) between Basu et al.'s
   assumptions and the base case, over the six steps of the reconciliation (2^6 subsets).
2. Like-for-like external comparison with Schierbeck 2023: flyable, energy-feasible hours
   only, reported by flight-distance band.
3. Scenarios: survival anchor 26% (public-AED cases removed); continuous remote-pilot seats.
4. PSA on the favourable combined scenarios (with and without shared use): P(CE) and ICERs.
5. EVPPI for the drone arrival-to-shock and crew arrival-to-shock intervals (base PSA draws).

Shapley runs use K = 96 weather hours (sampling error ~4%) to keep 64 re-optimisations tractable.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from daed import cea, data, model, network, pairs, params, psa  # noqa: E402
from run_base import instance, setup  # noqa: E402

RES = ROOT / "results"
SIZES = list(range(1, 21)) + [25, 30]
t0 = time.time()


def min_icer(v, w, calls, hubs, dist, pr, ws, sizes=SIZES):
    _, _, _, av, _, inst = instance(v, w, hubs, dist, pr, ws)
    key = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(inst.i, inst.j))}
    order, _ = network.greedy(inst, max(sizes))
    best = None
    for p in sizes:
        arg, g = inst.best_hub(order[:p])
        bav = np.array([av[key[(i, h)]] if h >= 0 else 0.0 for i, h in enumerate(arg)])
        o = cea.evaluate(v, p, w, g, bav, calls)
        if best is None or o.icer < best.icer:
            best = o
    return best, order


def main() -> None:
    v0 = params.base()
    d, w, hubs, dist, R, pr, ws384 = setup(v0)
    calls = d.calls
    out: dict = {}
    ws96 = pairs.sample_weather(data.weather(), d.lonlat, 96, seed=7)

    # ---- 1. Shapley decomposition --------------------------------------------------
    basu = dict(v0, survival_30d=0.26, p_aed_used=1.0, favourable_fraction=1.0, utility_favourable=1.0,
                discount_rate=1e-9, survivor_cost_gbp=0.0, ems_to_shock_min=1.0, arp_clock_offset_min=0.0,
                bystander_retrieve_apply_min=2.0 - v0["winch_min"], programme_fixed_gbp=0.0, insurance_gbp=0.0,
                oncost_multiplier=1.0, aed_unit_gbp=0.0, pads_gbp=0.0, hubs_per_seat=17.0)
    steps = {
        "Full operating costs": ["hubs_per_seat", "programme_fixed_gbp", "insurance_gbp", "oncost_multiplier",
                                 "aed_unit_gbp", "pads_gbp"],
        "UK timings (crew 2 min, ARP clock offset, lone-bystander drop-to-shock)":
            ["ems_to_shock_min", "arp_clock_offset_min", "bystander_retrieve_apply_min"],
        "Eligible group and anchor": ["survival_30d", "__w__"],
        "Observed AED use": ["p_aed_used"],
        "QALY weighting and discounting": ["favourable_fraction", "utility_favourable", "discount_rate"],
        "Survivors' NHS costs": ["survivor_cost_gbp"],
    }
    names = list(steps)
    cache = {}
    for mask in itertools.product([0, 1], repeat=len(names)):
        v = dict(basu)
        ww = d.ohca_agestd * 0.22
        for on, nm in zip(mask, names):
            if on:
                for key in steps[nm]:
                    if key == "__w__":
                        ww = w
                    else:
                        v[key] = v0[key]
        o, _ = min_icer(v, ww, calls, hubs, dist, pr, ws96)
        cache[mask] = math.log(o.icer)
        print(f"  subset {mask} ICER {o.icer:,.0f} ({time.time()-t0:.0f}s)", flush=True)
    n = len(names)
    shap = {}
    for k, nm in enumerate(names):
        tot = 0.0
        for mask in cache:
            if mask[k]:
                continue
            on = list(mask)
            on[k] = 1
            s = sum(mask)
            wgt = math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
            tot += wgt * (cache[tuple(on)] - cache[mask])
        shap[nm] = tot
    lo, hi = cache[tuple([0] * n)], cache[tuple([1] * n)]
    out["shapley"] = {"start_icer": math.exp(lo), "end_icer": math.exp(hi), "k_hours": 96,
                      "log_contribution": shap,
                      "share_of_log_change": {k: v_ / (hi - lo) for k, v_ in shap.items()},
                      "multiplicative_factor": {k: math.exp(v_) for k, v_ in shap.items()}}
    print(json.dumps(out["shapley"], indent=1), flush=True)

    # ---- 2. Like-for-like external comparison ----------------------------------------
    base = json.loads((RES / "base.json").read_text())
    p_min = base["frontier"][0]["p"]
    open_hubs = next(r["open"] for r in base["rows"] if r["p"] == p_min)
    cal = pairs.calibrate(v0, dist, w)
    ws = ws384
    sel = np.flatnonzero(pr.mask("base") & np.isin(pr.j, open_hubs))
    _, _, _, _, _, inst = instance(v0, w, hubs, dist, pr, ws)
    arg, _ = inst.best_hub(open_hubs)
    rng = np.random.default_rng(5)
    xs = rng.lognormal(cal.fit.mu, cal.fit.sigma, 200)
    tau_amb = cal.tau_p - v0["ems_to_shock_min"]
    bands = {"0-5 km": (0, 5), "5-10 km": (5, 10), "10-17 km": (10, 99), "all": (0, 99)}
    acc = {b: {"first": [], "saved": [], "w": []} for b in bands}
    from daed.aircraft import AIR8_BATTERY, AIR8_ENVELOPE, AIR8_POWER
    for k in sel:
        i = int(pr.i[k])
        if arg[i] != pr.j[k]:
            continue
        pt = ws.point_of_lsoa[i]
        W, WD, G, PR, TC = ws.wind[pt], ws.wdir[pt], ws.gust[pt], ws.precip[pt], ws.temp[pt]
        vc = v0["drone_cruise_kmh"]
        wa = model.along_track_ms(W, WD, pr.bearing[k]) * 3.6
        wc = model.cross_track_ms(W, WD, pr.bearing[k]) * 3.6
        along = np.sqrt(np.maximum(vc * vc - wc * wc, 0))
        go, gb = along + wa, along - wa
        icing = (TC <= v0["icing_temp_c"]) & (PR > 0.1)
        fT = np.clip(1 - AIR8_BATTERY.temp_slope_per_c * (AIR8_BATTERY.reference_temp_c - TC),
                     AIR8_BATTERY.temp_factor_min, AIR8_BATTERY.temp_factor_max)
        e_have = (1 - v0["energy_reserve"]) * AIR8_BATTERY.usable_dod * AIR8_BATTERY.nominal_energy_wh * fT
        gos, gbs = np.maximum(go, 1e-3), np.maximum(gb, 1e-3)
        e_need = (AIR8_POWER.energy_per_km(v0["payload_kg"]) * pr.d_km[k] * vc / gos +
                  AIR8_POWER.energy_per_km(0) * pr.d_km[k] * vc / gbs + v0["hover_climb_wh"])
        ok = ((W <= v0["max_wind_ms"]) & (G <= v0["max_gust_ms"]) & (PR <= v0["max_precip_mmh"]) & ~icing &
              (TC >= AIR8_ENVELOPE.min_temp_c) & (go > 0.3 * vc) & (gb > 0.3 * vc) & (e_need <= e_have))
        if not ok.any():
            continue
        d_arr = v0["drone_dispatch_min"] + v0["climb_descent_min"] + v0["winch_min"] + 60 * pr.d_km[k] / gos[ok]
        diff = (tau_amb[i] + xs)[None, :] - d_arr[:, None]
        for b, (a_, b_) in bands.items():
            if a_ <= pr.d_km[k] < b_:
                acc[b]["first"].append((diff > 0).mean())
                acc[b]["saved"].append(diff[diff > 0])
                acc[b]["w"].append(w[i])
    ext = {}
    for b, z in acc.items():
        if not z["w"]:
            continue
        wts = np.array(z["w"])
        allsaved = np.concatenate([s_ for s_ in z["saved"] if len(s_)])
        ext[b] = {"drone_first_share": float(np.average(z["first"], weights=wts)),
                  "median_time_saved_when_first_min": float(np.median(allsaved)) if len(allsaved) else None,
                  "iqr_time_saved_min": [float(np.quantile(allsaved, 0.25)), float(np.quantile(allsaved, 0.75))]
                  if len(allsaved) else None,
                  "eligible_ohca_per_year": float(wts.sum())}
    ext["schierbeck2023"] = {"drone_first_share": 37 / 55, "median_time_saved_min": 3 + 14 / 60,
                             "iqr_time_saved_min": [1 + 42 / 60, 5 + 42 / 60],
                             "note": "conditional on deployment and delivery"}
    out["external_comparison_flyable"] = ext
    print(json.dumps(ext, indent=1), flush=True)

    # ---- 3. Scenarios: anchor 26%, continuous seats ---------------------------------------
    sc = {}
    for nm, v in (("Survival anchor 26% (public-AED cases removed)", dict(v0, survival_30d=0.26)),
                  ("Continuous remote-pilot seats (no rota rounding)", dict(v0, continuous_seats=1))):
        o, _ = min_icer(v, w, calls, hubs, dist, pr, ws384, sizes=list(range(1, 21)) + [25, 30, 40])
        sc[nm] = {"min_icer": o.icer, "min_icer_p": o.hubs, "survivors": o.survivors}
        print(nm, sc[nm], flush=True)
    out["scenarios_extra"] = sc
    out["s0_base"] = cal.s0

    # ---- 4. PSA on combined scenarios ----------------------------------------------------
    combos = {
        "Combined (50% use, 2-min drop-to-shock, 1:10 pilots)":
            dict(v0, p_aed_used=0.50, bystander_retrieve_apply_min=2.0 - v0["winch_min"], hubs_per_seat=10.0),
        "Combined + shared with logistics":
            dict(v0, p_aed_used=0.50, bystander_retrieve_apply_min=2.0 - v0["winch_min"], hubs_per_seat=10.0,
                 joint_use_share=0.5),
    }
    n_draws = 2000
    draws = psa.draws_as_dicts(n_draws, seed=4242)
    rng = np.random.default_rng(99)
    p_use = rng.beta(20, 20, n_draws)                       # 20/40 after dispatcher education
    drop = rng.gamma((1.5 / 0.4) ** 2, 0.4 ** 2 / 1.5, n_draws)   # mean 1.5 min (+0.5 winch = 2.0)
    psa_out = {}
    for nm, vc_ in combos.items():
        o_best, order = min_icer(vc_, w, calls, hubs, dist, pr, ws384, sizes=list(range(1, 21)) + [25, 30, 40])
        sizes = [10, 20, 30]
        nets = [psa.Network(f"{p} hubs", order[:p]) for p in sizes]
        ev = psa.Evaluator(vc_, pr, "base", ws384, w, dist, nets, calls=calls)
        arr = np.zeros((n_draws, len(nets), 2))
        for k_, dr in enumerate(draws):
            v = dict(dr, p_aed_used=float(p_use[k_]), bystander_retrieve_apply_min=float(drop[k_]),
                     hubs_per_seat=vc_["hubs_per_seat"], joint_use_share=vc_["joint_use_share"])
            for m_, o in enumerate(ev.run(v)):
                arr[k_, m_] = (o.cost, o.qalys)
        det = [ev.run(vc_)[m_] for m_ in range(len(nets))]
        res = {"networks": [x.name for x in nets], "deterministic_icer_vs_none": [o.icer for o in det],
               "icer_of_means": (arr[..., 0].mean(0) / arr[..., 1].mean(0)).tolist()}
        fr = cea.frontier(det)
        res["deterministic_frontier"] = [{"p": o.hubs, "incremental_icer": inc} for o, inc in fr]
        for lam in (20_000, 25_000, 30_000, 35_000):
            nmb = np.concatenate([np.zeros((n_draws, 1)), lam * arr[..., 1] - arr[..., 0]], axis=1)
            win = nmb.argmax(1)
            res[f"p_optimal_{lam}"] = {nm_: float((win == j).mean()) for j, nm_ in enumerate(["none"] + res["networks"])}
        psa_out[nm] = res
        print(nm, json.dumps(res)[:500], flush=True)
    out["psa_combined"] = psa_out

    # ---- 5. EVPPI for timing intervals from the base PSA ------------------------------------
    base_psa = np.load(RES / "psa_draws.npy")
    nb = base_psa.shape[0]
    bd = psa.draws_as_dicts(nb)
    ev_out = {}
    for prm in ("bystander_retrieve_apply_min", "ems_to_shock_min", "p_aed_used"):
        x = np.array([dr[prm] for dr in bd])
        bins = np.quantile(x, np.linspace(0, 1, 51))
        idx = np.clip(np.searchsorted(bins, x, side="right") - 1, 0, 49)
        r_ = {}
        for lam in (30_000, 50_000, 100_000):
            nmb = np.concatenate([np.zeros((nb, 1)), lam * base_psa[..., 1] - base_psa[..., 0]], axis=1)
            cond = sum((idx == b).mean() * nmb[idx == b].mean(0).max() for b in range(50) if (idx == b).any())
            r_[str(lam)] = float(cond - nmb.mean(0).max())
        ev_out[prm] = r_
    out["evppi_per_year"] = ev_out
    print(json.dumps(ev_out), flush=True)

    (RES / "reconciliation.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
