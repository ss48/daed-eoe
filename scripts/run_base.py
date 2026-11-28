"""Base case: siting (greedy vs exact), cost-utility, efficiency frontier.

Writes results/base.json and results/base_summary.md. Run from daed_eoe/:
    python -W ignore scripts/run_base.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from daed import cea, data, model, network, pairs, params  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
CACHE = Path(__file__).resolve().parents[1] / "data" / "eoe" / "derived" / "pairs_cache.npz"
K_HOURS = 384
P_EXACT = list(range(1, 21)) + [25, 30, 40, 50, 60, 80, 100]
TOP = 25


def eligible(v: dict, d) -> tuple[np.ndarray, np.ndarray]:
    """Annual drone-eligible arrests per LSOA (bystander-witnessed, shockable, no public AED
    used; age-specific incidence) and annual attended OHCA calls per LSOA (drive sorties)."""
    share = v["frac_bystander_witnessed"] * v["frac_shockable_given_bw"] * (1 - v["frac_pad_used_bw"])
    return d.ohca_agestd * share, d.ohca_agestd * (96057 / 29241)


def setup(v: dict):
    d = data.demand()
    w, d.calls = eligible(v, d)
    hubs = data.candidate_sites()
    amb = data.candidate_sites(kinds=("ambulance_station", "emergency_department"))
    dist = model.nearest_distance_km(d.lonlat, amb.lonlat)
    R = pairs.max_radius_km(v)
    if CACHE.exists():
        z = np.load(CACHE)
        pr = pairs.Pairs(z["i"], z["j"], z["d_km"], z["bearing"], z["prohibited"], z["danger"], z["conditional"])
    else:
        pr = pairs.build_pairs(d.lonlat, hubs.lonlat, R, data.airspace_zones())
        np.savez(CACHE, i=pr.i, j=pr.j, d_km=pr.d_km, bearing=pr.bearing, prohibited=pr.prohibited,
                 danger=pr.danger, conditional=pr.conditional)
    ws = pairs.sample_weather(data.weather(), d.lonlat, K_HOURS)
    return d, w, hubs, dist, R, pr, ws


def instance(v, w, hubs, dist, pr, ws, policy="base"):
    cal = pairs.calibrate(v, dist, w)
    sel = np.flatnonzero(pr.mask(policy))
    g, av, tmed = pairs.pair_gain(v, pr, sel, ws, cal, return_parts=True)
    inst = network.Instance(pr.i[sel], pr.j[sel], g, w, len(hubs.name))
    return cal, sel, g, av, tmed, inst


def outcome_for(v, inst, open_hubs, av_by_pair, w, calls):
    """Evaluate a network on the FULL (unpruned) instance: each LSOA takes its best open hub."""
    arg, best = inst.best_hub(open_hubs)
    key = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(inst.i, inst.j))}
    av = np.array([av_by_pair[key[(i, h)]] if h >= 0 else 0.0 for i, h in enumerate(arg)])
    return cea.evaluate(v, len(open_hubs), w, best, av, calls), arg, best, av


def main() -> None:
    t0 = time.time()
    v = params.base()
    d, w, hubs, dist, R, pr, ws = setup(v)
    cal, sel, g, av, tmed, inst = instance(v, w, hubs, dist, pr, ws)
    pruned = network.prune(inst, top=TOP)
    order, curve = network.greedy(inst, p_max=len(hubs.name))        # greedy on the full instance

    rows = []
    for p in [p for p in P_EXACT if p <= len(order)]:
        t = time.time()
        ex_open, ex_obj, status = network.exact(pruned, p, time_limit=600, warm=order[:p])
        o_ex, *_ = outcome_for(v, inst, ex_open, av, w, d.calls)
        o_gr, *_ = outcome_for(v, inst, order[:p], av, w, d.calls)
        if o_gr.survivors > o_ex.survivors:      # pruning can only cost the MILP; keep the better
            ex_open, o_ex, status = order[:p], o_gr, status + "/greedy-better"
        rows.append({"p": p, "greedy_survivors": o_gr.survivors, "exact_survivors": o_ex.survivors,
                     "pruned_objective": ex_obj,
                     "gain_pct": 100 * (o_ex.survivors / o_gr.survivors - 1) if o_gr.survivors else 0,
                     "status": status, "secs": round(time.time() - t, 1), "open": ex_open,
                     "qalys": o_ex.qalys, "cost": o_ex.cost, "icer": o_ex.icer, "missions": o_ex.missions,
                     "parts": o_ex.cost_parts})
        print(f"p={p:3d} greedy {o_gr.survivors:6.2f} exact {o_ex.survivors:6.2f} survivors/yr  "
              f"cost {o_ex.cost/1e6:5.2f}M  ICER {o_ex.icer:9,.0f}  [{status}, {time.time()-t:.0f}s]")

    outs = [cea.Outcome(r["p"], r["exact_survivors"], r["qalys"], r["cost"], r["missions"], r["parts"]) for r in rows]
    front = cea.frontier(outs)
    # "No network" (NMB 0) is always an option: if every network has negative NMB the
    # optimal decision is not to fund one.
    none = cea.Outcome(0, 0.0, 0.0, 0.0, 0.0, {})
    best_nmb = {wtp: max([none] + outs, key=lambda o: o.nmb(wtp)).hubs for wtp in (20_000, 25_000, 30_000, 35_000)}

    res = {
        "inputs": {"lsoas": len(d), "population": float(d.pop.sum()), "ohca_eligible_per_year": float(w.sum()),
                   "candidates": len(hubs.name), "radius_km": R, "pairs": int(len(pr.i)),
                   "pairs_after_airspace": int(len(sel)), "k_hours": K_HOURS},
        "calibration": {"mu": cal.fit.mu, "sigma": cal.fit.sigma, "mean_check": cal.fit.mean_check,
                        "p90_check": cal.fit.p90_check, "s0": cal.s0},
        "availability_mean": float(av.mean()),
        "qalys_per_survivor": float(params.qalys_per_survivor(v)),
        "upper_bound_survivors_all_hubs": inst.objective(range(len(hubs.name))),
        "greedy_curve": curve,
        "rows": rows,
        "frontier": [{"p": o.hubs, "survivors": o.survivors, "qalys": o.qalys, "cost": o.cost,
                      "icer_vs_none": o.icer, "incremental_icer": inc} for o, inc in front],
        "nmb_optimal_p": best_nmb,
        "runtime_s": time.time() - t0,
    }
    (RES / "base.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("frontier:", [(f["p"], round(f["incremental_icer"])) for f in res["frontier"]])
    print("NMB-optimal p:", best_nmb, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
