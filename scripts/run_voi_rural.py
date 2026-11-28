"""Value of information for the combined designs, and rural-weighted siting. Writes results/voi_rural.json.

1. Value of information under the combined-lever designs, where the decision is uncertain:
   EVPI per year and for the population over 10 years, and EVPPI (non-parametric binning)
   for the AED-use probability, the drone drop-to-shock interval and life-years per survivor.
   Uses the same draws and seeds as run_reconciliation.py, so P(cost-effective) is reproduced.
2. Rural-weighted siting: arrests in the two slowest quintiles of ambulance travel delay are
   weighted x2 or x4 in the siting objective; each network is then costed with the TRUE
   (unweighted) benefit, so the result is the price of prioritising slow-response areas.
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

from daed import cea, network, pairs, params, psa  # noqa: E402
from run_base import instance, outcome_for, setup  # noqa: E402
from run_reconciliation import min_icer  # noqa: E402

RES = ROOT / "results"
LAMS = (20_000, 25_000, 30_000, 35_000)
t0 = time.time()


def evppi(x: np.ndarray, nmb: np.ndarray, nbins: int = 50) -> float:
    bins = np.quantile(x, np.linspace(0, 1, nbins + 1))
    idx = np.clip(np.searchsorted(bins, x, side="right") - 1, 0, nbins - 1)
    cond = sum((idx == b).mean() * nmb[idx == b].mean(0).max() for b in range(nbins) if (idx == b).any())
    return float(max(cond - nmb.mean(0).max(), 0.0))


def main() -> None:
    v0 = params.base()
    d, w, hubs, dist, R, pr, ws = setup(v0)
    calls = d.calls
    out: dict = {}
    mult = json.loads((RES / "psa.json").read_text())["population_multiplier_10y"]

    # ---- 1. VOI on the combined designs ---------------------------------------------------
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
    p_use = rng.beta(20, 20, n_draws)
    drop = rng.gamma((1.5 / 0.4) ** 2, 0.4 ** 2 / 1.5, n_draws)
    life = np.array([dr["life_years"] for dr in draws])
    voi = {}
    for nm, vc_ in combos.items():
        _, order = min_icer(vc_, w, calls, hubs, dist, pr, ws, sizes=list(range(1, 21)) + [25, 30, 40])
        nets = [psa.Network(f"{p} hubs", order[:p]) for p in (10, 20, 30)]
        ev = psa.Evaluator(vc_, pr, "base", ws, w, dist, nets, calls=calls)
        arr = np.zeros((n_draws, len(nets), 2))
        for k_, dr in enumerate(draws):
            v = dict(dr, p_aed_used=float(p_use[k_]), bystander_retrieve_apply_min=float(drop[k_]),
                     hubs_per_seat=vc_["hubs_per_seat"], joint_use_share=vc_["joint_use_share"])
            for m_, o in enumerate(ev.run(v)):
                arr[k_, m_] = (o.cost, o.qalys)
            if k_ % 250 == 0:
                print(f"  {nm[:20]} draw {k_} ({time.time() - t0:.0f}s)", flush=True)
        r = {}
        for lam in LAMS:
            nmb = np.concatenate([np.zeros((n_draws, 1)), lam * arr[..., 1] - arr[..., 0]], axis=1)
            evpi = float(nmb.max(1).mean() - nmb.mean(0).max())
            r[str(lam)] = {"p_network": float((nmb.argmax(1) > 0).mean()),
                           "evpi_per_year": evpi, "evpi_population_10y": evpi * mult,
                           "evppi_population_10y": {"p_aed_used": evppi(p_use, nmb) * mult,
                                                    "drop_to_shock": evppi(drop, nmb) * mult,
                                                    "life_years": evppi(life, nmb) * mult}}
        voi[nm] = r
        print(nm, json.dumps(r["30000"]), flush=True)
    out["voi_combined"] = voi
    out["population_multiplier_10y"] = mult

    # ---- 2. Rural-weighted siting --------------------------------------------------------
    rural = {}
    for label, vv in (("base", v0), ("combined_shared", combos["Combined + shared with logistics"])):
        cal, sel, g, av, _, inst = instance(vv, w, hubs, dist, pr, ws)
        tau_sp = cal.tau_p - vv["ems_to_shock_min"] - vv["arp_clock_offset_min"]
        qb = np.searchsorted(np.quantile(tau_sp, [0.2, 0.4, 0.6, 0.8]), tau_sp)
        slow = qb >= 3                                     # quintiles 4 and 5
        rows = {}
        for alpha in (0, 1, 3):                            # weight 1 (base), 2, 4
            ww = w * (1 + alpha * slow)
            order, _ = network.greedy(network.Instance(inst.i, inst.j, inst.g, ww, inst.n_hubs), 40)
            best = None
            for p in list(range(1, 21)) + [25, 30, 40]:
                o, arg, bst, _ = outcome_for(vv, inst, order[:p], av, w, calls)
                if best is None or o.icer < best[0].icer:
                    best = (o, arg, bst)
            o, arg, bst = best
            cov = arg >= 0
            rows[f"weight_{1 + alpha}"] = {
                "min_icer": o.icer, "hubs": o.hubs, "survivors": o.survivors,
                "slow_coverage": float(d.pop[slow & cov].sum() / d.pop[slow].sum()),
                "slow_survivors": float((w * bst)[slow].sum()),
                "all_coverage": float(d.pop[cov].sum() / d.pop.sum())}
            print(label, alpha, rows[f"weight_{1 + alpha}"], flush=True)
        rural[label] = rows
    out["rural_weighted"] = rural

    (RES / "voi_rural.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
