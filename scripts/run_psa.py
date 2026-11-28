"""PSA (N draws), CEAC/CEAF, EVPI, and one-way tornado for the base-case networks.

Reads results/base.json for the networks; writes results/psa.json and results/owsa.json.
    python -W ignore scripts/run_psa.py [N]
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

from daed import params, psa  # noqa: E402
from run_base import setup  # noqa: E402

RES = ROOT / "results"
SIZES = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]


def main(n: int) -> None:
    t0 = time.time()
    base = json.loads((RES / "base.json").read_text())
    rows = {r["p"]: r for r in base["rows"]}
    nets = [psa.Network(f"{p} hubs", rows[p]["open"]) for p in SIZES if p in rows]
    v0 = params.base()
    d, w, hubs, dist, R, pr, ws = setup(v0)
    ev = psa.Evaluator(v0, pr, "base", ws, w, dist, nets, calls=d.calls)

    # base-case check through the evaluator
    chk = ev.run(v0)
    print("evaluator base:", [(o.hubs, round(o.survivors, 2), round(o.icer)) for o in chk])

    # PSA
    draws = psa.draws_as_dicts(n)
    out = np.zeros((n, len(nets), 2))
    surv = np.zeros((n, len(nets)))
    for k, v in enumerate(draws):
        for m, o in enumerate(ev.run(v)):
            out[k, m] = (o.cost, o.qalys)
            surv[k, m] = o.survivors
        if (k + 1) % 500 == 0:
            print(f"  {k+1}/{n} draws ({time.time()-t0:.0f}s)")
    wtps = np.arange(0, 60_001, 1_000, dtype=float)
    summ = psa.summarise(out, [x.name for x in nets], wtps)
    # convergence: ICER of means using first half vs all
    half = out[: n // 2]
    summ["convergence_icer_half_vs_all_pct"] = (
        100 * ((half[..., 0].mean(0) / half[..., 1].mean(0)) / (out[..., 0].mean(0) / out[..., 1].mean(0)) - 1)).tolist()
    summ["survivors_mean"] = surv.mean(0).tolist()
    summ["survivors_ci"] = np.quantile(surv, [0.025, 0.975], axis=0).T.tolist()
    summ["n"] = n
    # EVPPI for the AED-use probability (non-parametric: bin draws by p_use quantile), and
    # population EVPI/EVPPI over a 10-year decision horizon discounted at 3.5%.
    pu = np.array([dr["p_aed_used"] for dr in draws])
    bins = np.quantile(pu, np.linspace(0, 1, 51))
    idx = np.clip(np.searchsorted(bins, pu, side="right") - 1, 0, 49)
    horizon = sum(1.035 ** -t for t in range(10))
    evppi = []
    for lam in (20_000, 25_000, 30_000, 35_000):
        nmb = np.concatenate([np.zeros((n, 1)), lam * out[..., 1] - out[..., 0]], axis=1)
        cond = np.array([nmb[idx == b].mean(0).max() for b in range(50) if (idx == b).any()])
        wts = np.array([(idx == b).mean() for b in range(50) if (idx == b).any()])
        evppi.append(float((cond * wts).sum() - nmb.mean(0).max()))
    summ["evppi_p_use_per_year"] = dict(zip(["20000", "25000", "30000", "35000"], evppi))
    summ["population_multiplier_10y"] = horizon
    summ["population_evpi_10y"] = {str(l): summ["evpi_per_year"][l // 1000] * horizon
                                   for l in (20_000, 25_000, 30_000, 35_000)}
    summ["population_evppi_p_use_10y"] = {k: v * horizon for k, v in summ["evppi_p_use_per_year"].items()}
    (RES / "psa.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    np.save(RES / "psa_draws.npy", out)

    # One-way (tornado) on the lowest-ICER network in the base case
    p_opt = base["frontier"][0]["p"]           # lowest-ICER network (first frontier point)
    p_star = min(SIZES, key=lambda p: abs(p - p_opt))
    m_star = [x.name for x in nets].index(f"{p_star} hubs")
    owsa = []
    for prm in params.PARAMS:
        if prm.dist == "fixed":
            continue
        lo, hi = prm.range_for_owsa()
        res = []
        for val in (lo, hi):
            v = dict(v0, **{prm.name: val})
            o = ev.run(v)[m_star]
            res.append({"value": val, "icer": o.icer, "nmb30k": o.nmb(30_000)})
        owsa.append({"param": prm.name, "flag": prm.flag, "base": prm.base, "low": res[0], "high": res[1],
                     "swing": abs(res[1]["icer"] - res[0]["icer"])})
    owsa.sort(key=lambda r: -r["swing"])
    (RES / "owsa.json").write_text(json.dumps({"network": f"{p_star} hubs", "base_icer": chk[m_star].icer,
                                               "rows": owsa}, indent=1), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("networks", "icer_of_means", "survivors_mean")}, indent=0))
    print("P(CE) at 20k/25k/30k/35k:", [[round(float(c), 3) for c in summ["ceac"][int(x / 1000)]] for x in (20_000, 25_000, 30_000, 35_000)])
    print("EVPI/yr at 20k/25k/30k/35k:", [round(summ["evpi_per_year"][k]) for k in (20, 25, 30, 35)])
    print("top tornado:", [(r["param"], round(r["low"]["icer"]), round(r["high"]["icer"])) for r in owsa[:8]])
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)
