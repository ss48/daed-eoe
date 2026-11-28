"""Probabilistic and one-way sensitivity analysis for fixed networks.

For each parameter draw the whole chain is recomputed: ambulance calibration (via a
pre-solved grid over the spatial share, the only drawn input it depends on), survival
anchor S0, the H table, drone times, flyability and energy feasibility, best open hub
per LSOA, costs and QALYs. Networks are held at their base-case configuration, which
is the decision being evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cea, model, pairs, params


@dataclass
class Network:
    name: str
    hubs: list[int]


class Evaluator:
    def __init__(self, base_v: dict, pr: pairs.Pairs, policy: str, ws: pairs.WeatherSample,
                 w: np.ndarray, dist_km: np.ndarray, networks: list[Network], top: int = 3,
                 calls: np.ndarray | None = None):
        self.w, self.dist, self.ws, self.nets, self.calls = w, dist_km, ws, networks, calls
        sel = np.flatnonzero(pr.mask(policy))
        # Keep, per network and LSOA, the `top` nearest open hubs (nearest is a robust
        # proxy for best across draws; the best of `top` is taken per draw).
        keep = set()
        for net in networks:
            m = sel[np.isin(pr.j[sel], net.hubs)]
            order = np.lexsort((pr.d_km[m], pr.i[m]))
            mi = pr.i[m][order]
            start = np.r_[0, np.flatnonzero(np.diff(mi)) + 1]
            for s, e in zip(start, np.r_[start[1:], len(order)]):
                keep.update(m[order[s:min(e, s + top)]].tolist())
        self.idx = np.array(sorted(keep))
        self.pr = pr
        self.pi, self.pj = pr.i[self.idx], pr.j[self.idx]
        self.net_masks = [np.isin(self.pj, n.hubs) for n in networks]
        # ambulance fit on a grid of the spatial share
        self.phi = np.linspace(0, 0.6, 61)
        tau0 = 60 * base_v["road_circuity"] * dist_km / base_v["amb_speed_kmh"]
        fits = [model.calibrate_ambulance(f * tau0, w, base_v["amb_mean_min"], base_v["amb_p90_min"])
                for f in self.phi]
        self.mu = np.array([f.mu for f in fits])
        self.sig = np.array([f.sigma for f in fits])
        self.tau0 = tau0

    def _calibrated(self, v: dict) -> pairs.Calibrated:
        mu = float(np.interp(v["amb_spatial_share"], self.phi, self.mu))
        sg = float(np.interp(v["amb_spatial_share"], self.phi, self.sig))
        x = model.lognormal_nodes(mu, sg, 200)
        tau_p = v["amb_spatial_share"] * self.tau0 + v["arp_clock_offset_min"] + v["ems_to_shock_min"]
        s0 = model.calibrate_s0(tau_p, self.w, v["decay_per_min"], x, v["survival_30d"])
        return pairs.Calibrated(tau_p, s0, model.h_table(v["decay_per_min"], x, step=0.1),
                                model.AmbulanceFit(mu, sg, float("nan"), float("nan")))

    def run(self, v: dict) -> list[cea.Outcome]:
        cal = self._calibrated(v)
        g, av, _ = pairs.pair_gain(v, self.pr, self.idx, self.ws, cal, return_parts=True)
        outs = []
        n = len(self.w)
        for net, m in zip(self.nets, self.net_masks):
            best = np.zeros(n)
            bav = np.zeros(n)
            gi, ii, ai = g[m], self.pi[m], av[m]
            order = np.argsort(gi)            # ascending: later writes win -> best kept
            best[ii[order]] = gi[order]
            bav[ii[order]] = ai[order]
            outs.append(cea.evaluate(v, len(net.hubs), self.w, best, bav, self.calls))
        return outs


def draws_as_dicts(n: int, seed: int = 2029) -> list[dict]:
    s = params.sample(n, seed)
    return [{k: float(s[k][d]) for k in s} for d in range(n)]


def summarise(outs: np.ndarray, names: list[str], wtps: np.ndarray) -> dict:
    """outs: array (draws, networks, 2) of (cost, qalys)."""
    cost, q = outs[..., 0], outs[..., 1]
    res = {"networks": names, "mean_cost": cost.mean(0).tolist(), "mean_qalys": q.mean(0).tolist(),
           "icer_of_means": (cost.mean(0) / q.mean(0)).tolist(),
           "cost_ci": np.quantile(cost, [0.025, 0.975], axis=0).T.tolist(),
           "qaly_ci": np.quantile(q, [0.025, 0.975], axis=0).T.tolist()}
    ceac, ceaf_choice, evpi = [], [], []
    for lam in wtps:
        nmb = lam * q - cost                              # (draws, networks)
        nmb_all = np.concatenate([np.zeros((len(nmb), 1)), nmb], axis=1)   # col 0 = no network
        win = nmb_all.argmax(1)
        ceac.append([(win == k).mean() for k in range(nmb_all.shape[1])])
        ceaf_choice.append(int(nmb_all.mean(0).argmax()))
        evpi.append(float(nmb_all.max(1).mean() - nmb_all.mean(0).max()))
    res.update({"wtp": wtps.tolist(), "ceac": ceac, "optimal_by_expected_nmb": ceaf_choice,
                "evpi_per_year": evpi})
    return res
