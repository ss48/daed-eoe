"""Hub selection that maximises expected survivors: greedy and exact MILP.

Objective (a maximal expected-benefit location problem): choose p hubs to maximise
    sum_i w_i * max_{j open} g_ij
where w_i is the annual number of drone-eligible OHCA at LSOA i and g_ij the expected
survivors gained per OHCA when served from hub j (pairs.pair_gain). Each OHCA is
served by the single best open hub; dispatch conflicts are ignored and checked
separately (utilisation is reported, and is far below one sortie per hub-hour).

MILP:  max sum_ij w_i g_ij y_ij
       s.t. sum_j y_ij <= 1 (all i),  y_ij <= x_j (all ij),  sum_j x_j <= p,
            x binary, y in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pulp


@dataclass
class Instance:
    i: np.ndarray
    j: np.ndarray
    g: np.ndarray            # survivors per OHCA for the pair
    w: np.ndarray            # OHCA per year per LSOA
    n_hubs: int

    def objective(self, open_hubs) -> float:
        m = np.isin(self.j, list(open_hubs))
        best = np.zeros(len(self.w))
        np.maximum.at(best, self.i[m], self.g[m])
        return float((self.w * best).sum())

    def best_hub(self, open_hubs) -> tuple[np.ndarray, np.ndarray]:
        """Per LSOA: best open hub (-1 if none) and its gain."""
        m = np.isin(self.j, list(open_hubs))
        best = np.zeros(len(self.w))
        arg = np.full(len(self.w), -1)
        for k in np.flatnonzero(m):
            if self.g[k] > best[self.i[k]]:
                best[self.i[k]] = self.g[k]
                arg[self.i[k]] = self.j[k]
        return arg, best


def prune(inst: Instance, top: int = 25) -> Instance:
    """Keep each LSOA's ``top`` best pairs (by g) and drop zero-gain pairs. This is a
    heuristic reduction, not provably exact: an LSOA whose ``top`` best hubs are all closed
    loses gain in the pruned problem. Callers therefore re-evaluate solutions on the full
    instance and compare with greedy run on the full instance (scripts/run_base.py)."""
    keep = np.zeros(len(inst.i), bool)
    order = np.lexsort((-inst.g, inst.i))
    i_sorted = inst.i[order]
    start = np.r_[0, np.flatnonzero(np.diff(i_sorted)) + 1]
    for s, e in zip(start, np.r_[start[1:], len(order)]):
        keep[order[s:min(e, s + top)]] = True
    keep &= inst.g > 0
    return Instance(inst.i[keep], inst.j[keep], inst.g[keep], inst.w, inst.n_hubs)


def greedy(inst: Instance, p_max: int) -> tuple[list[int], list[float]]:
    """Open hubs one at a time by largest marginal gain. Returns order and curve."""
    best = np.zeros(len(inst.w))
    opened: list[int] = []
    curve: list[float] = []
    for _ in range(min(p_max, inst.n_hubs)):
        marg = np.maximum(0.0, inst.w[inst.i] * (inst.g - best[inst.i]))
        gain = np.bincount(inst.j, weights=marg, minlength=inst.n_hubs)
        gain[opened] = -1
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        opened.append(j)
        m = inst.j == j
        np.maximum.at(best, inst.i[m], inst.g[m])
        curve.append(float((inst.w * best).sum()))
    return opened, curve


def exact(inst: Instance, p: int, time_limit: int = 600, gap: float = 1e-4,
          warm: list[int] | None = None) -> tuple[list[int], float, str]:
    """Solve the MILP for p hubs. Returns (open hubs, objective, solver status)."""
    prob = pulp.LpProblem("DAED", pulp.LpMaximize)
    hubs = np.unique(inst.j)
    x = {int(h): pulp.LpVariable(f"x{h}", cat="Binary") for h in hubs}
    y = [pulp.LpVariable(f"y{k}", lowBound=0, upBound=1) for k in range(len(inst.i))]
    prob += pulp.lpSum(float(inst.w[inst.i[k]] * inst.g[k]) * y[k] for k in range(len(y)))
    by_i: dict[int, list[int]] = {}
    for k, ii in enumerate(inst.i):
        by_i.setdefault(int(ii), []).append(k)
    for ks in by_i.values():
        prob += pulp.lpSum(y[k] for k in ks) <= 1
    for k in range(len(y)):
        prob += y[k] <= x[int(inst.j[k])]
    prob += pulp.lpSum(x.values()) <= p
    if warm:
        for h, var in x.items():
            var.setInitialValue(1 if h in warm else 0)
    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=gap, warmStart=bool(warm))
    prob.solve(solver)
    opened = [h for h, var in x.items() if (var.value() or 0) > 0.5]
    obj = inst.objective(opened)
    return opened, obj, pulp.LpStatus[prob.status]
