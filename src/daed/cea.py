"""Cost-utility analysis (CHEERS 2022): costs, QALYs, ICERs, efficiency frontier, NMB.

Perspective: NHS and PSS. Unit of analysis: one year of network operation (annualised
capital plus running costs) against the lifetime discounted QALYs of the additional
30-day survivors it produces in that year, with their lifetime NHS costs. Comparator:
current care (EEAST response plus existing public-access AEDs, which are in the
calibrated baseline survival).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import params


@dataclass
class Outcome:
    hubs: int
    survivors: float          # additional 30-day survivors per year
    qalys: float
    cost: float               # GBP per year (incl. survivors' downstream NHS costs)
    missions: float
    cost_parts: dict

    @property
    def icer(self) -> float:
        return self.cost / self.qalys if self.qalys > 0 else float("inf")

    def nmb(self, wtp: float) -> float:
        return wtp * self.qalys - self.cost


def annual_cost(v: dict, hubs: int, missions: float, survivors: float, aed_uses: float = 0.0) -> tuple[float, dict]:
    """Annual cost of a network. Network-level fixed costs (hubs, aircraft, pilots,
    insurance, sites) are multiplied by ``joint_use_share``: the share charged to the AED
    service when infrastructure is shared with medical logistics (1 = sole use)."""
    if hubs == 0:
        return 0.0, {}
    js = v["joint_use_share"]
    # Seats are whole 24/7 rotas; ``continuous_seats`` (scenario only) removes the lumpiness.
    seats = hubs / v["hubs_per_seat"] if v.get("continuous_seats") else math.ceil(hubs / v["hubs_per_seat"])
    aircraft = hubs * v["aircraft_per_hub"]
    parts = {
        "Aircraft (amortised)": js * aircraft * v["airframe_gbp"] * v["amortisation"],
        "Aircraft maintenance and insurance": js * aircraft * (v["maintenance_gbp"] + v["insurance_gbp"]),
        "Docks/chargers (amortised)": js * hubs * v["charger_gbp"] * v["amortisation"],
        "Sites": js * hubs * v["site_gbp"],
        "AEDs (amortised) and pads": hubs * v["aed_unit_gbp"] * v["amortisation"] + aed_uses * v["pads_gbp"],
        "Remote pilots (incl. on-costs)": js * seats * v["fte_per_seat"] * v["operator_gbp"] * v["oncost_multiplier"],
        "Programme (dispatch integration, training, authorisation)": v["programme_fixed_gbp"],
        "Sorties flown": missions * v["mission_gbp"],
        "Survivors' in-hospital NHS costs": survivors * v["survivor_cost_gbp"],
    }
    return sum(parts.values()), parts


def evaluate(v: dict, hubs: int, w: np.ndarray, gain_best: np.ndarray, avail_best: np.ndarray,
             calls: np.ndarray | None = None) -> Outcome:
    """w: eligible OHCA per LSOA per year; gain_best/avail_best: survivors per eligible OHCA and
    flyable-feasible share from the LSOA's best open hub (0 if uncovered); calls: attended
    OHCA calls per LSOA per year (all rhythms and witness status), which drive sorties."""
    survivors = float((w * gain_best).sum())
    covered_calls = float(((calls if calls is not None else w) * avail_best).sum())
    missions = v["sorties_per_ohca_call"] * covered_calls
    # AED applied (pads used) in treated arrests reached first: treated/attended ratio x p_use
    aed_uses = covered_calls * (29241 / 96057) * v["p_aed_used"]
    q = survivors * float(params.qalys_per_survivor(v))
    c, parts = annual_cost(v, hubs, missions, survivors, aed_uses)
    return Outcome(hubs, survivors, q, c, missions, parts)


def frontier(outs: list[Outcome]) -> list[tuple[Outcome, float]]:
    """Efficiency frontier with strong and extended dominance removed.
    Returns [(outcome, incremental ICER vs previous frontier point)], starting from
    'no network' (cost 0, QALY 0)."""
    pts = sorted([o for o in outs if o.qalys > 0], key=lambda o: o.cost)
    # strong dominance: drop any point with fewer QALYs than a cheaper one
    nd = []
    for o in pts:
        if not nd or o.qalys > nd[-1].qalys:
            nd.append(o)
    # extended dominance: ICERs must increase along the frontier
    front = [Outcome(0, 0, 0, 0, 0, {})] + nd
    changed = True
    while changed:
        changed = False
        for k in range(1, len(front) - 1):
            a, b, c = front[k - 1], front[k], front[k + 1]
            if (b.cost - a.cost) / (b.qalys - a.qalys) > (c.cost - b.cost) / (c.qalys - b.qalys):
                front.pop(k)
                changed = True
                break
    out = []
    for k in range(1, len(front)):
        a, b = front[k - 1], front[k]
        out.append((b, (b.cost - a.cost) / (b.qalys - a.qalys)))
    return out
