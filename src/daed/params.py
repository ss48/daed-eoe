"""Parameter register: every model input, its base value, PSA distribution and source.

One table drives the base case, the probabilistic sensitivity analysis (PSA), the
one-way sensitivity analysis and the manuscript's input table, so they cannot drift
apart. ``flag`` is "sourced", "derived" or "ASSUMED"; anything ASSUMED is listed in
the paper's limitations and swept in the PSA.

Distributions (CHEERS 2022 / ISPOR practice): beta for probabilities, gamma or
lognormal for costs and durations, uniform where only a plausible range is known.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DERIVED = Path(__file__).resolve().parents[2] / "data" / "eoe" / "derived"


@dataclass(frozen=True)
class Param:
    name: str
    base: float
    dist: str                      # "fixed", "beta", "gamma", "lognormal", "uniform", "normal"
    a: float = float("nan")        # dist parameters (see sample())
    b: float = float("nan")
    unit: str = ""
    flag: str = "sourced"
    source: str = ""
    group: str = ""

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.dist == "fixed":
            return np.full(n, self.base)
        if self.dist == "beta":          # a = alpha, b = beta
            return rng.beta(self.a, self.b, n)
        if self.dist == "gamma":         # a = mean, b = sd
            k = (self.a / self.b) ** 2
            return rng.gamma(k, self.a / k, n)
        if self.dist == "lognormal":     # a = mean, b = sd (of the variable itself)
            s2 = np.log(1 + (self.b / self.a) ** 2)
            return rng.lognormal(np.log(self.a) - s2 / 2, np.sqrt(s2), n)
        if self.dist == "uniform":       # a = low, b = high
            return rng.uniform(self.a, self.b, n)
        if self.dist == "normal":
            return rng.normal(self.a, self.b, n)
        raise ValueError(self.dist)

    def range_for_owsa(self) -> tuple[float, float]:
        """2.5th and 97.5th centiles, for the tornado diagram."""
        x = self.sample(np.random.default_rng(1), 200_000)
        return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def _beta_from_mean(mean: float, n_eff: float) -> tuple[float, float]:
    return mean * n_eff, (1 - mean) * n_eff


def _load(name: str) -> dict:
    p = DERIVED / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


_OH = _load("ohcao_2024_params.json")
_AMB = _load("ambsys_c1_params.json")


def _oh(key: str, default: float) -> float:
    return float(_OH.get(key, {}).get("value", default))


OHCAO_SRC = "OHCAO Epidemiological Report 2024, England overview (09.09.2025)"
AMB_SRC = "NHS England AmbSYS, EEAST (RYC), Nov 2025 - Oct 2026"
BASU = "Basu et al. 2027 (CAELUS, NHS Grampian)"
SKY = "Skyports operating figures as reported by Basu et al. 2027"
AIR8 = "AIR6 Systems AIR8 datasheet (Mar 2025)"

_pb = _beta_from_mean(0.5, 20)

PARAMS: list[Param] = [
    # --- Epidemiology -------------------------------------------------------
    # Base-case beneficiaries: bystander-witnessed arrests with an initial shockable rhythm
    # that were not already shocked by a public-access AED. Non-shockable and unwitnessed
    # arrests are given no drone benefit (conservative; an all-rhythm structure is a scenario).
    Param("incidence_per_100k", _oh("incidence_resus_attempted_per_100k", 53.6), "fixed",
          unit="/100k/yr", source=OHCAO_SRC + " p1 (resuscitation attempted). Base case uses age-specific rates "
          "(OHCAO case-age shares / Census 2021 band populations); this crude rate is a scenario",
          group="Epidemiology"),
    Param("frac_bystander_witnessed", 14721 / 29241, "fixed", unit="", flag="sourced",
          source=OHCAO_SRC + " p6 (Utstein flow: 14,721 of 29,241)", group="Epidemiology"),
    Param("frac_shockable_given_bw", 4344 / 14721, "fixed", unit="", flag="sourced",
          source=OHCAO_SRC + " p6 (VF/VT 4,344 of 14,721 bystander-witnessed)", group="Epidemiology"),
    Param("frac_pad_used_bw", _oh("pad_use_bystander_witnessed", 0.119), "fixed", unit="", flag="sourced",
          source=OHCAO_SRC + " p4 (public-access AED used, bystander-witnessed: 11.9%); these are excluded",
          group="Epidemiology"),
    Param("frac_ems_witnessed", _oh("witnessed_ems", 0.11), "fixed", unit="", source=OHCAO_SRC + " p4",
          group="Epidemiology"),
    Param("survival_30d", 1230 / 4236, "beta", 1230.0, 3006.0, unit="", flag="sourced",
          source=OHCAO_SRC + " p6: Utstein comparator (bystander-witnessed, shockable) 30-day survival 1,230/4,236 "
          "= 29.0%. Includes PAD-shocked cases, so slightly favours the drone", group="Epidemiology"),
    Param("ohca_calls_per_100k", 96057 / 564.9, "fixed", unit="/100k/yr", flag="derived",
          source=OHCAO_SRC + " p1: 96,057 OHCA calls attended / England population 56.49 m (Census 2021)",
          group="Epidemiology"),
    Param("sorties_per_ohca_call", 1.5, "uniform", 1.0, 2.0, unit="", flag="ASSUMED",
          source="Drone sorties per attended OHCA call, allowing for suspected arrests that are not confirmed "
                 "(in Sweden 211 suspected-arrest alerts covered 133 attended arrests, 68 treated and 65 not, i.e. about 1.6 "
                 "alerts per attended arrest; Schierbeck et al. 2023 Lancet Digit Health 5:e862)", group="Epidemiology"),
    # --- Ambulance ----------------------------------------------------------
    Param("amb_mean_min", float(_AMB.get("EEAST", {}).get("c1_mean_min", 8.646)), "fixed", unit="min",
          source=AMB_SRC + " (Category 1 mean)", group="Ambulance"),
    Param("amb_p90_min", float(_AMB.get("EEAST", {}).get("c1_p90_min_approx", 16.262)), "fixed", unit="min",
          flag="derived", source=AMB_SRC + " (incident-weighted monthly 90th centiles)", group="Ambulance"),
    Param("arp_clock_offset_min", 0.75, "uniform", 0.25, 1.25, unit="min", flag="ASSUMED",
          source="Ambulance Response Programme clock starts at the earliest of problem identified, dispatch, or 240 s "
                 "after call connect; the drone clock starts at call connect. Added to ambulance times",
          group="Ambulance"),
    Param("road_circuity", 1.33, "fixed", unit="road/straight-line", flag="derived",
          source="Median road to great-circle distance ratio over ten sample routes in the region (range 1.23-1.59)",
          group="Ambulance"),
    Param("amb_speed_kmh", 60.0, "fixed", unit="km/h", flag="ASSUMED",
          source="Blue-light average road speed; enters only through the spatial share below", group="Ambulance"),
    Param("amb_spatial_share", 0.3, "uniform", 0.0, 0.6, unit="", flag="ASSUMED",
          source="Scale on travel time from the nearest mapped ambulance base. Not identified by the regional "
                 "AmbSYS mean and 90th centile, which every value 0-0.8 reproduces exactly; the upper bound keeps "
                 "the non-spatial delay (call handling, dispatch, mobilisation) at or above ~4 min", group="Ambulance"),
    Param("ems_to_shock_min", 2.0, "gamma", 2.0, 0.5, unit="min", flag="ASSUMED",
          source="Crew arrival at kerb to first shock (patient access in homes plus pads and analysis, ~1-3 min); "
                 "Basu et al. 2027 use 1 min", group="Ambulance"),
    # --- Drone --------------------------------------------------------------
    Param("drone_dispatch_min", 2.3, "gamma", 2.3, 0.45, unit="min", flag="sourced",
          source="Call to take-off 2:18 (IQR 2:13-2:38), UK BVLOS simulation, Smith et al. 2025 Resusc Plus "
                 "25:101045; live Swedish service ~3.3 min (call to dispatch 1:59 plus dispatch to take-off 1:20, medians; "
                 "Schierbeck et al. 2023)",
          group="Drone"),
    Param("drone_cruise_kmh", 60.0, "fixed", unit="km/h", flag="sourced",
          source=AIR8 + "; cruise at which the energy model is calibrated (max 90). 80 km/h is a scenario",
          group="Drone"),
    Param("climb_descent_min", 0.8, "fixed", unit="min", flag="derived",
          source="120 m at 5 m/s up and down", group="Drone"),
    Param("hover_climb_wh", 25.0, "fixed", unit="Wh", flag="derived",
          source="Energy for climb to 120 m with payload and ~0.5 min hover for winch release (AIR8 power at cruise "
                 "~1.6 kW); added to every sortie", group="Drone"),
    Param("winch_min", 0.5, "uniform", 0.3, 0.7, unit="min", flag="ASSUMED",
          source="Hover and winch release of AED", group="Drone"),
    Param("bystander_retrieve_apply_min", 4.08, "gamma", 4.08, 0.6, unit="min", flag="sourced",
          source="Drone arrival to first shock 4:35 (IQR 3:39-4:46; lone bystander, UK BVLOS simulation; Smith et al. "
                 "2025 Resusc Plus 25:101045) less 0.5 min winch. Faster retrieval (first shock a mean 112 s after "
                 "notification of delivery, AED 11 m away; Finney et al. 2025 Br Paramed J 10:56) is examined "
                 "in the threshold analysis", group="Drone"),
    Param("p_aed_used", 1 / 3, "beta", 6.0, 12.0, unit="", flag="sourced",
          source="Drone AED attached in 6/18 true OHCAs where the drone arrived first (Schierbeck et al. 2023 Lancet "
                 "Digit Health 5:e862): Beta(6,12). With dispatcher referral 26/62 (42%), rising to 50% after "
                 "education (Schierbeck et al. 2026 Resusc Plus 28:101262): scenario", group="Drone"),
    Param("payload_kg", 3.2, "fixed", unit="kg", source="AED with winch packaging (upper end of 1.5-3.2 kg)",
          group="Drone"),
    Param("energy_reserve", 0.2, "fixed", unit="fraction", flag="ASSUMED",
          source="Battery reserve held back on every sortie", group="Drone"),
    Param("design_temp_c", 5.0, "fixed", unit="degC", flag="derived",
          source="Typical winter temperature for range screening; battery derating per Sadeghi Esfahlani et al. 2025", group="Drone"),
    # --- Weather (flyability thresholds) -----------------------------------
    Param("max_wind_ms", 60 / 3.6, "fixed", unit="m/s", source=AIR8 + " (max wind 60 km/h)", group="Weather"),
    Param("max_gust_ms", 20.0, "uniform", 15.0, 25.0, unit="m/s", flag="ASSUMED",
          source="Gust limit (not on datasheet)", group="Weather"),
    Param("max_precip_mmh", 2.0, "uniform", 0.5, 3.5, unit="mm/h", flag="ASSUMED",
          source="Precipitation limit (not on datasheet)", group="Weather"),
    Param("icing_temp_c", 2.0, "fixed", unit="degC", flag="ASSUMED",
          source="Sortie grounded for airframe icing risk when temperature <= this and precipitation > 0.1 mm/h",
          group="Weather"),
    # --- Survival and QALYs -------------------------------------------------
    Param("decay_per_min", 0.11, "lognormal", 0.11, 0.015, unit="/min",
          source=BASU + "; 95% range ~0.084-0.14 spans the 7-10%/min literature (Larsen 1993; De Maio 2003)",
          group="Outcomes"),
    Param("utility_favourable", 0.85, "beta", *_beta_from_mean(0.85, 100), flag="ASSUMED",
          source="Utility, good neurological outcome (CPC 1-2). Blended utility 0.72 is close to the 0.7 used by "
                 "Petrie et al. 2015; Achana et al. 2020 report 0.48-0.60 at discharge (lower-utility scenario)", group="Outcomes"),
    Param("utility_unfavourable", 0.20, "beta", *_beta_from_mean(0.20, 100), flag="ASSUMED",
          source="Utility, poor neurological outcome (CPC 3-4)", group="Outcomes"),
    Param("favourable_fraction", 0.80, "beta", *_beta_from_mean(0.80, 50), flag="sourced",
          source="Share of survivors with good neurological outcome (CPC 1-2): 26/33 (79%) in the "
                 "Petrie et al. 2015 BMJ Open 5:e005797 model", group="Outcomes"),
    Param("life_years", 11.9, "gamma", 11.9, 2.0, unit="years", flag="sourced",
          source="Mean survival 11.9 y (15-y restricted) after OHCA discharge, Andrew et al. 2017 Heart 103:1104 "
                 "(as used by Bauer 2021 and Basu 2027); Petrie et al. 2015 assume 6 y", group="Outcomes"),
    Param("discount_rate", 0.035, "fixed", source="NICE reference case", group="Outcomes"),
    # --- Costs (GBP per year unless stated) --------------------------------
    Param("airframe_gbp", 50_000.0, "gamma", 50_000.0, 10_000.0, unit="GBP", source=SKY, group="Costs"),
    Param("charger_gbp", 10_000.0, "gamma", 10_000.0, 2_500.0, unit="GBP", source=SKY, group="Costs"),
    Param("amortisation", 0.20, "fixed", unit="/yr", source=SKY + " (5-year life)", group="Costs"),
    Param("maintenance_gbp", 2_000.0, "gamma", 2_000.0, 500.0, unit="GBP/aircraft/yr", source=SKY, group="Costs"),
    Param("insurance_gbp", 2_500.0, "gamma", 2_500.0, 800.0, unit="GBP/aircraft/yr", flag="ASSUMED",
          source="Third-party and hull insurance for a BVLOS aircraft", group="Costs"),
    Param("site_gbp", 5_000.0, "gamma", 5_000.0, 1_500.0, unit="GBP/site/yr", source=SKY, group="Costs"),
    Param("aed_unit_gbp", 1_500.0, "gamma", 1_500.0, 300.0, unit="GBP/hub", flag="ASSUMED",
          source="AED carried per hub (amortised like the airframe)", group="Costs"),
    Param("pads_gbp", 60.0, "gamma", 60.0, 15.0, unit="GBP/use", flag="ASSUMED",
          source="Pads and consumables replaced after each use", group="Costs"),
    Param("operator_gbp", 40_000.0, "gamma", 40_000.0, 8_000.0, unit="GBP/FTE/yr", source=SKY + " (200k for 5)",
          group="Costs"),
    Param("oncost_multiplier", 1.28, "uniform", 1.20, 1.36, unit="", flag="ASSUMED",
          source="Employer National Insurance and pension on-costs on remote-pilot salaries", group="Costs"),
    Param("fte_per_seat", 5.0, "fixed", unit="FTE", flag="derived", source="One 24/7 remote-pilot seat", group="Costs"),
    Param("hubs_per_seat", 5.0, "fixed", unit="hubs", flag="ASSUMED",
          source="Hubs supervised per 24/7 remote-pilot seat: a regulatory choice, analysed as scenarios (1, 2, 10). "
                 "CAA CAP 3038 (2024): 1 remote pilot : 1 UAS by default, one-to-many 'in a future update'; CAP 3182 "
                 "(2025): routine BVLOS by 2027. Basu et al. 2027 staff 17 stations with one seat", group="Costs"),
    Param("aircraft_per_hub", 1.2, "fixed", unit="", flag="ASSUMED", source="Includes 20% maintenance spares",
          group="Costs"),
    Param("mission_gbp", 20.0, "gamma", 20.0, 6.0, unit="GBP/sortie", source=SKY, group="Costs"),
    Param("programme_fixed_gbp", 100_000.0, "gamma", 100_000.0, 40_000.0, unit="GBP/yr", flag="ASSUMED",
          source="Network-level costs: CAD/dispatch integration, dispatcher training, operational authorisation and "
                 "safety case, governance", group="Costs"),
    Param("joint_use_share", 1.0, "fixed", unit="", flag="ASSUMED",
          source="Share of hub, aircraft and pilot costs charged to the AED service; 0.5 in the shared-logistics "
                 "scenario", group="Costs"),
    Param("survivor_cost_gbp", 66_000.0, "gamma", 66_000.0, 20_000.0, unit="GBP/additional survivor",
          flag="derived", source="Hospital cost per survivor to discharge GBP 50,000 at 2011/12 tariffs (Petrie et al. "
          "2015 BMJ Open 5:e005797) inflated with the NHS Cost Inflation Index (x1.32; PSSRU Unit Costs of Health and Social Care 2025, "
          "Table 12.1.1, gives x1.30 for 2014/15-2024/25 alone). In-hospital only", group="Costs"),
]


P = {p.name: p for p in PARAMS}


def base() -> dict[str, float]:
    return {p.name: p.base for p in PARAMS}


def sample(n: int, seed: int = 2029) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {p.name: p.sample(rng, n) for p in PARAMS}


def qalys_per_survivor(v: dict) -> float | np.ndarray:
    u = v["favourable_fraction"] * v["utility_favourable"] + (1 - v["favourable_fraction"]) * v["utility_unfavourable"]
    r, L = v["discount_rate"], v["life_years"]
    af = (1 - (1 + r) ** -L) / r
    return u * af


def table_rows() -> list[dict]:
    rows = []
    for p in PARAMS:
        lo, hi = p.range_for_owsa() if p.dist != "fixed" else (p.base, p.base)
        rows.append({"group": p.group, "name": p.name, "base": p.base, "unit": p.unit, "dist": p.dist,
                     "lo95": lo, "hi95": hi, "flag": p.flag, "source": p.source})
    return rows
