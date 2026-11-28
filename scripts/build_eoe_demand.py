"""Build the East of England demand table and the sourced parameter file.

Inputs: data/eoe/raw (fetched by scripts/fetch_eoe.py). Needs openpyxl and
matplotlib (the system Python has both).

Outputs (data/eoe/derived/):
  eoe_lsoa_demand.csv    one row per 2021 LSOA inside the East of England:
                         centroid, population, LAD, IMD 2025 rank and decile,
                         expected resuscitation-attempted OHCA per year
  ohcao_2024_params.json England OHCAO 2024 figures used by the model, each
                         with its source page
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import openpyxl
from matplotlib.path import Path as MplPath

DATA = Path(__file__).resolve().parents[1] / "data" / "eoe"
RAW, OUT = DATA / "raw", DATA / "derived"
OUT.mkdir(exist_ok=True)

OHCAO_PDF = "ohcao_ohcao_epidemiological_report_2024_england_overview_v1.0_09.09.2025.pdf"
OHCAO = {
    "_source": f"OHCAO Epidemiological Report 2024, England overview v1.0 (09.09.2025); raw/{OHCAO_PDF}. "
               "England-wide; NWAS did not submit 2024 data. EEAST-specific values should replace these if obtained.",
    "incidence_resus_attempted_per_100k": {"value": 53.6, "page": 1, "note": "age/gender adjusted; = 29,241 resuscitation-attempted / population"},
    "calls_attended": {"value": 96057, "page": 1},
    "resuscitation_attempted": {"value": 29241, "page": 1},
    "location_residence": {"value": 0.776, "page": 2},
    "location_public": {"value": 0.084, "page": 2},
    "ems_response_median_min": {"value": 7.2, "page": 2},
    "ems_response_p90_min": {"value": 16.7, "page": 2},
    "ems_reached_within_7min": {"value": 0.487, "page": 2},
    "witnessed_bystander": {"value": 0.505, "page": 4},
    "witnessed_ems": {"value": 0.110, "page": 4},
    "unwitnessed": {"value": 0.385, "page": 4},
    "bystander_cpr_non_ems_witnessed": {"value": 0.726, "page": 4},
    "pad_use_all": {"value": 0.090, "page": 4},
    "pad_use_bystander_witnessed": {"value": 0.119, "page": 4},
    "initial_rhythm_vf_vt": {"value": 0.217, "page": 3},
    "survival_30d_all": {"value": 0.095, "page": 5},
    "survival_30d_utstein": {"value": 0.290, "page": 5, "note": "bystander-witnessed, shockable"},
    "utstein_n": {"value": 4344, "page": 6},
    "utstein_survived_30d": {"value": 1230, "page": 6},
}


def region_paths() -> list[MplPath]:
    gj = json.loads((RAW / "region_eoe_RGN_DEC_2023_BGC.geojson").read_text())
    geom = gj["features"][0]["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    # outer rings only; holes in a regional boundary are negligible here
    return [MplPath(np.asarray(p[0])) for p in polys]


def main() -> None:
    cents = json.loads((RAW / "lsoa21_pwc_bbox.geojson").read_text())["features"]
    code = np.array([f["properties"]["CODE"] for f in cents])
    xy = np.array([f["geometry"]["coordinates"] for f in cents], float)
    inside = np.zeros(len(xy), bool)
    for p in region_paths():
        inside |= p.contains_points(xy)

    pop = {r["GEOGRAPHY_CODE"]: int(r["OBS_VALUE"])
           for r in csv.DictReader(open(RAW / "census2021_ts001_lsoa21.csv", encoding="utf-8"))}
    lu = {r["LSOA21CD"]: r for r in json.loads((RAW / "lsoa21_wd24_lad24_lookup.json").read_text())}

    wb = openpyxl.load_workbook(RAW / "imd2025_File_1_IoD2025_Index_of_Multiple_Deprivation.xlsx", read_only=True)
    imd = {r[0]: (r[4], r[5]) for r in wb["IMD25"].iter_rows(min_row=2, values_only=True) if r[0]}

    # The generalised (BGC) boundary clips the coast, dropping a few coastal
    # centroids. Membership is therefore by district: every LSOA whose LAD has
    # any centroid inside the region polygon (45 LADs = East of England).
    eoe_lads = {lu[c]["LAD24CD"] for c, ins in zip(code, inside) if ins and c in lu}
    n_poly = int(inside.sum())
    inside = np.array([c in lu and lu[c]["LAD24CD"] in eoe_lads for c in code])
    print(f"Point-in-polygon: {n_poly}; by LAD membership: {int(inside.sum())}")

    inc = OHCAO["incidence_resus_attempted_per_100k"]["value"] / 1e5
    # Age-specific rates: OHCAO 2024 case-age shares (p1: <15 1.7%, 15-64 40.3%, 65+ 58.0%
    # of 29,241 treated) divided by England's Census 2021 population in each band.
    ages = {r["lsoa21cd"]: r for r in csv.DictReader(open(RAW / "census2021_ts007a_lsoa21_3bands.csv",
                                                           encoding="utf-8"))}
    eng = {b: sum(int(r[b]) for c, r in ages.items() if c.startswith("E")) for b in ("u15", "a15_64", "a65p")}
    shares = {"u15": 0.017, "a15_64": 0.403, "a65p": 0.580}
    n_treated = OHCAO["resuscitation_attempted"]["value"]
    rate = {b: shares[b] * n_treated / eng[b] for b in shares}
    OHCAO["age_specific_rate_per_100k"] = {"value": {b: round(1e5 * r, 2) for b, r in rate.items()}, "page": 1,
                                           "note": "OHCAO case-age shares / England Census 2021 band populations"}
    print("age-specific rates per 100k:", {b: round(1e5 * r, 1) for b, r in rate.items()})
    rows, missing = [], 0
    for c, (lon, lat), ins in zip(code, xy, inside):
        if not ins:
            continue
        if c not in pop or c not in imd:
            missing += 1
        p = pop.get(c, 0)
        rank, dec = imd.get(c, (None, None))
        rows.append({"lsoa21cd": c, "lon": round(lon, 6), "lat": round(lat, 6), "pop2021": p,
                     "lad24cd": lu.get(c, {}).get("LAD24CD"), "lad24nm": lu.get(c, {}).get("LAD24NM"),
                     "imd25_rank": rank, "imd25_decile": dec,
                     "ohca_resus_per_year": round(p * inc, 4),
                     "ohca_resus_per_year_agestd": round(sum(int(ages[c][b]) * rate[b] for b in rate), 4)
                     if c in ages else round(p * inc, 4)})

    with open(OUT / "eoe_lsoa_demand.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "ohcao_2024_params.json").write_text(json.dumps(OHCAO, indent=2), encoding="utf-8")

    tot = sum(r["pop2021"] for r in rows)
    print(f"LSOAs in East of England: {len(rows)} (missing pop/IMD: {missing})")
    print(f"Population: {tot:,}; expected resuscitation-attempted OHCA/yr: {tot*inc:,.0f} (crude), "
          f"{sum(r['ohca_resus_per_year_agestd'] for r in rows):,.0f} (age-specific)")
    print("LADs:", len({r['lad24cd'] for r in rows}))
    dec = np.bincount([r["imd25_decile"] for r in rows if r["imd25_decile"]], minlength=11)[1:]
    print("IMD decile counts (1=most deprived):", dec.tolist())


if __name__ == "__main__":
    main()
