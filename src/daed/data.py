"""Load the East of England inputs built by scripts/fetch_eoe.py and build_eoe_demand.py."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "eoe"
RAW, DERIVED = DATA / "raw", DATA / "derived"
NATS = ROOT / "data" / "nats" / "2026-10-01"
BBOX = (-0.80, 51.40, 1.85, 53.00)


@dataclass
class Demand:
    code: np.ndarray
    lonlat: np.ndarray        # (n, 2)
    pop: np.ndarray
    lad: np.ndarray
    imd_decile: np.ndarray
    ohca_agestd: np.ndarray   # resuscitation-attempted OHCA per year, age-specific rates

    def __len__(self) -> int:
        return len(self.code)


def demand() -> Demand:
    rows = list(csv.DictReader(open(DERIVED / "eoe_lsoa_demand.csv", encoding="utf-8")))
    return Demand(
        code=np.array([r["lsoa21cd"] for r in rows]),
        lonlat=np.array([[float(r["lon"]), float(r["lat"])] for r in rows]),
        pop=np.array([int(r["pop2021"]) for r in rows], float),
        lad=np.array([r["lad24nm"] for r in rows]),
        imd_decile=np.array([int(r["imd25_decile"]) for r in rows]),
        ohca_agestd=np.array([float(r["ohca_resus_per_year_agestd"]) for r in rows]),
    )


def region_paths() -> list[MplPath]:
    gj = json.loads((RAW / "region_eoe_RGN_DEC_2023_BGC.geojson").read_text())
    g = gj["features"][0]["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    return [MplPath(np.asarray(p[0])) for p in polys]


def in_region(lonlat: np.ndarray, buffer_deg: float = 0.0) -> np.ndarray:
    m = np.zeros(len(lonlat), bool)
    for p in region_paths():
        m |= p.contains_points(lonlat, radius=buffer_deg)
    return m


@dataclass
class Sites:
    name: np.ndarray
    kind: np.ndarray          # "ambulance_station" | "emergency_department"
    lonlat: np.ndarray


def _kind(t: dict) -> str | None:
    if t.get("emergency") == "defibrillator":
        return None
    if t.get("emergency") == "ambulance_station" or t.get("amenity") == "ambulance_station":
        return "ambulance_station"
    if t.get("amenity") == "fire_station":
        return "fire_station"
    if t.get("amenity") == "hospital" or t.get("healthcare") == "hospital":
        return "emergency_department" if t.get("emergency") == "yes" else "hospital"
    return None


def candidate_sites(buffer_deg: float = 0.02, kinds: tuple[str, ...] | None = None) -> Sites:
    """Candidate hubs on the public-service estate: ambulance stations, fire stations and
    hospitals (OpenStreetMap) inside the region. These have secure access, power and an
    operator on site, which is what makes a drone dock deployable; an abstract grid cell
    is not. ``kinds`` restricts the set (e.g. ambulance stations only)."""
    names, kk, ll = [], [], []
    seen: set = set()
    for f in ("osm_ambulance_ed_eoe.json", "osm_fire_hospital_eoe.json"):
        p = RAW / f
        if not p.exists():
            continue
        for e in json.loads(p.read_text(encoding="utf-8"))["elements"]:
            t = e.get("tags", {})
            kind = _kind(t)
            if kind is None or (kinds and kind not in kinds):
                continue
            if "lat" in e:
                lon, lat = e["lon"], e["lat"]
            elif "center" in e:
                lon, lat = e["center"]["lon"], e["center"]["lat"]
            else:
                continue
            key = (round(lon, 3), round(lat, 3))        # de-duplicate node/way twins
            if key in seen:
                continue
            seen.add(key)
            names.append(t.get("name", kind))
            kk.append(kind)
            ll.append((lon, lat))
    ll = np.array(ll)
    m = in_region(ll, buffer_deg)
    return Sites(np.array(names)[m], np.array(kk)[m], ll[m])


def public_aeds() -> np.ndarray:
    js = json.loads((RAW / "osm_ambulance_ed_eoe.json").read_text(encoding="utf-8"))
    pts = [(e["lon"], e["lat"]) for e in js["elements"]
           if e.get("tags", {}).get("emergency") == "defibrillator" and "lat" in e]
    return np.array(pts)


@dataclass
class Weather:
    lonlat: np.ndarray        # (k, 2) grid points
    wind: np.ndarray          # (k, T) m/s at 100 m
    wdir: np.ndarray          # (k, T) degrees, meteorological (from)
    gust: np.ndarray          # (k, T) m/s at 10 m
    precip: np.ndarray        # (k, T) mm/h
    temp: np.ndarray          # (k, T) degC


def weather() -> Weather:
    files = sorted((RAW / "openmeteo_era5").glob("era5_*.json"))
    if not files:
        raise FileNotFoundError("No ERA5 files yet; run scripts/fetch_eoe.py weather")
    pts, cols = [], {k: [] for k in ("wind_speed_100m", "wind_direction_100m", "wind_gusts_10m",
                                       "precipitation", "temperature_2m")}
    T = None
    for f in files:
        js = json.loads(f.read_text())
        h = js["hourly"]
        n = len(h["time"])
        T = n if T is None else min(T, n)
        pts.append((js["longitude"], js["latitude"]))
        for k in cols:
            cols[k].append(np.array([np.nan if v is None else v for v in h[k]], float))
    arr = {k: np.vstack([c[:T] for c in v]) for k, v in cols.items()}
    return Weather(np.array(pts), arr["wind_speed_100m"], arr["wind_direction_100m"],
                   arr["wind_gusts_10m"], arr["precipitation"], arr["temperature_2m"])


def airspace_zones(cruise_ceiling_ft: float = 500.0):
    """CAA UAS flight-restriction zones (AIRAC 2026-10-01) in the study box whose lower
    limit is at or below the drone's operating ceiling. Zones starting higher (e.g. the
    FL500 RPAS corridor EGD219, or the FL105 layer of EGD220B) do not constrain a
    sortie at 120 m and are dropped."""
    from .airspace import in_bbox, load_uas_restrictions
    z = in_bbox(load_uas_restrictions(NATS / "EG_UAS_FR_DS_AREA1_FULL_20261001.kmz"), BBOX)
    keep = []
    for x in z:
        lo = x.lower
        if lo is None or lo.datum.name == "SURFACE" or lo.value_ft <= cruise_ceiling_ft:
            keep.append(x)
    return keep
