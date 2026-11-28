"""Fetch the open East of England datasets for the DAED paper.

Stdlib only (urllib), cached: a file that already exists is not fetched again.
Every download is logged with URL, time and size in data/eoe/PROVENANCE.md.

    python scripts/fetch_eoe.py [stage ...]

Stages: region, centroids, lookup, population, imd, weather, osm, ohcao
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "eoe"
RAW = DATA / "raw"
RAW.mkdir(parents=True, exist_ok=True)
PROV = DATA / "PROVENANCE.md"
UA = {"User-Agent": "daed-research-fetch/0.1 (academic research)"}

# Study bounding box: East of England region plus a margin (lon_min, lat_min, lon_max, lat_max)
BBOX = (-0.80, 51.40, 1.85, 53.00)
EOE_CODE = "E12000006"


def log(name: str, url: str, path: Path) -> None:
    new = not PROV.exists()
    with PROV.open("a", encoding="utf-8") as f:
        if new:
            f.write("# Provenance of East of England data\n\n| File | Source URL | Retrieved (UTC) | Bytes |\n|---|---|---|---|\n")
        f.write(f"| {name} | {url} | {dt.datetime.utcnow():%Y-%m-%d %H:%M} | {path.stat().st_size:,} |\n")


def get(url: str, data: bytes | None = None, timeout: int = 180, tries: int = 3) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k+1}: {e}")
            time.sleep(5 * (k + 1))
    raise RuntimeError("unreachable")


def save(name: str, url: str, content: bytes) -> Path:
    p = RAW / name
    p.write_bytes(content)
    log(name, url, p)
    print(f"  saved {name} ({len(content):,} bytes)")
    return p


def arcgis_all(layer: str, params: dict) -> list[dict]:
    """Page through an ArcGIS FeatureServer query, returning GeoJSON features."""
    feats, off = [], 0
    while True:
        q = dict(params, f="geojson", resultOffset=off, resultRecordCount=1000)
        url = layer + "/query?" + urllib.parse.urlencode(q)
        js = json.loads(get(url))
        batch = js.get("features", [])
        feats += batch
        if len(batch) < 1000:
            return feats
        off += 1000


# --- stages -------------------------------------------------------------------

def region() -> None:
    name = "region_eoe_RGN_DEC_2023_BGC.geojson"
    if (RAW / name).exists():
        return
    layer = ("https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
             "Regions_December_2023_Boundaries_EN_BGC/FeatureServer/0")
    feats = arcgis_all(layer, {"where": f"RGN23CD='{EOE_CODE}'", "outFields": "*", "outSR": 4326})
    save(name, layer, json.dumps({"type": "FeatureCollection", "features": feats}).encode())


def centroids() -> None:
    name = "lsoa21_pwc_bbox.geojson"
    if (RAW / name).exists():
        return
    layer = ("https://services-eu1.arcgis.com/6BsumkdKnml1ntNV/arcgis/rest/services/"
             "2021_LSOA_Population_Weighted_Centroid/FeatureServer/0")
    env = ",".join(map(str, BBOX))
    feats = arcgis_all(layer, {"where": "1=1", "outFields": "CODE", "outSR": 4326,
                               "geometry": env, "geometryType": "esriGeometryEnvelope",
                               "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"})
    save(name, layer, json.dumps({"type": "FeatureCollection", "features": feats}).encode())


def lookup() -> None:
    name = "lsoa21_wd24_lad24_lookup.json"
    if (RAW / name).exists():
        return
    layer = ("https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
             "LSOA21_WD24_LAD24_EW_LU/FeatureServer/0")
    rows, off = [], 0
    while True:
        q = {"where": "LSOA21CD LIKE 'E%'", "outFields": "LSOA21CD,LSOA21NM,LAD24CD,LAD24NM",
             "f": "json", "resultOffset": off, "resultRecordCount": 1000, "returnGeometry": "false"}
        js = json.loads(get(layer + "/query?" + urllib.parse.urlencode(q)))
        batch = [f["attributes"] for f in js.get("features", [])]
        rows += batch
        if len(batch) < 1000:
            break
        off += 1000
    save(name, layer, json.dumps(rows).encode())


def population() -> None:
    """Census 2021 TS001 usual residents by LSOA 2021 (Nomis NM_2021_1)."""
    name = "census2021_ts001_lsoa21.csv"
    if (RAW / name).exists():
        return
    base = "https://www.nomisweb.co.uk/api/v01/dataset/NM_2021_1.data.csv"
    out, off = b"", 0
    while True:
        q = {"geography": "TYPE151", "measures": "20100", "c2021_restype_3": "0",
             "select": "geography_code,obs_value", "recordoffset": off, "recordlimit": 25000}
        url = base + "?" + urllib.parse.urlencode(q)
        chunk = get(url)
        lines = chunk.splitlines(keepends=True)
        if off:
            lines = lines[1:]
        if not lines:
            break
        out += b"".join(lines)
        if len(lines) < 25000 - 1:
            break
        off += 25000
    save(name, base + "?geography=TYPE151&measures=20100&c2021_restype_3=0", out)


def ages() -> None:
    """Census 2021 TS007A (Nomis NM_2020_1): usual residents by LSOA in three bands
    (<15, 15-64, 65+), the bands OHCAO reports case ages in."""
    name = "census2021_ts007a_lsoa21_3bands.csv"
    if (RAW / name).exists():
        return
    base = "https://www.nomisweb.co.uk/api/v01/dataset/NM_2020_1.data.csv"
    band = {**{c: "u15" for c in (1, 2, 3)}, **{c: "a15_64" for c in range(4, 14)},
            **{c: "a65p" for c in range(14, 19)}}
    acc: dict[str, dict[str, int]] = {}
    off = 0
    while True:
        q = {"geography": "TYPE151", "c2021_age_19": "1...18", "measures": "20100",
             "select": "geography_code,c2021_age_19,obs_value", "recordoffset": off, "recordlimit": 25000}
        lines = get(base + "?" + urllib.parse.urlencode(q)).decode("utf-8").splitlines()[1:]
        for ln in lines:
            g, a, v = [x.strip('"') for x in ln.split(",")]
            d = acc.setdefault(g, {"u15": 0, "a15_64": 0, "a65p": 0})
            d[band[int(a)]] += int(float(v))
        if len(lines) < 25000:
            break
        off += 25000
        print(f"  ages {off:,}")
    out = "lsoa21cd,u15,a15_64,a65p\n" + "".join(f"{g},{d['u15']},{d['a15_64']},{d['a65p']}\n" for g, d in acc.items())
    save(name, base + "?geography=TYPE151&c2021_age_19=1...18", out.encode())


def imd() -> None:
    """English Indices of Deprivation 2025 (LSOA 2021). Finds the file via the GOV.UK content API."""
    if list(RAW.glob("imd*")):
        return
    api = "https://www.gov.uk/api/content/government/statistics/english-indices-of-deprivation-2025"
    js = json.loads(get(api))
    links = re.findall(r'https://assets\.publishing\.service\.gov\.uk/[^"\s]+?\.(?:csv|xlsx)',
                       json.dumps(js))
    links = list(dict.fromkeys(links))
    (RAW / "imd2025_file_list.txt").write_text("\n".join(links), encoding="utf-8")
    pick = [u for u in links if re.search(r"File_1|File_7|scores_ranks|All_IoD|domains", u, re.I)]
    for u in (pick or links)[:3]:
        save("imd2025_" + Path(urllib.parse.urlparse(u).path).name, u, get(u))


def weather() -> None:
    """Hourly ERA5-based reanalysis (Open-Meteo archive), 2020-2024, on a coarse grid."""
    # One file per grid point, so a rate-limit stop resumes where it left off.
    # Open-Meteo weights each request by variables x days; 5 years x 5
    # variables is heavy, so requests are paced at about one a minute.
    wdir = RAW / "openmeteo_era5"
    wdir.mkdir(exist_ok=True)
    lats = [51.6, 51.9, 52.2, 52.5, 52.8]
    lons = [-0.4, 0.1, 0.6, 1.1, 1.6]
    for la in lats:
        for lo in lons:
            name = f"era5_{la:.1f}_{lo:.1f}_2020_2024.json"
            if (wdir / name).exists():
                continue
            q = {"latitude": la, "longitude": lo, "start_date": "2020-01-01", "end_date": "2024-12-31",
                 "hourly": "wind_speed_100m,wind_direction_100m,wind_gusts_10m,precipitation,temperature_2m",
                 "wind_speed_unit": "ms", "timezone": "GMT", "models": "era5"}
            url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q)
            for attempt in range(6):
                try:
                    content = get(url, timeout=300, tries=1)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  {la},{lo}: {e}; waiting 10 min")
                    time.sleep(600)
            else:
                print(f"  giving up on {la},{lo}")
                continue
            p = wdir / name
            p.write_bytes(content)
            log("openmeteo_era5/" + name, url, p)
            print(f"  weather {la},{lo} saved")
            time.sleep(70)


def osm() -> None:
    """Ambulance stations and emergency departments from OpenStreetMap (Overpass)."""
    name = "osm_ambulance_ed_eoe.json"
    if (RAW / name).exists():
        return
    s, w, n, e = BBOX[1], BBOX[0], BBOX[3], BBOX[2]
    ql = f"""[out:json][timeout:180];
(
  nwr["emergency"="ambulance_station"]({s},{w},{n},{e});
  nwr["amenity"="ambulance_station"]({s},{w},{n},{e});
  nwr["amenity"="hospital"]["emergency"="yes"]({s},{w},{n},{e});
  nwr["emergency"="defibrillator"]({s},{w},{n},{e});
);
out center tags;"""
    url = "https://overpass-api.de/api/interpreter"
    save(name, url + " (ambulance stations, EDs, public AEDs)",
         get(url, data=urllib.parse.urlencode({"data": ql}).encode(), timeout=300))


def osm_sites() -> None:
    """Wider public-estate candidate hub sites: fire stations and all hospitals."""
    name = "osm_fire_hospital_eoe.json"
    if (RAW / name).exists():
        return
    s, w, n, e = BBOX[1], BBOX[0], BBOX[3], BBOX[2]
    ql = f"""[out:json][timeout:180];
(
  nwr["amenity"="fire_station"]({s},{w},{n},{e});
  nwr["amenity"="hospital"]({s},{w},{n},{e});
  nwr["healthcare"="hospital"]({s},{w},{n},{e});
);
out center tags;"""
    url = "https://overpass-api.de/api/interpreter"
    save(name, url + " (fire stations, hospitals)",
         get(url, data=urllib.parse.urlencode({"data": ql}).encode(), timeout=300))


def ohcao() -> None:
    """OHCAO (Warwick) epidemiology reports: find and fetch PDFs."""
    page = "https://warwick.ac.uk/fac/sci/med/research/ctu/trials/ohcao/publications/epidemiologyreports/"
    html = get(page).decode("utf-8", "ignore")
    links = re.findall(r'href="([^"]+?\.pdf)"', html, re.I)
    links = [urllib.parse.urljoin(page, u) for u in dict.fromkeys(links)]
    (RAW / "ohcao_report_links.txt").write_text("\n".join(links), encoding="utf-8")
    for u in links[:4]:
        nm = "ohcao_" + Path(urllib.parse.urlparse(u).path).name
        if not (RAW / nm).exists():
            save(nm, u, get(u))


STAGES = {f.__name__: f for f in (region, centroids, lookup, population, ages, imd, weather, osm, osm_sites, ohcao)}

if __name__ == "__main__":
    todo = sys.argv[1:] or list(STAGES)
    for s in todo:
        print(f"[{s}]")
        try:
            STAGES[s]()
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED: {e}")
