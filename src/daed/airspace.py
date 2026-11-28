"""UK UAS flight-restriction zones (NATS AIP digital dataset, AIRAC-pinned) and leg screening.

Source: NATS UK AIP digital datasets, UAS Flight Restrictions KMZ
("Access restrictions: Unrestricted. Usage restrictions: Unrestricted.").

Zones are classed as PROHIBITED (EGP prohibited areas, and anything not otherwise
recognised), CONDITIONAL (flight restriction zones that may be entered with permission)
or TIME_VARYING (activatable danger areas). Geometry is kept as raw coordinate rings;
legs are treated as straight lines in lon/lat, which is accurate at these distances.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Sequence

LonLat = tuple[float, float]

__all__ = ["RestrictionClass", "VerticalDatum", "VerticalLimit", "RestrictionZone",
           "load_uas_restrictions", "in_bbox", "crosses_zone"]

KML_NS = {"k": "http://www.opengis.net/kml/2.2"}
FT_TO_M = 0.3048
_PERMISSION_RE = re.compile(r"unless permission has been granted", re.I)
_AMC_RE = re.compile(r"AMC\s*-\s*Manageable", re.I)
_NOTAM_RE = re.compile(r"NOTAM", re.I)
_UPPER_RE = re.compile(r"Upper limit:\s*([^<]+?)\s*<", re.I)
_LOWER_RE = re.compile(r"Lower limit:\s*([^<]+?)\s*<", re.I)


class RestrictionClass(Enum):
    PROHIBITED = "prohibited"
    CONDITIONAL = "conditional"
    TIME_VARYING = "time_varying"


class VerticalDatum(Enum):
    SURFACE = "SFC"
    AGL = "AGL"
    AMSL = "ALT"
    FLIGHT_LEVEL = "FL"
    UNLIMITED = "UNL"


@dataclass(frozen=True)
class VerticalLimit:
    datum: VerticalDatum
    value_ft: float | None = None


def parse_vertical_limit(text: str | None) -> VerticalLimit | None:
    if not text:
        return None
    t = text.strip().upper()
    if t.startswith("SFC"):
        return VerticalLimit(VerticalDatum.SURFACE, 0.0)
    if t.startswith("UNL"):
        return VerticalLimit(VerticalDatum.UNLIMITED, None)
    m = re.match(r"FL\s*(\d+)", t)
    if m:
        return VerticalLimit(VerticalDatum.FLIGHT_LEVEL, float(m.group(1)) * 100.0)
    m = re.match(r"([\d.]+)\s*FT\s*(AGL|ALT|AMSL)", t)
    if m:
        return VerticalLimit(VerticalDatum.AGL if m.group(2) == "AGL" else VerticalDatum.AMSL, float(m.group(1)))
    return None


def classify(designator: str, description: str) -> RestrictionClass:
    if designator.upper().startswith("EGP"):
        return RestrictionClass.PROHIBITED
    if _PERMISSION_RE.search(description):
        return RestrictionClass.CONDITIONAL
    if _AMC_RE.search(description) or _NOTAM_RE.search(description):
        return RestrictionClass.TIME_VARYING
    return RestrictionClass.PROHIBITED


@dataclass(frozen=True)
class RestrictionZone:
    designator: str
    name: str
    restriction: RestrictionClass
    lower: VerticalLimit | None
    upper: VerticalLimit | None
    rings: tuple[tuple[LonLat, ...], ...]
    airac_cycle: str
    description: str = field(default="", repr=False)

    def bbox(self) -> tuple[float, float, float, float]:
        pts = [p for r in self.rings for p in r]
        return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))

    def intersects_bbox(self, bbox: tuple[float, float, float, float]) -> bool:
        a, b, c, d = self.bbox()
        e, f, g, h = bbox
        return not (c < e or a > g or d < f or b > h)

    def contains_point(self, point: LonLat) -> bool:
        """Ray casting over each ring (rings treated as a flat set: holes count as inside)."""
        if not self.intersects_bbox((point[0], point[1], point[0], point[1])):
            return False
        x, y = point
        for ring in self.rings:
            inside = False
            n = len(ring)
            for i in range(n):
                x1, y1 = ring[i]
                x2, y2 = ring[(i + 1) % n]
                if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                    inside = not inside
            if inside:
                return True
        return False


def _coords(text: str | None) -> tuple[LonLat, ...]:
    out: list[LonLat] = []
    for tok in (text or "").split():
        parts = tok.split(",")
        if len(parts) >= 2:
            try:
                out.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return tuple(out)


def _airac_from_path(path: Path) -> str:
    m = re.search(r"(\d{4})(\d{2})(\d{2})", path.name)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else "unknown"


def load_uas_restrictions(kmz_path: str | Path) -> list[RestrictionZone]:
    path = Path(kmz_path)
    with zipfile.ZipFile(path) as z:
        inner = next(n for n in z.namelist() if n.lower().endswith(".kml"))
        root = ET.fromstring(z.read(inner))
    zones: list[RestrictionZone] = []
    for pm in root.findall(".//k:Placemark", KML_NS):
        raw_name = (pm.findtext("k:name", default="", namespaces=KML_NS) or "").strip()
        flat = re.sub(r"\s+", " ", pm.findtext("k:description", default="", namespaces=KML_NS) or "")
        parts = raw_name.split(None, 1)
        designator = parts[0] if parts else raw_name
        rings = tuple(c for poly in pm.findall(".//k:Polygon", KML_NS)
                      for ring in poly.findall(".//k:LinearRing", KML_NS)
                      if (c := _coords(ring.findtext("k:coordinates", namespaces=KML_NS))))
        if not rings:
            continue
        um, lm = _UPPER_RE.search(flat), _LOWER_RE.search(flat)
        zones.append(RestrictionZone(designator=designator, name=parts[1] if len(parts) > 1 else "",
                                     restriction=classify(designator, flat),
                                     lower=parse_vertical_limit(lm.group(1) if lm else None),
                                     upper=parse_vertical_limit(um.group(1) if um else None),
                                     rings=rings, airac_cycle=_airac_from_path(path), description=flat))
    return zones


def in_bbox(zones: Sequence[RestrictionZone], bbox: tuple[float, float, float, float]) -> list[RestrictionZone]:
    return [z for z in zones if z.intersects_bbox(bbox)]


def _orient(a: LonLat, b: LonLat, c: LonLat) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: LonLat, b: LonLat, c: LonLat) -> bool:
    return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])


def segments_intersect(p1: LonLat, p2: LonLat, q1: LonLat, q2: LonLat) -> bool:
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    return ((d1 == 0 and _on_segment(q1, q2, p1)) or (d2 == 0 and _on_segment(q1, q2, p2)) or
            (d3 == 0 and _on_segment(p1, p2, q1)) or (d4 == 0 and _on_segment(p1, p2, q2)))


def crosses_zone(p1: LonLat, p2: LonLat, zone: RestrictionZone) -> bool:
    """True if the straight leg p1->p2 starts or ends inside the zone or cuts any ring edge."""
    lo_lon, hi_lon = sorted((p1[0], p2[0]))
    lo_lat, hi_lat = sorted((p1[1], p2[1]))
    if not zone.intersects_bbox((lo_lon, lo_lat, hi_lon, hi_lat)):
        return False
    if zone.contains_point(p1) or zone.contains_point(p2):
        return True
    for ring in zone.rings:
        n = len(ring)
        for i in range(n):
            if segments_intersect(p1, p2, ring[i], ring[(i + 1) % n]):
                return True
    return False
