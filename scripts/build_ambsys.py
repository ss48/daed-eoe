"""EEAST and England Category 1 response times from the NHS England AmbSYS time series.

Input:  data/eoe/AmbSYS-Time-Series-to-20261031-qli54.xlsx (downloaded by the PI from
        england.nhs.uk, Ambulance Quality Indicators), sheet 'Raw'.
Output: data/eoe/derived/ambsys_c1_params.json, plus monthly rows for the last 12 months.

Columns in 'Raw': row 5 holds indicator codes. A8 = C1 incident count, A24 = C1 total
time, A25 = C1 mean (s), A26 = C1 90th centile (s). Column F holds the trust/area code
(RYC = East of England Ambulance Service).

The 12-month mean is exact (total time / count). The 12-month 90th centile is NOT
recoverable from monthly centiles; the incident-weighted average of the monthly 90th
centiles is reported as an approximation, alongside the monthly range.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import openpyxl

DATA = Path(__file__).resolve().parents[1] / "data" / "eoe"
SRC = DATA / "AmbSYS-Time-Series-to-20261031-qli54.xlsx"


def main() -> None:
    warnings.filterwarnings("ignore")
    rows = list(openpyxl.load_workbook(SRC, read_only=True, data_only=True)["Raw"].iter_rows(values_only=True))
    codes = rows[4]
    c = {k: codes.index(k) for k in ("A8", "A24", "A25", "A26")}
    out = {"_source": f"{SRC.name}, sheet Raw; NHS England AmbSYS. Category 1 (life-threatening).",
           "_note": "mean exact over 12 months; p90 is an incident-weighted average of monthly 90th centiles (approximation)."}
    for code, label in (("RYC", "EEAST"), ("ENG", "England")):
        sel = [r for r in rows[5:] if r and r[5] == code and isinstance(r[c["A8"]], (int, float))][-12:]
        n = sum(r[c["A8"]] for r in sel)
        out[label] = {
            "period": f"{sel[0][2]} {sel[0][1]} to {sel[-1][2]} {sel[-1][1]}",
            "c1_incidents_12m": n,
            "c1_mean_min": round(sum(r[c["A25"]] * r[c["A8"]] for r in sel) / n / 60, 3),
            "c1_p90_min_approx": round(sum(r[c["A26"]] * r[c["A8"]] for r in sel) / n / 60, 3),
            "c1_mean_min_monthly_range": [round(min(r[c["A25"]] for r in sel) / 60, 2),
                                          round(max(r[c["A25"]] for r in sel) / 60, 2)],
            "monthly": [{"year": r[1], "month": r[2], "n": r[c["A8"]],
                         "mean_s": r[c["A25"]], "p90_s": r[c["A26"]]} for r in sel],
        }
    (DATA / "derived" / "ambsys_c1_params.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k in ("EEAST", "England"):
        v = out[k]
        print(f"{k}: {v['period']}; C1 n={v['c1_incidents_12m']:,}; mean {v['c1_mean_min']} min; "
              f"p90 ~{v['c1_p90_min_approx']} min")


if __name__ == "__main__":
    main()
