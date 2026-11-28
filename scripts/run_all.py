"""Run every analysis in order and write the outputs to results/.

    python scripts/run_all.py [--psa-draws 5000] [--skip-psa]

Data must already be in data/eoe (scripts/fetch_eoe.py, build_eoe_demand.py, build_ambsys.py;
the last two need openpyxl: pip install -e ".[data]").
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def step(name: str, *args: str) -> None:
    t = time.time()
    print(f"==> {name}", flush=True)
    subprocess.run([PY, "-W", "ignore", str(ROOT / "scripts" / name), *args], check=True, cwd=ROOT)
    print(f"    {time.time() - t:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psa-draws", default="5000")
    ap.add_argument("--skip-psa", action="store_true")
    a = ap.parse_args()
    subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:warnings"], check=True, cwd=ROOT)
    step("run_base.py")
    step("run_scenarios.py")
    if not a.skip_psa:
        step("run_psa.py", a.psa_draws)
        step("run_reconciliation.py")
        step("run_voi_rural.py")
    print("All analyses complete; outputs are in results/.")


if __name__ == "__main__":
    main()
