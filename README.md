# Drone-delivered defibrillators in the East of England: siting and cost-effectiveness

Model and analysis code for the paper:

> Sadeghi Esfahlani S, Simanjuntak S, Sanaei A, Fraess-Ehrfeld A. *Where, how many and at what value? Siting and cost-effectiveness of drone-delivered defibrillators for out-of-hospital cardiac arrest in the East of England.* Submitted to *Resuscitation*.

The model decides where drone-delivered automated external defibrillator (AED) hubs should be placed in the East of England, how many are worth funding, and whether a network is cost-effective for the NHS. It combines:

- ambulance arrival calibrated to East of England Ambulance Service Category 1 performance (NHS England AmbSYS);
- 30-day survival calibrated to the OHCAO registry for bystander-witnessed, shockable arrests;
- drone sorties limited by the AIR8 battery and energy model, hourly ERA5 weather (2020–2024) and Civil Aviation Authority airspace restrictions (AIRAC 2026-10-01);
- hub siting by mixed-integer programming over 373 public-service sites;
- a cost-utility analysis (NHS perspective, CHEERS 2022) with probabilistic sensitivity analysis, scenario and threshold analyses, value of information and equity analysis.

## Repository layout

| Folder | Contents |
|---|---|
| `src/daed/` | The model: inputs and distributions (`params.py`), data loading, ambulance and survival model, drone sorties, siting, costs and probabilistic analysis |
| `scripts/` | Data preparation and the analysis runs |
| `tests/` | Unit tests of the model components |
| `data/` | Input data (see *Data*) |
| `results/` | Outputs of every run (`*.json`, plus the probabilistic draws in `psa_draws.npy`) |

## Installation

Python 3.10 or later.

```
git clone https://github.com/ss48/daed-eoe.git
cd daed-eoe
python -m pip install -e ".[dev]"
python -m pytest
```

## Running the analyses

Run everything in order (several hours on a laptop; the probabilistic analyses take most of the time):

```
python scripts/run_all.py              # --skip-psa for a faster run without the probabilistic analyses
```

or run each step on its own:

| Script | What it does | Output |
|---|---|---|
| `run_base.py` | Base case: optimal siting for 1–100 hubs, costs, QALYs, efficiency frontier | `results/base.json` |
| `run_scenarios.py` | Structural and policy scenarios, threshold analyses, one-way sensitivity, equity, validation checks | `scenarios.json`, `thresholds.json`, `owsa.json`, `equity.json`, `validation.json`, `waterfall.json` |
| `run_psa.py [N]` | Probabilistic sensitivity analysis (default 5,000 draws), acceptability curves, EVPI and EVPPI | `psa.json`, `psa_draws.npy` |
| `run_reconciliation.py` | Shapley decomposition against the assumptions of Basu et al., comparison with Swedish service data, probabilistic analysis of combined designs | `reconciliation.json` |
| `run_voi_rural.py` | Value of information for the combined designs; rural-weighted siting | `voi_rural.json` |

`run_reconciliation.py` and `run_voi_rural.py` use the outputs of `run_base.py` and `run_psa.py`, so run them after `run_base.py` and `run_psa.py`. The `results/` folder already holds the outputs reported in the paper.

## Data

All inputs are public. Files included here:

| File | Source | Licence |
|---|---|---|
| `data/eoe/derived/eoe_lsoa_demand.csv` | Census 2021 (ONS), Indices of Deprivation 2025 (MHCLG), LSOA population-weighted centroids (ONS); built by `scripts/build_eoe_demand.py` | Open Government Licence v3.0 |
| `data/eoe/derived/ohcao_2024_params.json` | Values from the OHCAO Epidemiological Report 2024 (University of Warwick) | Cited; the report itself is not redistributed |
| `data/eoe/derived/ambsys_c1_params.json` | NHS England Ambulance Quality Indicators (AmbSYS); built by `scripts/build_ambsys.py` | Open Government Licence v3.0 |
| `data/eoe/derived/pairs_cache.npz` | Hub–area pairs after airspace screening (rebuilt automatically if deleted) | Derived |
| `data/eoe/raw/region_eoe_*.geojson` | ONS regional boundary | Open Government Licence v3.0 |
| `data/eoe/raw/osm_*.json` | OpenStreetMap (ambulance and fire stations, hospitals) | © OpenStreetMap contributors, ODbL |
| `data/eoe/raw/openmeteo_era5/` | ERA5 hourly reanalysis via Open-Meteo | CC BY 4.0 |
| `data/nats/2026-10-01/` | NATS UK AIP UAS flight restrictions, AIRAC 2026-10-01 | NATS: usage unrestricted |

To rebuild the derived files, `scripts/fetch_eoe.py` downloads the census, deprivation, centroid and registry sources, then `build_eoe_demand.py` and `build_ambsys.py` (which need `pip install -e ".[data]"`) recreate them. The AmbSYS time series is downloaded from NHS England's Ambulance Quality Indicators page. `data/PROVENANCE.md` lists every source URL and retrieval date.

## Licence

Code: MIT (see `LICENSE`). Data files keep the licences of their sources, listed above.

## Citation

If you use this code, please cite the paper above. Full citation details will be added on publication.

## Contact

Shabnam Sadeghi Esfahlani, Anglia Ruskin University (shabnam.sadeghi-esfahlani@aru.ac.uk).
