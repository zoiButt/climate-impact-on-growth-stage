# Sivas Wheat & Barley Spring-Frost Early-Warning Prototype

Explainable spring frost early-warning prototype for wheat and barley across
Sivas Province, Turkiye.  Built as a feasibility prototype for a
TUBİTAK-funded research project (Sivas University of Science and Technology,
Computer Engineering).

The system separates three layers --- **hazard** (meteorological frost),
**exposure** (cereals in a frost-sensitive growth stage), and **damage**
(verified crop loss, which the prototype does not have).  It runs on free
public data only: ERA5-Land reanalysis, Open-Meteo forecasts, WorldCereal crop
mask, Sentinel-2 phenology, and Copernicus GLO-30 DEM.  Station data (MGM),
parcel data (CKS), and insurance damage records (TARSIM) are funded-phase work.

## Main results

The 9--13 April 2025 frost is the demo event.  Key findings:

- ERA5-Land (~9 km) underestimates frost-night temperatures by 2.5--5 degrees C
  compared to the airport station (WMO 17090).  This warm bias means damaging
  frosts are missed or understated.
- At 1-day forecast lead (Open-Meteo), the system would have flagged 32% of
  cereal area at moderate+ risk, covering 12 of 13 ERA5-warned districts.
  Severity is underestimated (high risk at most 17% vs 44% in reanalysis).
- The 2016 out-of-sample backtest (applied 2025-calibrated thresholds) assigned
  0% high risk despite ~40% reported damage, confirming that the reanalysis warm
  bias is the binding constraint.
- ML bias correction trained on a single airport station is insufficient: the
  ERA5 error changes sign night-to-night and location-to-location.

**Conclusion:** the prototype runs end to end, but 9 km reanalysis alone cannot
reliably detect damaging frost.  The funded project adds field temperature and
crop-stage sensors, local bias correction, and damage records so the model can
be calibrated and validated properly.

Full results: `outputs/reports/prototype_results.md`

## Limitations

- ERA5-Land (~9 km) smooths out cold-air pooling in valleys; local frosts are
  likely underestimated.
- 2025 cereal losses in Turkiye mixed frost and drought --- yield drops cannot
  be read as frost labels without accounting for drought.
- ERA5-Land is a reanalysis (published with a delay); actual early warning needs
  forecast input (a later phase).
- The WorldCereal 2021 mask is a different year from 2025, so field locations
  may have shifted.  Spring-sown cereals are not captured.
- The growth-stage model has +/-10 day uncertainty; Susehri and Akincılar
  valleys are less reliable.
- Barley frost thresholds use wheat values (K-State C-646) as no
  barley-specific equivalent was found.
- Snow insulation threshold (5 cm) is an unvalidated assumption with extreme
  sensitivity on the results.

## Status

All prototype phases complete except the TUBİTAK write-up.

| Phase | Description | Status |
|---|---|---|
| 1 | AOI, boundaries, project setup | Done |
| 2 | ERA5-Land 2025 download (Earth Engine) | Done (user runs locally) |
| 3 | Inspect & QC raw ERA5 | Done |
| 4 | Preprocessing (K to C, wind, humidity) | Done |
| 5 | Frost-event detection | Done |
| 6 | Cereal mask (WorldCereal 2021) | Done |
| 7 | Growth stage (GDD + S2 calibration) | Done (tillering 199, jointing 214; +/-10 day uncertainty) |
| 8 | Sentinel-2 NDVI/EVI | Done |
| 9 | Frost risk (Baselines A/B/C) | Done (sensitive to snow assumption) |
| 10 | Streamlit + Folium app | Done |
| 11 | Forecast mode (Open-Meteo hindcast) | Done (useful 1-day warning) |
| 12 | TUBİTAK write-up | Pending |
| 13 | 2016 out-of-sample backtest | Done (missed 2016 damage) |
| 14 | ML temperature correction | Done (single-station insufficient) |

## Setup

```bash
cd sivas_frost_project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                    # 162 tests, all should pass
```

### Earth Engine (one time)

1. Register a Google Cloud project for Earth Engine at
   <https://code.earthengine.google.com>.
2. Authenticate:
   ```bash
   earthengine authenticate
   ```
3. Set your project ID so the code can find it --- either:
   ```bash
   export EE_PROJECT=<your-ee-project-id>
   ```
   or create a `.ee_project` file in the project root containing just the ID.

### Interactive app

```bash
.venv/bin/python -m streamlit run src/app/frost_app.py
```

The Forecast tab appears if hindcast data has been generated.

## Full pipeline

Commands are listed in execution order.  Steps marked `(EE)` require
Earth Engine access.  Your `EE_PROJECT` must be set (see Setup above).

```bash
# --- Phase 1-3: Boundaries, download, inspect ---
python -m src.acquisition.boundaries                                    # province + 17 districts
python -m src.acquisition.era5_land_ee --project $EE_PROJECT            # ERA5-Land Feb-Jun 2025 (EE)
python -m src.acquisition.era5_land_ee --project $EE_PROJECT --months 2025-04  # (or one month first)
python -m src.preprocessing.era5_inspect                                # maps + time series + QC report

# --- Phase 4-5: Preprocess, frost events ---
python -m src.preprocessing.era5_preprocess                             # unit convert -> data/interim/
python -m src.acquisition.dem_glo30 --project $EE_PROJECT               # GLO-30 DEM per ERA5 cell (EE)
python -m src.features.frost_events                                     # frost event detection

# --- Phase 6-8: Crop mask, growth stage, NDVI ---
python -m src.features.cereal_mask --project $EE_PROJECT                # WorldCereal 2021 cereal mask (EE)
python -m src.acquisition.era5_land_preseason --project $EE_PROJECT     # preseason t2m Sep 2024-Jan 2025 (EE)
python -m src.features.growth_stage                                     # GDD + stage assignment
python -m src.acquisition.sentinel2_ndvi --project $EE_PROJECT          # S2 NDVI/EVI per district (EE)
python -m src.features.ndvi_phenology                                   # phenology detection + plots
python -m src.labels.ministry_phenology                                 # Ministry phenology -> Sivas CSV

# --- Phase 9: Frost risk ---
python -m src.models.frost_risk                                         # risk per cell-night + maps

# --- Phase 10: Interactive app ---
python -m streamlit run src/app/frost_app.py                            # Streamlit + Folium app

# --- Phase 11: Forecast mode (no EE needed) ---
python -m src.forecast.run_forecast                                     # current forecast + risk
python -m src.forecast.run_forecast --hindcast                          # April 2025 hindcast (1/2/3-day)

# --- Phase 13: 2016 backtest ---
python -m src.acquisition.era5_land_ee --project $EE_PROJECT --season 2016
python -m src.acquisition.era5_land_preseason --project $EE_PROJECT --season 2016
python -m src.acquisition.era5_land_snow --project $EE_PROJECT --season 2016
python -m src.preprocessing.era5_preprocess --season 2016
python -m src.preprocessing.station_compare                             # ERA5 vs WMO 17090 (2025)
python -m src.preprocessing.station_compare --season 2016               # ERA5 vs WMO 17090 (2016)
python -m src.backtest.backtest_2016                                    # full backtest + comparison

# --- Phase 14: ML correction ---
python -m src.correction.station_data                                   # fetch station night minima
python -m src.acquisition.era5_station_ee --project $EE_PROJECT         # ERA5 features at station cells (EE)
python -m src.correction.build_training                                 # merge station + ERA5
python -m src.correction.train_models                                   # LOYO CV + model selection
python -m src.correction.apply_correction                               # apply to holdout + grid
```

## Pipeline scripts

Helper scripts in `scripts/pipeline/` that were used to produce specific
pipeline artifacts:

- **export_v2_and_recount.py** --- exports the v2 cereal mask EE asset in
  WorldCereal's native CRS (fixing v1 grid-alignment artifacts) and writes
  updated `cereal_check_2025.csv`.
- **rerun_cereal_stats.py** --- re-runs cereal check statistics using the
  existing v2 asset without re-exporting.

## Project layout

```
src/config/config.yaml              all settings (single source of truth)
src/config/settings.py              load_config(), project_path(), get_ee_project()
src/acquisition/                    data download (boundaries, ERA5, S2, DEM, forecast)
src/preprocessing/                  unit conversion, QC, station comparison
src/features/                       frost events, cereal mask, growth stage, phenology
src/labels/                         Ministry phenology validation
src/models/                         frost risk (Baselines A/B/C)
src/forecast/                       Open-Meteo forecast + hindcast
src/backtest/                       2016 out-of-sample backtest
src/correction/                     ML temperature correction (Phase 14)
src/app/frost_app.py                Streamlit + Folium interactive app
scripts/pipeline/                   one-off pipeline helper scripts
data/raw/                           downloaded files (never edited)
data/interim/                       unit-converted
data/processed/                     model-ready tables
data/external/                      boundaries, samples, station data
data/forecast/                      Open-Meteo forecast/hindcast data
outputs/figures|maps|metrics|reports/
tests/                              162 tests
```

## Conventions

- **Time:** UTC everywhere. Local time (UTC+3) only as a derived column.
- **Date ranges:** start-inclusive, end-exclusive.
- **Units:** raw files keep ERA5 units (K, m). Conversion in preprocessing only.
- **Config:** all dates, variables, paths, thresholds in `src/config/config.yaml`.
- **Raw data** never overwritten unless `--overwrite` is passed.
- **Provenance:** every download logged in `data/raw/manifest.jsonl`.

## Data sources and licences

| Dataset | Source | Licence | Attribution |
|---|---|---|---|
| Province + district boundaries | [geoBoundaries](https://www.geoboundaries.org/) gbOpen TUR ADM1/ADM2 | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/) | (c) geoBoundaries / OpenStreetMap contributors, ODbL 1.0 |
| ERA5-Land hourly reanalysis | [Copernicus Climate Change Service (C3S)](https://cds.climate.copernicus.eu/) via Earth Engine | [Copernicus licence](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=download) | Contains modified Copernicus Climate Change Service information [2025]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the information it contains. |
| Copernicus GLO-30 DEM | [Copernicus DEM](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model) via Earth Engine | [Copernicus licence](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model) | Contains modified Copernicus Sentinel data [2025], processed by ESA. |
| Sentinel-2 L2A | [Copernicus Sentinel-2](https://sentinels.copernicus.eu/) via Earth Engine | [Copernicus licence](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) | Contains modified Copernicus Sentinel data [2024-2025]. |
| WorldCereal 2021 | [ESA WorldCereal](https://esa-worldcereal.org/) via Earth Engine | [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) | ESA WorldCereal 2021, CC-BY 4.0 |
| Open-Meteo forecast/hindcast | [Open-Meteo](https://open-meteo.com/) API (free tier) | [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Open-Meteo.com, CC-BY 4.0 |
| Station data (Meteostat) | [Meteostat](https://meteostat.net/) and its data providers (NOAA ISD, METAR) | [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Source: [Meteostat](https://meteostat.net/). Licence: [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/). Data providers: NOAA ISD, METAR. |
| Ministry phenology reports | T.C. Tarim ve Orman Bakanligi (Turkish Ministry of Agriculture and Forestry) | Public government data | Monthly phenology observation reports from [istatistik.tarimorman.gov.tr](https://istatistik.tarimorman.gov.tr/) |

### Data included in this repository

Small derived/external data files are included under `data/external/` and
`data/raw/`.  Large regenerable files (ERA5-Land NetCDF, interim, processed,
forecast) are excluded via `.gitignore` and must be regenerated by running the
pipeline.

### Ministry phenology reports

The raw Ministry `.xlsx` files are not redistributed in this repository.  The
derived CSV (`data/external/reports/sivas_phenology_2024_25.csv`) and the
translation table (`data/external/reports/sivas_phenology_translations.csv`)
are included.

To obtain the original reports, download the monthly "Il Duzeyi Fenolojik
Gozlem Raporu" (province-level phenology observation report) for Sivas from:
<https://istatistik.tarimorman.gov.tr/>

Files are named `ministry_phenology_YYYY-MM.xlsx` (e.g.
`ministry_phenology_2025-04.xlsx`).  Place them in `data/external/reports/` and
run:

```bash
python -m src.labels.ministry_phenology
```

### Test fixtures (`data/external/samples_2024/`)

The two CSV files in `samples_2024/` are early test fixtures with known data
quality issues: the ERA5 CSV covers a single point with no coordinates, has
empty t2m for 21--30 May (240 hours), is missing 31 May entirely, and contains
tiny negative precipitation from de-accumulation.  The Sentinel-2 CSV has
same-day duplicates from overlapping tiles.  These files are kept for test
backward compatibility only and are **not** used in the prototype results.

## Reports

- `outputs/reports/prototype_results.md` --- all results in one place
- `outputs/reports/forecast_hindcast.md` --- hindcast tables and analysis
- `outputs/reports/correction_summary.md` --- ML correction results
- `outputs/reports/backtest_2016_summary.md` --- 2016 backtest analysis
