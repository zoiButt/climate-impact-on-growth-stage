# Climate Impact on Growth Stage

**Stage-aware spring frost risk for wheat and barley in Sivas Province, Türkiye**

How much damage a spring frost does to a cereal crop depends on two things: how
cold it gets, and what growth stage the crop has reached. Temperature drives
crop development through accumulated growing degree days, and each stage has a
different frost tolerance: a tillering plant survives about −11 °C, while a
flowering ear can be injured near −1 °C. This project models both together.
Weather data determine the growth stage of every cereal grid cell each day,
and frost risk is then judged against the damage limit for that stage, with
snow cover taken into account.

The prototype was built as a feasibility study for a research project at Sivas
University of Science and Technology (SBTÜ), Department of Computer Engineering.

The system separates three layers: **hazard** (meteorological frost),
**exposure** (cereals in a frost-sensitive growth stage) and **damage**
(verified crop loss, which the prototype does not yet have). It runs on free
public data only: ERA5-Land reanalysis, Open-Meteo forecasts, the WorldCereal
crop map, Sentinel-2 phenology and the Copernicus GLO-30 DEM. Official MGM
station networks, ÇKS parcel data and TARSİM damage records are not yet
included.

## Growth stages and frost damage limits

| Stage | Starts at | Damage limit (K-State C-646) |
|---|---|---|
| Dormant | before spring green-up | not applied |
| Tillering | spring green-up (Sentinel-2) | −11.1 °C |
| Jointing | 214 GDD | −4.4 °C |
| Booting | 465 GDD | −2.2 °C |
| Heading | 655 GDD | −1.1 °C |
| Flowering | 830 GDD | −1.1 °C |
| End of season | 1067 GDD | not applied |

GDD = growing degree days, base 0 °C, accumulated from 1 January. The jointing
threshold (214) is the median GDD on the Sentinel-2 green-up date across the 13
districts with at least 20 km² of cereals. Later thresholds are calibrated to
Sentinel-2 peak greenness. Leave-one-district-out errors are 10.6 days for
green-up and 7.9 days for peak greenness.

Frost risk is computed in three versions: temperature only (A), plus growth
stage (B), plus snow cover (C).

## Main results

The 9–13 April 2025 frost is the main test event, and the 20–22 April 2016
frost is an out-of-sample backtest.

- ERA5-Land (~9 km) is 2.5–5 °C warmer than the Sivas airport station
  (WMO 17090) on frost nights. This warm bias means damaging frosts are missed
  or understated.
- At 1-day forecast lead (Open-Meteo), the system would have flagged 32% of
  cereal area at moderate or higher risk, covering 12 of the 13 districts
  flagged with ERA5-Land. Severity is underestimated (high risk at most 17% vs
  44% with reanalysis).
- The 2016 backtest, using thresholds calibrated on 2025, assigned 0% high risk
  despite about 40% reported damage, which points to the reanalysis warm bias as
  the main limitation.
- ML bias correction trained on a single airport station is insufficient: the
  ERA5-Land error changes sign from night to night and from place to place.

**Conclusion:** the prototype runs end to end, but 9 km reanalysis alone cannot
reliably detect damaging frost. The next phase adds field temperature, snow and
crop-stage observations, local bias correction and damage records so the model
can be calibrated and validated properly.

Full results: `outputs/reports/prototype_results.md`

## Limitations

- ERA5-Land (~9 km) smooths out cold-air pooling in valleys, so local frosts are
  likely underestimated.
- 2025 cereal losses in Türkiye mixed frost and drought, so yield drops cannot
  be read as frost labels without accounting for drought.
- ERA5-Land is a reanalysis published with a delay; operational early warning
  needs forecast input.
- The WorldCereal 2021 map is from a different year than 2025, so field
  locations may have shifted. Spring-sown cereals are not captured.
- The growth-stage model has about ±10 days of uncertainty; the Suşehri and
  Akıncılar valleys are less reliable. The tillering–jointing boundary in
  particular needs field calibration.
- Barley uses the wheat damage limits (K-State C-646), as no barley-specific
  equivalent was found.
- The snow insulation threshold (5 cm) is an unvalidated assumption, and results
  are very sensitive to it.

## Status

| Phase | Description | Status |
|---|---|---|
| 1 | Area of interest, boundaries, project setup | Done |
| 2 | ERA5-Land 2025 download (Earth Engine) | Done |
| 3 | Inspect and QC raw ERA5-Land | Done |
| 4 | Preprocessing (K to °C, wind, humidity) | Done |
| 5 | Frost event detection | Done |
| 6 | Cereal map (WorldCereal 2021) | Done |
| 7 | Growth stage (GDD + Sentinel-2 calibration) | Done (tillering from green-up, jointing 214 GDD; ±10 day uncertainty) |
| 8 | Sentinel-2 NDVI/EVI | Done |
| 9 | Frost risk (versions A/B/C) | Done (sensitive to the snow assumption) |
| 10 | Streamlit + Folium app | Done |
| 11 | Forecast mode (Open-Meteo hindcast) | Done (useful 1-day warning) |
| 12 | Project proposal | In progress |
| 13 | 2016 out-of-sample backtest | Done (2016 damage missed) |
| 14 | ML temperature correction | Done (single station insufficient) |

## Setup

```bash
git clone https://github.com/zoiButt/climate-impact-on-growth-stage.git
cd climate-impact-on-growth-stage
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
3. Set your project ID so the code can find it, either:
   ```bash
   export EE_PROJECT=<your-ee-project-id>
   ```
   or create a `.ee_project` file in the project root containing just the ID.

### Interactive app

```bash
.venv/bin/python -m streamlit run src/app/frost_app.py
```

The Forecast tab appears once hindcast data has been generated.

## Full pipeline

Commands are listed in execution order. Steps marked `(EE)` require
Earth Engine access, with `EE_PROJECT` set (see Setup above).

```bash
# --- Phase 1-3: Boundaries, download, inspect ---
python -m src.acquisition.boundaries                                    # province + 17 districts
python -m src.acquisition.era5_land_ee --project $EE_PROJECT            # ERA5-Land Feb-Jun 2025 (EE)
python -m src.acquisition.era5_land_ee --project $EE_PROJECT --months 2025-04  # (or one month first)
python -m src.preprocessing.era5_inspect                                # maps + time series + QC report

# --- Phase 4-5: Preprocess, frost events ---
python -m src.preprocessing.era5_preprocess                             # unit conversion -> data/interim/
python -m src.acquisition.dem_glo30 --project $EE_PROJECT               # GLO-30 DEM per ERA5 cell (EE)
python -m src.features.frost_events                                     # frost event detection

# --- Phase 6-8: Cereal map, growth stage, NDVI ---
python -m src.features.cereal_mask --project $EE_PROJECT                # WorldCereal 2021 cereal map (EE)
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
python -m src.correction.train_models                                   # leave-one-year-out CV + model selection
python -m src.correction.apply_correction                               # apply to holdout + grid
```

## Pipeline scripts

Helper scripts in `scripts/pipeline/` used to produce specific pipeline outputs:

- **export_v2_and_recount.py** exports the v2 cereal map Earth Engine asset in
  WorldCereal's native CRS (fixing v1 grid-alignment artifacts) and writes an
  updated `cereal_check_2025.csv`.
- **rerun_cereal_stats.py** re-runs the cereal check statistics using the
  existing v2 asset without re-exporting.

## Project layout

```
src/config/config.yaml              all settings (single source of truth)
src/config/settings.py              load_config(), project_path(), get_ee_project()
src/acquisition/                    data download (boundaries, ERA5, S2, DEM, forecast)
src/preprocessing/                  unit conversion, QC, station comparison
src/features/                       frost events, cereal map, growth stage, phenology
src/labels/                         Ministry phenology validation
src/models/                         frost risk (versions A/B/C)
src/forecast/                       Open-Meteo forecast + hindcast
src/backtest/                       2016 out-of-sample backtest
src/correction/                     ML temperature correction (Phase 14)
src/app/frost_app.py                Streamlit + Folium interactive app
scripts/pipeline/                   pipeline helper scripts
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
- **Units:** raw files keep ERA5 units (K, m). Conversion happens in preprocessing only.
- **Config:** all dates, variables, paths and thresholds are in `src/config/config.yaml`.
- **Raw data** is never overwritten unless `--overwrite` is passed.
- **Provenance:** every download is logged in `data/raw/manifest.jsonl`.

## Data sources and licences

| Dataset | Source | Licence | Attribution |
|---|---|---|---|
| Province and district boundaries | [geoBoundaries](https://www.geoboundaries.org/) gbOpen TUR ADM1/ADM2 | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/) | © geoBoundaries / OpenStreetMap contributors, ODbL 1.0 |
| ERA5-Land hourly reanalysis | [Copernicus Climate Change Service (C3S)](https://cds.climate.copernicus.eu/) via Earth Engine | [Copernicus licence](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=download) | Contains modified Copernicus Climate Change Service information [2025]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the information it contains. |
| Copernicus GLO-30 DEM | [Copernicus DEM](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model) via Earth Engine | [Copernicus licence](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model) | Contains modified Copernicus Sentinel data [2025], processed by ESA. |
| Sentinel-2 L2A | [Copernicus Sentinel-2](https://sentinels.copernicus.eu/) via Earth Engine | [Copernicus licence](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice) | Contains modified Copernicus Sentinel data [2024–2025]. |
| WorldCereal 2021 | [ESA WorldCereal](https://esa-worldcereal.org/) via Earth Engine | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | ESA WorldCereal 2021, CC BY 4.0 |
| Open-Meteo forecast/hindcast | [Open-Meteo](https://open-meteo.com/) API (free tier) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Open-Meteo.com, CC BY 4.0 |
| Station data (Meteostat) | [Meteostat](https://meteostat.net/) and its data providers (NOAA ISD, METAR) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Source: [Meteostat](https://meteostat.net/). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Data providers: NOAA ISD, METAR. |
| Ministry phenology reports | T.C. Tarım ve Orman Bakanlığı (Ministry of Agriculture and Forestry) | Public government data | Monthly phenology observation reports from [istatistik.tarimorman.gov.tr](https://istatistik.tarimorman.gov.tr/) |

### Data included in this repository

Small derived and external data files are included under `data/external/` and
`data/raw/`. Large regenerable files (ERA5-Land NetCDF, interim, processed,
forecast) are excluded via `.gitignore` and must be regenerated by running the
pipeline.

### Ministry phenology reports

The raw Ministry `.xlsx` files are not redistributed in this repository. The
derived CSV (`data/external/reports/sivas_phenology_2024_25.csv`) and the
translation table (`data/external/reports/sivas_phenology_translations.csv`)
are included.

To obtain the original reports, download the monthly "İl Düzeyi Fenolojik
Gözlem Raporu" (province-level phenology observation report) for Sivas from
<https://istatistik.tarimorman.gov.tr/>.

Name the files `ministry_phenology_YYYY-MM.xlsx` (for example
`ministry_phenology_2025-04.xlsx`), place them in `data/external/reports/` and
run:

```bash
python -m src.labels.ministry_phenology
```

### Test fixtures (`data/external/samples_2024/`)

The two CSV files in `samples_2024/` are early test fixtures with known data
quality issues: the ERA5 CSV covers a single point with no coordinates, has
empty t2m for 21–30 May (240 hours), is missing 31 May entirely, and contains
tiny negative precipitation from de-accumulation. The Sentinel-2 CSV has
same-day duplicates from overlapping tiles. These files are kept only so older
tests keep working and are **not** used in the prototype results.

## Reports

- `outputs/reports/prototype_results.md`: all results in one place
- `outputs/reports/forecast_hindcast.md`: hindcast tables and analysis
- `outputs/reports/correction_summary.md`: ML correction results
- `outputs/reports/backtest_2016_summary.md`: 2016 backtest analysis
