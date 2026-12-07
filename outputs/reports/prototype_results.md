# Sivas Spring-Frost Early-Warning Prototype — Results Summary

## Overview

Explainable frost risk prototype for wheat and barley across Sivas Province, Turkiye.
Free public data only (ERA5-Land reanalysis, Open-Meteo forecasts, WorldCereal crop mask,
Sentinel-2 phenology). No station data (MGM), parcel data (CKS), or damage records (TARSIM).

Pilot period: 1 Feb - 30 Jun 2025 (UTC). Main demo event: 9-13 April 2025 frost.
Out-of-sample backtest: April 2016 frost (~40% reported wheat damage).

## Data pipeline

1. **Boundaries** - Sivas province + 17 districts (geoBoundaries, ODbL)
2. **ERA5-Land hourly** - 8 variables, 24x32 cells (0.1 deg), Feb-Jun via Earth Engine
3. **QC + inspection** - hour counts, ranges, maps, time series
4. **Preprocessing** - K to C, wind speed, relative humidity, local time
5. **DEM** - Copernicus GLO-30 mean elevation per ERA5 cell
6. **Frost events** - hours below thresholds, min temp, duration, degree-hours
7. **Cereal mask** - WorldCereal 2021 winter-cereal fraction at native 10 m, aggregated to ERA5 cells
8. **Growth stage** - GDD thermal time calibrated from Sentinel-2 NDVI phenology (two-anchor interpolation)
9. **Sentinel-2** - NDVI/EVI per district (Cloud Score+, snow mask)
10. **NDVI phenology** - green-up and peak detection, cereal presence check
11. **Frost risk** - Baselines A/B/C per cell-night, explainable reasons
12. **Streamlit app** - date slider, wheat/barley toggle, district view, forecast tab
13. **Forecast mode** - Open-Meteo current forecast + hindcast at 1/2/3-day leads
14. **2016 backtest** - season-aware pipeline, out-of-sample test
15. **ML correction** - quantile mapping + random forest, single-station (WMO 17090)

## Key results

### April 2025 frost (ERA5-Land, Baselines B and C)

Night of 11-12 April 2025:

| Metric                              | B           | C           |
|-------------------------------------|-------------|-------------|
| High-risk cereal area               | 43.8%       | 0.0%        |
| Moderate-risk cereal area           | 3.1%        | 43.8%       |
| Total warned (moderate+)            | 46.9%       | 43.8%       |
| Districts warned (of 17)            | 13          | 13          |
| Airport cell min t2m                | -11.8 C     | -11.8 C     |
| Station observed min                | -17.0 C     | -17.0 C     |
| ERA5 warm bias at airport           | +5.2 C      | +5.2 C      |

Baseline B uses growth-stage thresholds only. Baseline C adds snow insulation
(risk reduced one level if snow > 5 cm). Snow was present across the province
in April, so C converts nearly all B-high to C-moderate.

Districts warned (B moderate+): Divrigi, Yildizeli, Zara, Sarkisla, Gemerek,
Merkez, Dogansar, Hafik, Imranli, Koyulhisar, Susehri, Golova, Akincilar.
Not warned: Altinyayla, Gurun, Kangal, Ulas.

### April 2016 backtest (out-of-sample)

Night of 21-22 April 2016 (~40% reported wheat damage):

| Metric                              | B           | C           |
|-------------------------------------|-------------|-------------|
| High-risk cereal area               | 0.0%        | 0.0%        |
| Moderate-risk cereal area           | 3.4%        | 3.4%        |
| Airport ERA5 min                    | -2.5 C      | -2.5 C      |
| Station observed min                | -5.0 C      | -5.0 C      |
| ERA5 warm bias at airport           | +2.5 C      | +2.5 C      |

The model missed the 2016 damage. ERA5-Land warm bias (+2.5 C) kept grid
temperatures above the jointing threshold (-4.4 C) in most cells. Snow depth
was 0 cm, so B = C. Applying the station bias uniformly (in-sample, not fair)
would give B-high 16%, B-mod 50%.

### Hindcast: forecast warning before 11 April

| Source      | B-high | B-mod  | B total | C-high | C-mod  | C total |
|-------------|--------|--------|---------|--------|--------|---------|
| ERA5-Land   | 43.8%  |  3.1%  | 46.9%   |  0.0%  | 43.8%  | 43.8%   |
| Lead 1d     | 13.8%  | 18.6%  | 32.4%   |  6.7%  | 21.8%  | 28.5%   |
| Lead 2d     | 17.1%  | 16.0%  | 33.1%   |  9.1%  | 21.2%  | 30.3%   |
| Lead 3d     | 10.4%  | 12.7%  | 23.1%   |  7.8%  | 11.0%  | 18.8%   |

Airport cell forecast min: -9.8 C (1d), -9.4 C (2d), -7.1 C (3d) —
7-10 C warmer than station (-17.0 C).

Districts warned at all 3 leads (B): Divrigi, Yildizeli, Sarkisla, Gemerek,
Merkez, Dogansar. At lead 1: 12/13 ERA5-warned districts (misses only Akincilar).

The forecast misses secondary frost nights (April 10, 12, 13). Snow for
Baseline C comes from near-analysis (not a true forecast). Severity is
underestimated: B-high at most 17% vs 44%.

The system would have given a useful warning at 1-day lead.

### ML temperature correction (Phase 14)

Quantile mapping trained on WMO 17090 (Sivas airport, 2012-2024):

| Event                | Station | ERA5  | QM    | RF    |
|----------------------|---------|-------|-------|-------|
| 2025-04-11 min       | -17.0   | -11.8 | -14.6 | -11.6 |
| 2016-04-21 min       |  -5.0   |  -2.5 |  -2.5 |  -3.3 |

On the coldest 10% of 2025 holdout nights, both models are worse than
uncorrected ERA5 (QM MAE 4.29 vs ERA5 2.48). The ERA5 bias changes sign
from night to night (-5.6 to +5.2 C), so a model trained on average warm
bias overcorrects cold-biased nights.

Tokat spatial test (WMO 17086): ERA5 has cold bias (-3.95 C) there vs warm
bias (+0.72 C) at Sivas. Single-station correction cannot generalize.

## Prototype assumptions (not validated)

1. **Snow insulation threshold: 5 cm.** Baseline C reduces risk one level if
   snow depth > 5 cm. No citation for Sivas wheat under continental conditions.
   Sensitivity is extreme (high-risk: 76% at 0 cm, 0% at 5 cm, 64% at 10 cm,
   76% at 20 cm). Field measurement of crown temperature vs snow depth is a
   funded-phase research question.
2. **Deep exceedance margin: 2.0 C.** "High" risk requires t2m > 2 C below the
   stage threshold AND for >= 2 hours. The 2 C margin is a project assumption,
   not from C-646. Sensitivity at 1/2/3 C: 2016 B-high = 1%/0%/0%; 2025
   B-high = 52%/46%/40%.
3. **2-hour exposure rule.** "High" risk requires temperature below the stage
   threshold for >= 2 consecutive hours. This comes from C-646 guidance, but
   C-646 refers to plant-level (crown) temperature, not 2 m air temperature.
   ERA5-Land t2m is a proxy; under snow cover the crown is warmer than 2 m air,
   under clear-sky radiative cooling the crown may be colder.
4. **Wheat frost thresholds used for barley.** The K-State C-646 thresholds
   (tillering -12 C, jointing -4.4 C, booting -2.2 C, heading -1.1 C) are for
   winter wheat. The same thresholds are applied to barley because no equivalent
   barley-specific source was found. Barley may differ in sensitivity at certain
   stages; this is a funded-phase research question.
5. **Single-station correction.** ML bias correction trained on one airport
   station (WMO 17090). ERA5 error varies by night (-5.6 to +5.2 C) and by
   location (warm bias at Sivas, cold bias at Tokat). Single-station correction
   cannot generalize across the province.
6. **Near-analysis snow in forecast mode.** Previous Runs API has no snow depth.
   Snow comes from Historical Forecast API (near-analysis). Baseline C snow
   insulation in forecast mode is not a true forecast test.
7. **skt_c := t2m_c in forecast mode.** No skin temperature in Open-Meteo;
   forecast uses t2m as a proxy. Conservative (understates frost).
8. **Hourly shift method.** Nightly bias correction (predicted_min - ERA5_min)
   applied uniformly to all hours within a night. Preserves hourly shape but
   assumes constant bias within a night.

## Honest limitations

- ERA5-Land (~9 km) smooths cold-air pooling; local night frosts underestimated.
- 2025 cereal losses mixed frost and drought; yield drops are not frost labels.
- WorldCereal 2021 mask is a different year from 2025 (field shifts).
- Spring-sown cereals in high-altitude districts are missed by the winter mask.
- Growth-stage uncertainty +/-10 days; Susehri/Akincilar less reliable.
- K-State thresholds are plant-level, not 2 m air temperature.
- Forecast skill degrades rapidly beyond 2-3 days.

## Binding constraint

ERA5-Land underestimates frost-night temperatures by 2.5-5 C. This is the
single largest source of error. Snow rules and growth-stage calibration cannot
compensate. The funded project needs:

- Multiple weather stations across Sivas (600-2000+ m) for elevation-stratified
  bias correction.
- Field temperature sensors in frost-prone basins (cold-air pooling).
- Damage records (TARSIM, CKS) for model calibration against actual crop loss.
- MGM station data for proper validation.
