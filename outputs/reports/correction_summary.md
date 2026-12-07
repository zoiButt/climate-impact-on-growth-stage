# Phase 14: ML Correction of ERA5-Land Night Minimum Temperature — Summary

## Method

Single-station bias correction trained on WMO 17090 (Sivas airport, 1597 m).
Leave-One-Year-Out cross-validation on 2012–2024 frost-season nights (excl 2016).
Primary model: quantile mapping (QM). Secondary: random forest (RF).
Holdout: 2016 and 2025 (91 nights each).

## Key finding

**The ERA5-Land frost-night error varies by night and by location, so single-station
statistical correction cannot fix it.**

On the 10 coldest 2025 holdout nights, 6 were cold-biased (ERA5 colder than station)
and 4 warm-biased. The bias ranged from −5.6°C to +5.2°C. The sign flips from night
to night, so a model trained on average warm bias overcorrects cold-biased nights.

On the 2016 frost night (21→22 April), neither method reduced the warm bias
meaningfully:

| Night 2016-04-21 | Station | ERA5  | QM    | RF    |
|------------------|---------|-------|-------|-------|
| Min temp (°C)    | −5.0    | −2.5  | −2.5  | −3.3  |
| Bias vs station  |   —     | +2.5  | +2.5  | +1.7  |

QM shifted by −0.02°C (essentially zero). RF shifted by −0.76°C.
The ERA5 value (−2.5°C) fell in a part of the distribution where QM saw no
consistent warm bias in training.

## Holdout statistics (n = 91 nights per year)

### 2016 holdout

|               | MAE   | Bias   |
|---------------|-------|--------|
| ERA5          | 1.62  | +0.74  |
| QM            | 1.48  | +0.04  |
| RF            | 1.19  | +0.17  |
| Coldest 10% (n=10, ≤ −5.0°C): |       |        |
| ERA5          | 1.59  | +0.81  |
| QM            | 2.22  | −0.63  |
| RF            | 1.52  | +0.10  |

### 2025 holdout

|               | MAE   | Bias   |
|---------------|-------|--------|
| ERA5          | 1.78  | +0.28  |
| QM            | 1.86  | −0.62  |
| RF            | 1.58  | −0.50  |
| Coldest 10% (n=10, ≤ −6.0°C): |       |        |
| ERA5          | 2.48  | −1.24  |
| QM            | 4.29  | −3.80  |
| RF            | 3.16  | −1.92  |

On the coldest 2025 nights, both models are worse than uncorrected ERA5.
QM's coldest-10% MAE nearly doubles (2.48 → 4.29) because it overcorrects
nights that were already cold-biased.

The overall holdout difference between QM and RF (10 coldest nights per year)
is not conclusive — 10 nights is too few to distinguish model skill from noise.

## 10 coldest nights at the station

### 2025

| Night       | Station | ERA5   | ERA5−Stn | QM     | RF     |
|-------------|---------|--------|----------|--------|--------|
| 2025-04-11  | −17.0   | −11.8  |   +5.2   | −14.6  | −11.6  |
| 2025-03-01  | −12.0   | −16.4  |   −4.4   | −19.7  | −15.6  |
| 2025-03-19  |  −9.0   |  −8.5  |   +0.5   | −10.9  |  −8.2  |
| 2025-04-10  |  −8.9   | −14.5  |   −5.6   | −17.6  | −11.7  |
| 2025-03-03  |  −8.0   |  −7.9  |   +0.1   | −10.2  |  −9.4  |
| 2025-04-13  |  −8.0   | −10.2  |   −2.2   | −12.7  |  −9.3  |
| 2025-03-20  |  −7.2   |  −6.8  |   +0.4   |  −9.0  |  −8.0  |
| 2025-03-05  |  −7.0   |  −8.2  |   −1.2   | −10.6  | −11.5  |
| 2025-03-04  |  −6.0   |  −8.6  |   −2.6   | −11.0  | −11.5  |
| 2025-03-06  |  −6.0   |  −8.5  |   −2.5   | −10.9  | −11.5  |

The ERA5 error changes sign from night to night: +5.2 on April 11, −5.6 the
night before (April 10), +0.5 on March 19, −4.4 on March 1.

### 2016

| Night       | Station | ERA5   | ERA5−Stn | QM     | RF     |
|-------------|---------|--------|----------|--------|--------|
| 2016-03-16  | −10.0   | −10.2  |   −0.2   | −12.7  | −11.0  |
| 2016-03-17  |  −9.0   |  −6.3  |   +2.7   |  −8.4  |  −8.8  |
| 2016-03-15  |  −7.0   |  −8.7  |   −1.7   | −11.0  |  −8.4  |
| 2016-03-20  |  −7.0   |  −7.4  |   −0.4   |  −9.7  |  −8.5  |
| 2016-04-03  |  −7.0   |  −2.7  |   +4.3   |  −2.9  |  −2.9  |
| 2016-03-14  |  −5.0   |  −3.7  |   +1.3   |  −4.2  |  −4.7  |
| 2016-03-18  |  −5.0   |  −4.0  |   +1.0   |  −5.0  |  −3.2  |
| 2016-03-28  |  −5.0   |  −6.6  |   −1.6   |  −8.8  |  −7.8  |
| 2016-03-29  |  −5.0   |  −4.7  |   +0.3   |  −6.0  |  −5.5  |
| 2016-04-21  |  −5.0   |  −2.5  |   +2.5   |  −2.5  |  −3.3  |

Same pattern: bias = +4.3 on April 3 but −1.7 on March 15.

## Event-window risk (province-wide, cereal-area-weighted)

Percentages are weighted by cereal area (km²) per cell, matching the backtest
report convention. This gives more weight to cells with more cropland.

### 2025 (9–13 April, 1126 cell-nights)

| Model                    | B high | B mod | C high | C mod |
|--------------------------|--------|-------|--------|-------|
| Uncorrected              | 45.6%  | 13.5% |  0.9%  | 44.7% |
| QM-corrected             | 59.3%  | 17.3% |  1.0%  | 58.9% |
| In-sample shift (†)      | 88%    |  6%   |  3%    | 85%   |

### 2016 (20–22 April, 478 cell-nights)

| Model                    | B high | B mod | C high | C mod |
|--------------------------|--------|-------|--------|-------|
| Uncorrected              |  0.0%  |  3.4% |  0.0%  |  3.4% |
| QM-corrected             |  1.4%  | 19.9% |  1.4%  | 19.9% |
| In-sample shift (†)      |   16%  |  50%  |   16%  |  50%  |

(†) **In-sample, not a fair test.** Applies the station-ERA5 difference measured
at one location on the same night being tested (−5.2°C for 2025, −2.5°C for
2016) uniformly to all grid cells. Numbers from `backtest_2016_summary.md`.

Random Forest was evaluated at the station only (not applied to the grid).
At the station cell the RF correction on the 2016 frost night was −0.76°C
(vs QM −0.02°C); on the 2025 frost night RF moved by +0.19°C (essentially
zero, vs QM −2.77°C). Neither model reliably corrects both events.

B and C are identical for 2016 because snow depth was 0 cm (no snow rule
effect). With QM, 2016 moderate risk rose from 3% to 20%, but high risk
stayed near 1%. The corrected model still rates 2025 as riskier than 2016,
the opposite of the reported damage.

## Why correction fails on the frost events

1. **Night-to-night bias variability.** The ERA5 error at a single station swings
   from −5.6°C to +5.2°C across consecutive nights. A statistical model trained
   on the average relationship cannot predict which sign the error will have on a
   given night.

2. **Spatial variability.** The Tokat test (WMO 17086, 608 m) showed ERA5 has a
   cold bias (−3.95°C) there vs warm bias (+0.72°C) at Sivas. A model trained at
   one station worsens predictions at another. The province spans 600–2000+ m
   elevation with varied topography.

3. **QM distributional limits.** QM corrects the cumulative distribution but cannot
   condition on night-specific meteorology. On the 2016 frost night, the ERA5 value
   (−2.5°C) was in a range where the training data showed no consistent warm bias,
   so QM applied near-zero correction.

## Training distribution

The 2025 holdout extremes are within the training range (training station min:
−20.0 to 16.1°C; 2025 holdout: −17.0 to 13.5°C). The overcorrection on 2025's
coldest nights is not an extrapolation problem — it is a sign-of-bias problem.

## Conclusion

Single-station statistical correction of ERA5-Land night minimum temperature is
not sufficient for frost warning in Sivas. The ERA5 error varies unpredictably
by night and by location. The funded project needs:

- Multiple station sites across the province's elevation range (600–2000+ m)
  for elevation-stratified correction.
- Field temperature sensors in frost-prone agricultural basins, where cold-air
  pooling drives the largest ERA5 errors.
- Damage records (TARSİM, ÇKS) so the frost risk model can be calibrated
  against actual crop loss, not just air temperature.

The app uses uncorrected ERA5-Land data as default. Corrected data is not
shown because it is experimental and not validated.