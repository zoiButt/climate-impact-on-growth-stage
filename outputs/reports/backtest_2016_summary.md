# 2016 Out-of-Sample Backtest — Summary for TÜBİTAK Proposal

## Setup

The 2025-calibrated frost risk model was applied unchanged to the April 2016
Sivas frost event (~40% of sown wheat area damaged, per Sivas Ziraat Odasi and
Provincial Directorate frost damage assessment; cold night 21 April 2016).

- **Thresholds:** 2025-calibrated GDD thresholds applied out-of-sample.
- **Phenology:** No Sentinel-2 data for 2016. Growth stages predicted from GDD
  only (no satellite check). Dominant stage on 21 April: jointing.
- **Cereal mask:** WorldCereal 2021 (same both years).
- **Snow:** ERA5-Land snow depth (hourly). April 2016 had almost no snow
  (mean 0.2 cm); April 2025 had substantial snow (mean 11.4 cm).


## 2016 vs 2025 side by side

| Metric                     | 2016 (Apr 20-22)    | 2025 (Apr 9-13)     |
|----------------------------|---------------------|---------------------|
| Frost nights               | 2                   | 5                   |
| Coldest ERA5 t2m           | -6.2 C              | -19.9 C             |
| Mean snow depth            | 0.2 cm              | 11.4 cm             |
| Dominant stage             | jointing            | tillering           |
| Unique cereal area, frost  | 2,193 km2           | 1,266 km2           |
| **B high %**               | **0%**              | **46%**             |
| **C high %**               | **0%**              | **1%**              |
| Reported outcome           | ~40% damage         | Little damage        |

The model assigns near-zero risk in 2016 and substantial risk in 2025. This is
the opposite of the reported outcomes.


## Station vs ERA5 — cold nights

WMO 17090 (Sivas Nuri Demirag Airport, 39.8138 N, 36.9035 E, 1597 m) is the
only available hourly station for Sivas.

| Night             | Station min | ERA5 t2m min | ERA5 warm bias |
|-------------------|-------------|--------------|----------------|
| 2016-04-21 to 22  | -5.0 C      | -2.5 C       | +2.5 C         |
| 2025-04-11 to 12  | -17.0 C     | -11.8 C      | +5.2 C         |

Overall 2016 mean bias: -0.11 C (383 matched hours). The warm bias appears
specifically on cold nights, when radiative cooling and cold-air pooling
produce local minima that ERA5-Land (~9 km) cannot resolve.


## Sensitivity — alternative temperatures

Baseline B (stage, no snow) and C (stage + snow) under three temperature
assumptions.

| Scenario                    | Year | B high | B mod | C high | C mod |
|-----------------------------|------|--------|-------|--------|-------|
| t2m (original)              | 2016 |     0% |    3% |     0% |    3% |
| t2m (original)              | 2025 |    46% |   14% |     1% |   45% |
| skt (skin temperature)      | 2016 |     1% |    3% |     1% |    3% |
| skt (skin temperature)      | 2025 |    57% |    3% |     1% |   57% |
| t2m - station bias (*)      | 2016 |    16% |   50% |    16% |   50% |
| t2m - station bias (*)      | 2025 |    88% |    6% |     3% |   85% |

(*) **In-sample**: the bias correction uses the station-ERA5 difference
measured at one location on the same night being tested. It is not a fair
predictive test. It shows what the model *would* produce if input temperatures
were closer to observed, not what it would produce operationally.

No scenario simultaneously shows meaningful risk in 2016 and low risk in 2025.
The bias correction raises both years proportionally.


## Exceedance margin sensitivity

The model classifies "high" risk when t2m exceeds the stage threshold by more
than `exceedance_moderate_deg` AND for at least 2 hours. The default margin
(2 C) is a project ASSUMPTION, not from C-646.

| Margin | Year | B high | B mod | C high | C mod |
|--------|------|--------|-------|--------|-------|
|   1 C  | 2016 |     1% |    3% |     1% |    3% |
|   1 C  | 2025 |    52% |    7% |     1% |   51% |
|   2 C  | 2016 |     0% |    3% |     0% |    3% |
|   2 C  | 2025 |    46% |   14% |     1% |   45% |
|   3 C  | 2016 |     0% |    3% |     0% |    3% |
|   3 C  | 2025 |    40% |   19% |     1% |   40% |

The margin matters little for 2016 because the exceedance itself is small
(max 1.4 C below the jointing threshold). Even at 1 C, only 1% reaches high.


## Candidate reasons the model missed 2016 damage

None of these is proven. Each may contribute.

1. **ERA5-Land warm bias on cold nights.** The reanalysis underestimates
   cold-night minima by 2.5 C (2016) to 5.2 C (2025) at the single available
   station. If province-wide bias is similar, actual temperatures crossed the
   jointing threshold (-4.4 C) more deeply and for longer than ERA5 shows.

2. **Growth stage uncertainty.** 2016 stages are GDD-predicted (no satellite
   calibration). If crops were more advanced (booting at -2.2 C or heading at
   -1.1 C), the same temperatures would be much more damaging. The worst-case
   (+10 day) scenario shows moderate risk up to 22% in some districts.

3. **Sub-grid cold-air pooling.** ERA5-Land at ~9 km cannot resolve
   valley-bottom inversions. Actual minimum temperatures in frost-prone basins
   may have been several degrees colder than the grid-cell value.

4. **2 C deep-exceedance margin.** The "high" classification requires t2m to
   drop more than 2 C below the stage threshold. On 21 April 2016, 54 jointing
   cells crossed -4.4 C but all by less than 1.4 C. This is a project
   assumption, not from C-646, but reducing it to 1 C changes 2016 B-high to
   only 1%.

5. **Single-station bias.** The warm bias is measured at one airport location.
   Province-wide bias may differ, especially in higher-altitude agricultural
   areas with stronger cold-air drainage.


## Limitations

- The cereal mask (WorldCereal 2021) is from a different year. Some 2016 fields
  may be missed or mislocated.
- K-State C-646 thresholds are plant-level temperatures for 2-hour exposure.
  ERA5-Land reports 2 m air temperature, which is colder than crown temperature
  under snow but warmer than crown temperature under clear-sky radiative cooling.
- The snow insulation rule (5 cm threshold) is an assumption with no primary
  citation for Sivas wheat under continental conditions.
- The 2 C exceedance margin and the 2-hour duration rule are project assumptions.
- This is a reanalysis-based prototype, not an operational forecast system.


## Implication for the funded project

The prototype runs end to end for Sivas. Tested on two years, it shows that
9 km reanalysis data underestimates frost-night temperatures by 2.5-5 C, so
damaging frosts are missed. Snow and growth-stage rules alone cannot fix this.
The funded project adds field temperature and crop-stage sensors, local bias
correction, and damage records (TARSİM, ÇKS) so the model can be calibrated
and tested properly.
