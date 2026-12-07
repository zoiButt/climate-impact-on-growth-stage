# Phase 11: Forecast Hindcast Results — April 2025 Frost Event

## Method

True hindcast using Open-Meteo Previous Runs API: archived forecasts at 1-, 2-, and
3-day lead times for 9–13 April 2025. Temperature, dewpoint, and wind speed come from
archived forecasts. Snow depth comes from the Historical Forecast API (near-analysis,
not a true forecast — see Snow section below). Risk computed using the same Baseline B
and C logic as ERA5-Land.

362 ERA5-Land grid cells over Sivas province, ~11 km Open-Meteo resolution mapped to
the 0.1° ERA5-Land grid. Batch-to-disk caching with exponential backoff retries
(5 attempts, 2→32 s waits) to handle rate limits.

## Results are compared with ERA5-Land, not with damage

The prototype has no verified damage labels. All comparisons below are hindcast vs
ERA5-Land reanalysis. ERA5-Land itself underestimates frost severity (see Phase 14
correction summary).

## Airport cell (39.8°N, 36.9°E — nearest to WMO 17090)

Night of 11→12 April 2025:

| Source         | Night min (°C) | Error vs station |
|----------------|----------------|------------------|
| Station        | −17.0          | —                |
| ERA5-Land      | −11.8          | +5.2 (warm)      |
| Forecast 1d    | −9.8           | +7.2 (warm)      |
| Forecast 2d    | −9.4           | +7.6 (warm)      |
| Forecast 3d    | −7.1           | +9.9 (warm)      |

The forecast is 7–10°C warmer than the station observation. ERA5-Land is already
+5.2°C warm; the forecast adds another 2–5°C on top. Despite this, all leads
classify the airport cell correctly as B=high, C=moderate, because the temperature
still exceeds the frost threshold by enough.

The province-wide forecast minimum was colder than ERA5: lead 1 reached −17.1°C
(vs ERA5 ~−13°C), suggesting the forecast captured extreme cold at high-altitude
cells even though it missed it at the airport cell.

## Province cereal-area risk — night of 11 April

| Source      | B-high | B-mod  | B total≥mod | C-high | C-mod  | C total≥mod |
|-------------|--------|--------|-------------|--------|--------|-------------|
| ERA5-Land   | 43.8%  |  3.1%  | **46.9%**   |  0.0%  | 43.8%  | **43.8%**   |
| Lead 1d     | 13.8%  | 18.6%  | **32.4%**   |  6.7%  | 21.8%  | **28.5%**   |
| Lead 2d     | 17.1%  | 16.0%  | **33.1%**   |  9.1%  | 21.2%  | **30.3%**   |
| Lead 3d     | 10.4%  | 12.7%  | **23.1%**   |  7.8%  | 11.0%  | **18.8%**   |

Severity is underestimated: ERA5 gives 44% B-high, the best hindcast (lead 2) gives
only 17%. Most "high" risk is downgraded to "moderate" in the forecast. Total warned
area (moderate+) drops from 47% (ERA5) to 23–33% (forecast).

## Province cereal-area risk — full 9–13 April window

| Source      | B-high | B-mod  | C-high | C-mod  |
|-------------|--------|--------|--------|--------|
| ERA5-Land   | 24.1%  |  7.1%  |  0.5%  | 23.6%  |
| Lead 1d     |  2.9%  |  4.2%  |  1.4%  |  4.6%  |
| Lead 2d     |  3.7%  |  3.4%  |  1.9%  |  4.5%  |
| Lead 3d     |  2.2%  |  2.8%  |  1.7%  |  2.3%  |

Over the full 5-night window, the forecast concentrates risk on April 11 and misses
the secondary frost nights (April 10, 12, 13) that ERA5 captures. The multi-night
shares are much lower as a result.

## District warnings (worst risk 9–13 April, moderate or above)

| District    | ERA5 B/C   | Lead 1 B/C  | Lead 2 B/C  | Lead 3 B/C  |
|-------------|------------|-------------|-------------|-------------|
| Divriği     | HIGH/HIGH  | HIGH/HIGH   | HIGH/HIGH   | HIGH/HIGH   |
| Yıldızeli   | HIGH/HIGH  | HIGH/HIGH   | HIGH/HIGH   | HIGH/HIGH   |
| Zara        | HIGH/HIGH  | HIGH/MOD    | HIGH/MOD    | MOD/−       |
| Şarkışla    | HIGH/MOD   | HIGH/HIGH   | HIGH/HIGH   | HIGH/HIGH   |
| Gemerek     | HIGH/MOD   | HIGH/HIGH   | HIGH/HIGH   | HIGH/HIGH   |
| Merkez      | HIGH/MOD   | HIGH/MOD    | HIGH/MOD    | HIGH/MOD    |
| Doğanşar    | HIGH/MOD   | HIGH/MOD    | HIGH/MOD    | HIGH/MOD    |
| Hafik       | HIGH/MOD   | HIGH/MOD    | HIGH/MOD    | −/−         |
| İmranlı     | HIGH/MOD   | HIGH/MOD    | MOD/−       | −/−         |
| Koyulhisar  | HIGH/MOD   | HIGH/MOD    | −/−         | HIGH/MOD    |
| Suşehri     | HIGH/MOD   | HIGH/MOD    | −/−         | HIGH/MOD    |
| Gölova      | HIGH/MOD   | MOD/−       | −/−         | −/−         |
| Akıncılar   | HIGH/MOD   | −/−         | −/−         | −/−         |
| Altınyayla  | −/−        | −/−         | −/−         | −/−         |
| Gürün       | −/−        | −/−         | −/−         | −/−         |
| Kangal      | −/−        | −/−         | −/−         | −/−         |
| Ulaş        | −/−        | −/−         | −/−         | −/−         |

Districts warned (B moderate+): ERA5 13/17 → Lead 1: 12/17, Lead 2: 9/17, Lead 3: 9/17.

The core agricultural districts (Divriği, Yıldızeli, Şarkışla, Gemerek, Merkez,
Doğanşar) are warned at all three leads. Peripheral districts (Gölova, Akıncılar,
İmranlı) drop off at longer leads.

## Snow depth: near-analysis, not forecast

Snow depth is **not available** at lead times on the Previous Runs API (returns all
nulls). Snow is fetched from the Historical Forecast API (stitched best short-range
run = near-analysis). This means:

- Baseline C snow insulation is **not a true forecast test** for snow.
- Snow values are identical across leads (same near-analysis source).
- Hindcast snow is substantially lower than ERA5-Land (mean 7.3 vs 11.4 cm on
  April 11; 324/341 cells with snow >0 vs 341/341 in ERA5).
- Lower snow → less insulation → C-high is *higher* in the hindcast (7–9%) than
  ERA5 (0%). The two snow sources disagree on how much of Sivas was insulated.

If snow were unavailable entirely, Baseline C would fall back to Baseline B (no
insulation = conservative).

## Would the system have given a useful warning?

**Yes, at 1-day lead.** The hindcast would have flagged 32% of cereal area at
moderate or higher risk (B) one day before the frost, covering 12 of 13 ERA5-warned
districts. The six core agricultural districts are warned at all three leads.

**At 2–3 day lead**, coverage drops to 9 districts and 23–33% of cereal area.
The warning is still present but less complete.

**Caveats:**
- The forecast is 7–10°C warmer than the station at the airport cell. Individual
  cell temperatures are not reliable for agronomic decisions.
- Severity is underestimated: B-high at most 17% vs 44% in ERA5. Most "high"
  ratings are downgraded to "moderate".
- The forecast misses secondary frost nights (April 10, 12, 13) that ERA5 captures.
  It concentrates all risk on April 11.
- Snow insulation (Baseline C) is not forecast-tested since snow comes from
  near-analysis.
- ERA5-Land itself underestimates the frost by 5°C at the airport. The forecast
  adds further warm bias. A useful operational warning requires bias correction
  (funded phase).
