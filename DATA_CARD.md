# Data Card: Sri Lanka Weekly Dengue Cases & Weather Dataset (2016–2026)

## Overview
- **Published dataset (Kaggle):** https://www.kaggle.com/datasets/madeeshask/sri-lanka-weekly-dengue-cases-and-weather
- **Live web app (Streamlit Cloud):** https://dengue-risk-prediction-ml-mini-project.streamlit.app/
- **GitHub repository:** https://github.com/MadeeshaSK/dengue-risk-prediction-ML-mini-project
- **Raw collected file:** `data/sri_lanka_dengue_weather.csv` (13,949 rows × 17 cols)
- **Cleaned published file:** `data/sri_lanka_dengue_clean.csv` (13,774 rows × 17 cols)
- **Geographic coverage:** All **25 administrative districts** of Sri Lanka
- **Temporal coverage:** Cleaned file: **2016-01-02 to 2026-09-06** (551 weeks per district; 550 for Puttalam). Raw file: to 2026-09-13 (558; 557 for Puttalam)
- **Unit of observation:** One row per `(district, week)` pair
- **Missing values:** None (all rows have complete 7-day weather coverage)
- **Duplicate `(district, start_date)` rows:** 0
- **Task:** Weekly district-level dengue outbreak risk prediction (binary classification: next week High vs Low risk)

---

## Sources & Attribution

| Component | Source | Original Provider / License | Collection Method |
|---|---|---|---|
| **Weekly Dengue Cases** | [`thiyangt/denguedatahub`](https://github.com/thiyangt/denguedatahub) (`srilanka_weekly_data.rda`) | Compiled from **Sri Lanka Ministry of Health — Epidemiology Unit** Weekly Epidemiological Reports (WER). Package license: GPL-3. | Automated download via Python (`requests` + `pyreadr`) |
| **Historical Daily Weather** | [Open-Meteo Historical Weather API](https://archive-api.open-meteo.com/v1/archive) | ERA5 reanalysis (Copernicus Climate Change Service / ECMWF) served by Open-Meteo (CC BY 4.0; free for non-commercial use, no API key required). | Automated REST API queries (`requests`) for all 25 district capitals (`Asia/Colombo` timezone) |

**Is this web scraping?**
No. This pipeline uses **structured programmatic data collection** — downloading a published `.rda` dataset from GitHub and querying Open-Meteo's official JSON REST API — rather than scraping HTML pages or parsing raw PDFs. All collection, harmonization, district mapping, and weekly weather aggregation are reproducible via [`src/collect_data.py`](src/collect_data.py).

---

## Processing Performed During Collection
1. **Filtered window:** Kept records with `start_date >= 2016-01-01` (~10.7 years, including the 2017 national dengue outbreak) to stay within Open-Meteo's free-tier API quota.
2. **Mixed date format parsing:** Standardized older (`MM/DD/YYYY`) and newer (`YYYY-MM-DD`) date strings to ISO `YYYY-MM-DD`.
3. **District harmonization (26 RDHS regions → 25 administrative districts):**
   - `Kalmune` (Kalmunai RDHS area, located within Ampara district) was summed into `Ampara` for each matching week (`rdhs_areas_combined = 2` for Ampara, `1` for all other districts).
   - Standardized spellings: `Hambanthota` → `Hambantota`, `NuwaraEliya` → `Nuwara Eliya`.
4. **Weekly weather aggregation:** For each exact epidemiological week `[start_date, end_date]` (7 days), daily Open-Meteo series at each district capital's WGS84 coordinates were aggregated into weekly totals, means, extremes, and rainy-day counts.

---

## Column Descriptions

| Column | Type | Unit / Range | Description |
|---|---|---|---|
| `district` | string | 25 districts | Official administrative district name in Sri Lanka |
| `start_date` | date | `YYYY-MM-DD` | First day of the epidemiological reporting week |
| `end_date` | date | `YYYY-MM-DD` | Last day of the epidemiological reporting week |
| `year` | int | 2016–2026 | Calendar year derived from `start_date` |
| `month` | int | 1–12 | Calendar month derived from `start_date` |
| `epi_year` | int | 2016–2026 | Epidemiological year reported in source table |
| `epi_week` | int | 1–53 | Epidemiological week number reported in source table |
| `cases` | int | 0–2,631 | Reported weekly dengue fever cases (Ampara = Ampara + Kalmunai) |
| `rdhs_areas_combined` | int | 1 or 2 | Number of source RDHS reporting regions summed (2 for Ampara, 1 for others) |
| `rainfall_mm` | float | 0.0–647.7 mm | Total weekly precipitation (`sum` of daily `precipitation_sum`) |
| `rain_days` | int | 0–7 days | Number of days in the week with precipitation ≥ 1.0 mm |
| `temp_mean_c` | float | 12.87–31.64 °C | Weekly mean air temperature at 2 m (`mean` of daily means) |
| `temp_max_c` | float | 17.7–40.4 °C | Weekly maximum air temperature at 2 m (`max` of daily highs) |
| `temp_min_c` | float | 4.8–28.8 °C | Weekly minimum air temperature at 2 m (`min` of daily lows) |
| `humidity_pct` | float | 50.57–97.57 % | Weekly mean relative humidity at 2 m |
| `wind_max_kmh` | float | 4.13–51.43 km/h | Mean of daily maximum wind speeds at 10 m |
| `weather_days_count` | int | 7 | Number of valid daily weather records aggregated into the week |

---

## Known Limitations & Data Quality Issues
1. **Upstream reporting anomalies in 2026:** Manual inspection of `denguedatahub` shows apparent column-shift errors in **2026 weeks 14, 24, and 37** (e.g., Colombo drops to 9–20 cases while Matale spikes to 139–889), and identical duplicated counts in **2026 weeks 25 and 26** (e.g., Colombo `1138` in both weeks). These anomalies remain in the raw file; `src/preprocess.py` removes the affected weeks (plus two duplicate weeks in December 2021) from the cleaned, published file.
2. **Mislabeled `epi_year` at year boundary:** Rows from `2025-12-20` to `2025-12-26` carry `epi_year = 2026, epi_week = 53` in the source file. Use `start_date` / `year` for chronological ordering.
3. **One missing district-week:** `Puttalam` has **557** rows instead of **558** (one missing week in the upstream case table).
4. **Point-based weather:** Weather represents ERA5 reanalysis (~9–25 km grid) at each **district capital**, not population-weighted district averages. Microclimate differences inside large or mountainous districts (e.g., Ratnapura, Nuwara Eliya, Badulla) are not captured.
5. **Under-reporting & reporting delays:** Official weekly dengue counts depend on healthcare reporting timeliness and may undercount mild/asymptomatic cases or reflect holiday delays.
6. **Non-weather drivers excluded:** Factors such as vector-control campaigns, stagnant-water hotspots, population density, urbanization, and human mobility are not included.
7. **License note:** When republishing this combined dataset (e.g., on Kaggle), credit both `thiyangt/denguedatahub` (GPL-3) / Sri Lanka Epidemiology Unit and Open-Meteo (CC BY 4.0).

---

8. **Lag windows:** because some weeks are missing or removed, a few lag features span more than four calendar weeks.

---

## How to Reproduce
```powershell
.venv\Scripts\activate
python src/collect_data.py
```
Cached raw files in `data/raw/` are gitignored; re-running uses the cache if available and regenerates `data/sri_lanka_dengue_weather.csv`.
