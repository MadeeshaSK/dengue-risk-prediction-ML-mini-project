# Data Pipeline & Cleaning Guide (CM4371 Viva Notes)

**Project:** Dengue Risk Prediction for Sri Lankan Districts  
**Published Dataset (Kaggle):** https://www.kaggle.com/datasets/madeeshask/sri-lanka-weekly-dengue-cases-and-weather  
**Live Web App (Streamlit Cloud):** https://dengue-risk-prediction-ml-mini-project.streamlit.app/  
**Repository:** https://github.com/MadeeshaSK/dengue-risk-prediction-ML-mini-project  

---

## 1. The 3 CSV Files in `data/`

None of the 3 CSV files were downloaded as ready-made tables. **Your own Python scripts generated all 3** from two online sources:

```text
2 online sources (Epidemiology Unit / denguedatahub + Open-Meteo REST API)
        │
        ▼  src/collect_data.py  (ran once to create a fixed historical snapshot)
1. data/sri_lanka_dengue_weather.csv   (13,949 rows × 17 cols) — Raw combined snapshot
        │
        ▼  src/preprocess.py
2. data/sri_lanka_dengue_clean.csv     (13,774 rows × 17 cols) — Cleaned dataset (uploaded to Kaggle)
3. data/features.csv                   (13,523 rows × 55 cols) — ML-ready feature matrix (train/test)
```

| File | Created By | Shape | Purpose | On GitHub? |
|---|---|---|---|---|
| `data/sri_lanka_dengue_weather.csv` | `src/collect_data.py` | 13,949 × 17 | Raw combined dengue + weather snapshot (before removing bad weeks) | Yes |
| `data/sri_lanka_dengue_clean.csv` | `src/preprocess.py` | 13,774 × 17 | Cleaned dataset with duplicates & shifted 2026 weeks removed (**published on Kaggle**) | Yes |
| `data/features.csv` | `src/preprocess.py` | 13,523 × 55 | ML feature matrix with lags, rolling stats, seasonality, thresholds, target & split | No (`.gitignore`, reproducible anytime) |

*Note: Raw downloaded cache files (`.rda` and per-district Open-Meteo `.json` files) are stored temporarily in `data/raw/` (gitignored). All scripts after `collect_data.py` run **100% offline** — no live API calls.*

---

## 2. Raw Data Sources & Collection Method

| Data Type | Source | Original Provider & License | How Collected |
|---|---|---|---|
| **Weekly dengue cases** | [`thiyangt/denguedatahub`](https://github.com/thiyangt/denguedatahub) (`srilanka_weekly_data.rda`) | Sri Lanka **Ministry of Health — Epidemiology Unit** Weekly Epidemiological Reports (WER). Package license: **GPL-3**. | One-time automated download using `requests` + `pyreadr` |
| **Daily historical weather** | [Open-Meteo Historical Weather API](https://archive-api.open-meteo.com/v1/archive) | **ERA5 reanalysis** (Copernicus Climate Change Service / ECMWF). License: **CC BY 4.0** (free for non-commercial use, no API key). | One-time REST API calls (`requests`) for the capital coordinates of all 25 districts (`Asia/Colombo` timezone) |

### Is this web scraping?
**No.** It is **structured programmatic data collection** (downloading a published dataset file + querying an official JSON REST API), not HTML scraping or raw PDF parsing.

---

## 3. Where Every Column in `sri_lanka_dengue_clean.csv` Comes From

| Column | Origin | How Derived / Unit |
|---|---|---|
| `district` | Dengue source (harmonized) | Standardized to Sri Lanka's **25 official administrative districts** |
| `start_date` | Dengue source | First day of epidemiological week, standardized to ISO `YYYY-MM-DD` |
| `end_date` | Dengue source | Last day of epidemiological week, standardized to ISO `YYYY-MM-DD` |
| `year` | Calculated by script | Calendar year derived from `start_date` (2016–2026) |
| `month` | Calculated by script | Calendar month derived from `start_date` (1–12) |
| `epi_year` | Dengue source | Epidemiological year reported in source table |
| `epi_week` | Dengue source | Epidemiological week number (1–53) |
| `cases` | Dengue source | Reported weekly dengue cases (`Ampara` = `Ampara` + `Kalmune`) |
| `rdhs_areas_combined` | Calculated by script | `2` for Ampara (Ampara + Kalmunai RDHS summed), `1` for all other 24 districts |
| `rainfall_mm` | Open-Meteo API | Weekly **sum** of daily `precipitation_sum` (mm) |
| `rain_days` | Open-Meteo API | Count of days in the week with precipitation ≥ 1.0 mm (0–7 days) |
| `temp_mean_c` | Open-Meteo API | Weekly **mean** of daily `temperature_2m_mean` (°C) |
| `temp_max_c` | Open-Meteo API | Weekly **max** of daily `temperature_2m_max` (°C) |
| `temp_min_c` | Open-Meteo API | Weekly **min** of daily `temperature_2m_min` (°C) |
| `humidity_pct` | Open-Meteo API | Weekly **mean** of daily `relative_humidity_2m_mean` (%) |
| `wind_max_kmh` | Open-Meteo API | Weekly **mean** of daily `wind_speed_10m_max` (km/h) |
| `weather_days_count` | Calculated by script | Number of valid daily weather records aggregated (`7` for every single row) |

---

## 4. How the Two Sources Were Combined (`src/collect_data.py`)

1. **Loaded weekly dengue cases** from `srilanka_weekly_data.rda` and filtered to `start_date >= 2016-01-01` (~10.7 years, including the historic 2017 outbreak).
2. **Standardized mixed date formats:** older rows used `MM/DD/YYYY` while newer rows used `YYYY-MM-DD`; parsed both using `pd.to_datetime(..., format="mixed")` into ISO `YYYY-MM-DD`.
3. **Harmonized 26 RDHS regions → 25 official districts:**
   - Summed `Kalmune` (Kalmunai RDHS area inside Ampara district) into `Ampara` for each matching week.
   - Standardized spellings: `Hambanthota` → `Hambantota`, `NuwaraEliya` → `Nuwara Eliya`.
4. **Fetched daily weather** from Open-Meteo for the WGS84 latitude/longitude of all 25 district capitals (`Asia/Colombo` timezone), caching JSON locally in `data/raw/weather/`.
5. **Joined by district and exact week window:** for each `(district, start_date, end_date)` row, selected the exact 7 daily weather observations and aggregated them into weekly features.

*Note on date range:* Pulling all 20 years (2006–2026) across 25 districts exceeds Open-Meteo's free-tier weighted quota (10,000 calls/day). Starting from `2016-01-01` keeps **~10.7 years** of data across **all 25 districts** while staying within quota.

---

## 5. What "Clean" Means & Exact Cleaning Steps (`src/preprocess.py`)

A **clean** dataset has consistent names and date formats, zero missing/blank/garbled values, zero duplicates, zero negative numbers, and no corrupted upstream rows — so the model learns real dengue patterns rather than data-entry or PDF-parsing mistakes.

### Rows Removed: `13,949` → `13,774` (removed **175 rows** = 7 weeks × 25 districts)

1. **4 exact duplicate weeks** *(≥ 20 of 25 districts had identical case counts to the previous week)*:
   - `2021-12-18` (25/25 identical)
   - `2021-12-25` (24/25 identical)
   - `2025-02-08` (25/25 identical)
   - `2026-06-22` (25/25 identical)
2. **3 column-shifted 2026 weeks** *(upstream PDF parsing errors where Colombo crashed < 20% of its local median while Matale surged > 5× its local median)*:
   - `2026-03-30` (week 14: Colombo `9`, Gampaha `10`, Matale `256`)
   - `2026-06-08` (week 24: Colombo `20`, Gampaha `24`, Matale `889`)
   - `2026-09-07` (week 37: Colombo `11`, Gampaha `15`, Matale `139`)
3. **Recalculated `year` and `month`** directly from `start_date` so chronological sorting is exact.
4. **Sanity guards:** checked `cases >= 0` and non-null weather across all columns.

---

## 6. Verification & Remaining Quirks in `sri_lanka_dengue_clean.csv`

### Verified Clean Checks
- **Missing / `NaN` / blank / `###` values:** `0`
- **Duplicate `(district, start_date)` rows:** `0`
- **Negative case counts:** `0`
- **Complete 7-day weather coverage (`weather_days_count == 7`):** `13,774 / 13,774` (100%)
- **Date range:** `2016-01-02` to `2026-09-06`
- **Districts:** `25 / 25` (`551` weeks each, except Puttalam with `550`)

### 4 Small Real-World Quirks Kept Intentionally *(never invent fake values!)*
1. **Puttalam has 550 weeks instead of 551:** 1 missing week (`2026-02-09`) in the upstream case table. When building `features.csv`, `preprocess.py` ensures no target crosses a gap > 10 days. Lag features can still span a missing or removed week.
2. **`year` differs from `epi_year` on 300 year-boundary rows:** normal epidemiological week numbering (late-December weeks belong to `epi_week = 1` of the next `epi_year`). Also, `2025-12-20` is labeled `epi_year = 2026, epi_week = 53` in the source. Always use `start_date` / `year` for chronological ordering.
3. **9-day gap at `2025-12-29`:** Epidemiology Unit shifted reporting start from Saturday to Monday at the start of 2026.
4. **One low Colombo week (`2016-03-26`: 20 cases):** kept because neighboring districts (`Gampaha`, `Kalutara`, `Kandy`, `Matale`, `Galle`) looked normal — likely a reporting/holiday dip rather than a column shift.

---

## 7. Feature Engineering for Modeling (`data/features.csv`)

Generated by `src/preprocess.py` (**13,523 rows × 55 columns**, dropped 251 boundary/gap rows):

- **Autoregressive case features:** `cases`, `cases_lag_1..4`, `cases_roll_mean_4`, `cases_roll_std_4`, `cases_roll_max_4`, `cases_trend_1w`, `cases_trend_2w`, `cases_ratio_to_median`, `cases_ratio_to_threshold`
- **Lagged & rolling weather (2–4 week mosquito breeding & virus incubation lag):** `rainfall_mm`, `rainfall_lag_1..4`, `rainfall_roll_sum_4`, `rain_days`, `rain_days_lag_2`, `rain_days_roll_sum_4`, `temp_mean_c`, `temp_mean_lag_2`, `temp_mean_lag_4`, `temp_mean_roll_4`, `temp_max_c`, `temp_min_c`, `temp_range_c`, `humidity_pct`, `humidity_lag_2`, `humidity_lag_4`, `humidity_roll_4`, `wind_max_kmh`, `wind_roll_4`
- **Cyclical monsoon seasonality:** `month_sin`, `month_cos`, `week_sin`, `week_cos`
- **District baselines (training-only, zero leakage):** `district`, `district_train_median`, `district_train_q75`
- **Target & split:**
  - High-risk threshold per district = **75th percentile of training cases** (`< 2025-01-01`), with floor = `5` cases (saved in `models/district_thresholds.json`)
  - **Train (`< 2025-01-01`):** `11,550` rows (**25.5%** High risk)
  - **Test (`>= 2025-01-01`):** `1,973` rows (**27.1%** High risk)

---

## 8. Key EDA Findings (`src/eda.py`)

- **Total reported cases (2016–2026):** **694,933** across all 25 districts
- **Peak week:** `2017-07-15` (**10,590** cases nationally)
- **Top 5 districts (54.3% of all cases):** Colombo (`139,656`), Gampaha (`94,008`), Kandy (`60,148`), Kalutara (`45,604`), Jaffna (`38,142`)
- **Bottom 5 districts:** Nuwara Eliya (`4,209`), Vavuniya (`3,528`), Mannar (`2,500`), Kilinochchi (`2,209`), Mullaitivu (`1,435`)
- **Strong right-skewness:** `7.87` at district-week level
- **Lagged weather correlation strengthens monotonically from lag 0 → lag 4 weeks:**
  - Humidity: `0.214 → 0.293`
  - Rain days (≥ 1 mm): `0.212 → 0.286`
  - Rainfall (mm): `0.174 → 0.256`

---

## 9. Quick Viva Q&A

**Q1: Did you download a ready-made dataset from Kaggle?**  
No. I built my own pipeline (`src/collect_data.py`) that downloads official Sri Lankan weekly dengue counts compiled from the Epidemiology Unit and queries Open-Meteo's Historical Weather API for all 25 district capitals, harmonizes districts (merging Kalmunai into Ampara), aggregates daily weather into exact reporting weeks, cleans upstream errors, and publishes the resulting clean dataset to Kaggle.

**Q2: Is your app continuously calling the API?**  
No. `collect_data.py` runs once to create a fixed historical snapshot (`2016–2026`). Preprocessing, EDA, model training, and the Streamlit app all run 100% offline.

**Q3: What real data-quality challenges did you discover?**  
Mixed date formats, 26 RDHS regions vs 25 administrative districts (`Kalmune` inside Ampara), 4 duplicate weeks across all 25 districts, 3 column-shifted 2026 weeks, 1 missing Puttalam week, and a 9-day gap during the 2025→2026 Saturday-to-Monday reporting switch.

**Q4: How did you prevent data leakage?**  
I used a strict chronological split (Train `< 2025-01-01`, Test `>= 2025-01-01`), computed each district's High-risk threshold and median **only on the training set**, and ensured every row's target is strictly the next contiguous reporting week using only past/current features.

**Q5: Why did you keep `sri_lanka_dengue_clean.csv` separate from `features.csv`?**  
`sri_lanka_dengue_clean.csv` is the general-purpose, clean dataset published on Kaggle for anyone to reuse. `features.csv` contains model-specific lag/rolling columns and train/test labels regenerated by `src/preprocess.py`.
