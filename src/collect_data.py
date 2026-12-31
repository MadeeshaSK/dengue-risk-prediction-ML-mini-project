"""Collect and combine weekly dengue case counts and weather data for all 25 Sri Lankan districts.

Sources:
1. Dengue cases: `thiyangt/denguedatahub` (`srilanka_weekly_data.rda`, compiled from
   Sri Lanka Ministry of Health Epidemiology Unit Weekly Epidemiological Reports).
   URL: https://github.com/thiyangt/denguedatahub
2. Historical weather: Open-Meteo Historical Weather API (ERA5 reanalysis, free for
   non-commercial use, no API key required).
   URL: https://archive-api.open-meteo.com/v1/archive

Note: This uses structured API requests and a public dataset download (not HTML/PDF scraping).
Raw cached files are stored under `data/raw/` (gitignored). The combined output is saved to
`data/sri_lanka_dengue_weather.csv`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import requests

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
WEATHER_CACHE_DIR = RAW_DIR / "weather"
RDA_PATH = RAW_DIR / "srilanka_weekly_data.rda"
OUTPUT_PATH = ROOT_DIR / "data" / "sri_lanka_dengue_weather.csv"

# Data URLs
DENGUE_URLS = [
    "https://raw.githubusercontent.com/thiyangt/denguedatahub/main/data/srilanka_weekly_data.rda",
    "https://raw.githubusercontent.com/thiyangt/denguedatahub/master/data/srilanka_weekly_data.rda",
]
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Use 2016-01-01 onward (~10.7 years, ~14,000 weekly rows across all 25 districts, including
# the major 2017 outbreak) to stay comfortably within Open-Meteo's free-tier quota (10,000/day).
# Override with environment/argument edits if you want to pull earlier years.
DEFAULT_START_DATE = "2016-01-01"

# Daily weather variables requested from Open-Meteo
DAILY_WEATHER_VARS = [
    "precipitation_sum",
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

# Standardize source region names to the 25 official administrative districts of Sri Lanka.
# Note: The Epidemiology Unit reports Kalmunai separately; administratively it is inside Ampara.
DISTRICT_NAME_MAP = {
    "Kalmune": "Ampara",
    "Kalmunai": "Ampara",
    "Hambanthota": "Hambantota",
    "NuwaraEliya": "Nuwara Eliya",
}

# Approximate WGS84 coordinates (latitude, longitude) of all 25 district capitals.
DISTRICT_COORDS: dict[str, tuple[float, float]] = {
    "Ampara": (7.2912, 81.6724),
    "Anuradhapura": (8.3114, 80.4037),
    "Badulla": (6.9934, 81.0550),
    "Batticaloa": (7.7170, 81.7000),
    "Colombo": (6.9271, 79.8612),
    "Galle": (6.0535, 80.2210),
    "Gampaha": (7.0873, 80.0144),
    "Hambantota": (6.1241, 81.1185),
    "Jaffna": (9.6615, 80.0255),
    "Kalutara": (6.5854, 79.9607),
    "Kandy": (7.2906, 80.6337),
    "Kegalle": (7.2513, 80.3464),
    "Kilinochchi": (9.3961, 80.3982),
    "Kurunegala": (7.4863, 80.3623),
    "Mannar": (8.9810, 79.9044),
    "Matale": (7.4675, 80.6234),
    "Matara": (5.9549, 80.5550),
    "Monaragala": (6.8728, 81.3507),
    "Mullaitivu": (9.2671, 80.8142),
    "Nuwara Eliya": (6.9497, 80.7891),
    "Polonnaruwa": (7.9403, 81.0188),
    "Puttalam": (8.0362, 79.8283),
    "Ratnapura": (6.6828, 80.3992),
    "Trincomalee": (8.5874, 81.2152),
    "Vavuniya": (8.7514, 80.4971),
}


def download_dengue_cases(force: bool = False) -> pd.DataFrame:
    """Download and standardize weekly Sri Lankan dengue cases for all 25 districts."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if force or not RDA_PATH.exists():
        last_err: Exception | None = None
        for url in DENGUE_URLS:
            try:
                print(f"Downloading dengue cases from {url} ...")
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                RDA_PATH.write_bytes(resp.content)
                print(f"Saved {RDA_PATH} ({len(resp.content):,} bytes)")
                break
            except requests.RequestException as exc:
                last_err = exc
        else:
            raise RuntimeError(f"Failed to download dengue case data: {last_err}")
    else:
        print(f"Using cached dengue file: {RDA_PATH}")

    result = pyreadr.read_r(str(RDA_PATH))
    raw_df = list(result.values())[0].copy()

    # Standardize columns and parse mixed date formats (older rows: MM/DD/YYYY, newer: YYYY-MM-DD).
    raw_df["district"] = raw_df["district"].astype(str).str.strip().replace(DISTRICT_NAME_MAP)
    raw_df["start_date"] = pd.to_datetime(raw_df["start.date"], format="mixed")
    raw_df["end_date"] = pd.to_datetime(raw_df["end.date"], format="mixed")
    raw_df["epi_year"] = raw_df["year"].astype(int)
    raw_df["epi_week"] = raw_df["week"].astype(int)
    raw_df["cases"] = pd.to_numeric(raw_df["cases"], errors="coerce").fillna(0).astype(int)

    # Confirm all 25 districts are present (and no unexpected names remain).
    found = set(raw_df["district"].unique())
    expected = set(DISTRICT_COORDS.keys())
    if found != expected:
        raise ValueError(
            f"District mismatch! Missing: {sorted(expected - found)}, "
            f"Unexpected: {sorted(found - expected)}"
        )

    # Sum Ampara + Kalmunai (same reporting week and administrative district).
    # Keep track of how many RDHS divisions were summed (2 for Ampara, 1 for others).
    cases_df = (
        raw_df.groupby(["district", "start_date", "end_date"], as_index=False)
        .agg(
            epi_year=("epi_year", "first"),
            epi_week=("epi_week", "first"),
            cases=("cases", "sum"),
            rdhs_areas_combined=("district", "size"),
        )
        .sort_values(["district", "start_date"])
        .reset_index(drop=True)
    )

    print(
        f"Loaded dengue cases: {len(cases_df):,} rows | "
        f"{cases_df['district'].nunique()} districts | "
        f"{cases_df['start_date'].min().date()} to {cases_df['end_date'].max().date()}"
    )
    return cases_df


def _find_covering_cache(slug: str, start_date: str, end_date: str) -> Path | None:
    """Return an existing cache JSON for this district if it covers [start_date, end_date]."""
    if not WEATHER_CACHE_DIR.exists():
        return None
    req_start = pd.to_datetime(start_date)
    req_end = pd.to_datetime(end_date)
    for path in sorted(WEATHER_CACHE_DIR.glob(f"{slug}_*.json")):
        parts = path.stem.split("_")
        if len(parts) < 3:
            continue
        try:
            c_start = pd.to_datetime(parts[-2])
            c_end = pd.to_datetime(parts[-1])
        except ValueError:
            continue
        if c_start <= req_start and c_end >= req_end:
            return path
    return None


def fetch_district_weather(
    district: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    max_retries: int = 8,
) -> pd.DataFrame:
    """Fetch (or load from cache) daily historical weather from Open-Meteo for one district."""
    WEATHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = district.lower().replace(" ", "_")
    existing_cache = _find_covering_cache(slug, start_date, end_date)
    cache_file = existing_cache or (WEATHER_CACHE_DIR / f"{slug}_{start_date}_{end_date}.json")

    if cache_file.exists():
        print(f"  [cache] {cache_file.name}", flush=True)
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(DAILY_WEATHER_VARS),
            "timezone": "Asia/Colombo",
        }
        payload = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
                if resp.status_code == 429:
                    reason = resp.text[:200].strip()
                    wait_s = int(resp.headers.get("Retry-After", 20 * attempt))
                    print(
                        f"  Rate-limited (429) for {district}: {reason} | waiting {wait_s}s ...",
                        flush=True,
                    )
                    if "daily" in reason.lower():
                        raise RuntimeError(f"Open-Meteo daily quota exceeded: {reason}")
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                cache_file.write_text(json.dumps(payload), encoding="utf-8")
                print(f"  [fetched] {cache_file.name}", flush=True)
                break
            except requests.RequestException as exc:
                if attempt == max_retries:
                    raise RuntimeError(f"Open-Meteo failed for {district}: {exc}") from exc
                wait_s = 10 * attempt
                print(
                    f"  Retry {attempt}/{max_retries} for {district} after error: {exc}. "
                    f"Waiting {wait_s}s ...",
                    flush=True,
                )
                time.sleep(wait_s)

        if payload is None:
            raise RuntimeError(f"No weather payload returned for {district}")
        # Polite pause between API calls
        time.sleep(2.0)

    daily = pd.DataFrame(payload["daily"])
    daily["date"] = pd.to_datetime(daily["time"])
    daily = daily.drop(columns=["time"]).sort_values("date").reset_index(drop=True)
    return daily


def aggregate_weather_to_weeks(
    district_cases: pd.DataFrame,
    daily_weather: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate daily weather values to exact epidemiological week windows [start_date, end_date]."""
    w = daily_weather.set_index("date").sort_index()
    rows = []

    for row in district_cases.itertuples(index=False):
        window = w.loc[row.start_date : row.end_date]
        if window.empty:
            rows.append(
                {
                    "rainfall_mm": np.nan,
                    "rain_days": np.nan,
                    "temp_mean_c": np.nan,
                    "temp_max_c": np.nan,
                    "temp_min_c": np.nan,
                    "humidity_pct": np.nan,
                    "wind_max_kmh": np.nan,
                    "weather_days_count": 0,
                }
            )
            continue

        precip = window["precipitation_sum"]
        rows.append(
            {
                "rainfall_mm": round(float(precip.sum(min_count=1)), 2) if precip.notna().any() else np.nan,
                "rain_days": int((precip >= 1.0).sum()) if precip.notna().any() else np.nan,
                "temp_mean_c": round(float(window["temperature_2m_mean"].mean()), 2)
                if window["temperature_2m_mean"].notna().any()
                else np.nan,
                "temp_max_c": round(float(window["temperature_2m_max"].max()), 2)
                if window["temperature_2m_max"].notna().any()
                else np.nan,
                "temp_min_c": round(float(window["temperature_2m_min"].min()), 2)
                if window["temperature_2m_min"].notna().any()
                else np.nan,
                "humidity_pct": round(float(window["relative_humidity_2m_mean"].mean()), 2)
                if window["relative_humidity_2m_mean"].notna().any()
                else np.nan,
                "wind_max_kmh": round(float(window["wind_speed_10m_max"].mean()), 2)
                if window["wind_speed_10m_max"].notna().any()
                else np.nan,
                "weather_days_count": int(window["temperature_2m_mean"].notna().sum()),
            }
        )

    weather_df = pd.DataFrame(rows, index=district_cases.index)
    return pd.concat([district_cases, weather_df], axis=1)


def main() -> None:
    cases_df = download_dengue_cases(force=False)
    cases_df = cases_df[cases_df["start_date"] >= pd.to_datetime(DEFAULT_START_DATE)].reset_index(drop=True)

    start_str = cases_df["start_date"].min().strftime("%Y-%m-%d")
    end_str = cases_df["end_date"].max().strftime("%Y-%m-%d")
    print(
        f"Filtered to >= {DEFAULT_START_DATE}: {len(cases_df):,} rows across "
        f"{cases_df['district'].nunique()} districts ({start_str} to {end_str})",
        flush=True,
    )
    print(f"Fetching Open-Meteo daily weather for 25 districts ({start_str} to {end_str}) ...", flush=True)

    merged_parts: list[pd.DataFrame] = []
    for idx, district in enumerate(sorted(DISTRICT_COORDS.keys()), start=1):
        lat, lon = DISTRICT_COORDS[district]
        print(f"[{idx:02d}/25] {district} ({lat:.4f}, {lon:.4f}) ...", flush=True)
        daily = fetch_district_weather(district, lat, lon, start_str, end_str)
        dist_cases = cases_df[cases_df["district"] == district].copy().reset_index(drop=True)
        dist_merged = aggregate_weather_to_weeks(dist_cases, daily)
        merged_parts.append(dist_merged)

    final_df = pd.concat(merged_parts, ignore_index=True)

    # Store clean ISO dates and canonical column ordering.
    final_df["start_date"] = final_df["start_date"].dt.strftime("%Y-%m-%d")
    final_df["end_date"] = final_df["end_date"].dt.strftime("%Y-%m-%d")
    final_df["year"] = pd.to_datetime(final_df["start_date"]).dt.year
    final_df["month"] = pd.to_datetime(final_df["start_date"]).dt.month

    cols = [
        "district",
        "start_date",
        "end_date",
        "year",
        "month",
        "epi_year",
        "epi_week",
        "cases",
        "rdhs_areas_combined",
        "rainfall_mm",
        "rain_days",
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "humidity_pct",
        "wind_max_kmh",
        "weather_days_count",
    ]
    final_df = final_df[cols].sort_values(["district", "start_date"]).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== Collection Summary ===")
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Shape: {final_df.shape[0]:,} rows x {final_df.shape[1]} columns")
    print(f"Districts: {final_df['district'].nunique()} / 25")
    print(f"Date range: {final_df['start_date'].min()} to {final_df['end_date'].max()}")
    print("\nMissing values per column:")
    missing = final_df.isna().sum()
    missing = missing[missing > 0]
    print(missing.to_string() if not missing.empty else "  None!")
    print("\nRows per district (min / max):", final_df.groupby("district").size().min(), "/", final_df.groupby("district").size().max())


if __name__ == "__main__":
    main()
